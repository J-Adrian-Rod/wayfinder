"""Phase 1 visualization, quality summaries, spatial activity grid, and ZIP bundle export."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any, Mapping

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from wayfinder.detection import DetectorConfig, tile_bounds


def summarize_phase1(
    tracks: pd.DataFrame,
    occupancy: pd.DataFrame,
    width: int,
    height: int,
    label: str = "Observed video",
) -> pd.Series:
    """Compute core data-quality and occupancy summary statistics."""
    summary = {
        "Sampled frames": int(len(occupancy)),
        "Represented duration (s)": round(float(occupancy["sample_seconds"].sum()), 2),
        "Track observations": int(len(tracks)),
        "Temporary track IDs": int(tracks["track_id"].nunique()) if not tracks.empty else 0,
        "Mean detected occupancy": round(
            float(np.average(occupancy["detected_count"], weights=occupancy["sample_seconds"])), 2
        ),
        "Mean tracked occupancy": round(
            float(np.average(occupancy["tracked_count"], weights=occupancy["sample_seconds"])), 2
        ),
        "Peak tracked occupancy": int(occupancy["tracked_count"].max()),
        "Duplicate frame/ID pairs": int(tracks.duplicated(["frame", "track_id"]).sum()) if not tracks.empty else 0,
        "Out-of-bounds points": (
            int((~tracks["x_px"].between(0, width - 1) | ~tracks["y_px"].between(0, height - 1)).sum())
            if not tracks.empty
            else 0
        ),
    }
    return pd.Series(summary, name=label)


def compute_activity_grid(
    tracks: pd.DataFrame,
    occupancy: pd.DataFrame,
    width: int,
    height: int,
    grid_x: int = 32,
    grid_y: int = 18,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute duration-weighted estimated person-seconds per image bin."""
    if tracks.empty:
        return (
            np.zeros((grid_x, grid_y), dtype=float),
            np.linspace(0, width, grid_x + 1),
            np.linspace(0, height, grid_y + 1),
        )
    weights = tracks["frame"].map(occupancy.set_index("frame")["sample_seconds"]).to_numpy(dtype=float)
    if not np.isfinite(weights).all():
        raise ValueError("Track frames did not match occupancy records.")
    heat, x_edges, y_edges = np.histogram2d(
        tracks["x_px"],
        tracks["y_px"],
        bins=[grid_x, grid_y],
        range=[[0, width], [0, height]],
        weights=weights,
    )
    return heat, x_edges, y_edges


def plot_detections(
    frame: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    name: str,
    show_source: bool = True,
    draw_tiles: bool = False,
    cfg: DetectorConfig | Mapping[str, Any] | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> plt.Figure:
    """Plot detected bounding boxes and optional tile boundaries on a frame."""
    h, w = frame.shape[:2]
    fig, ax = plt.subplots(figsize=(13, 7))
    if show_source:
        ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    else:
        ax.set_facecolor("#eef1f5")

    mode = cfg.mode if isinstance(cfg, DetectorConfig) else (cfg.get("mode") if isinstance(cfg, Mapping) else None)
    if draw_tiles and mode == "tiled":
        tile_size = cfg.tile_size if isinstance(cfg, DetectorConfig) else cfg["tile_size"]
        overlap = cfg.overlap if isinstance(cfg, DetectorConfig) else cfg["overlap"]
        for x1, y1, x2, y2 in tile_bounds(w, h, tile_size, overlap):
            ax.add_patch(
                Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    fill=False,
                    edgecolor="#e4b24a",
                    linewidth=0.7,
                    linestyle="--",
                    alpha=0.6,
                )
            )

    for (x1, y1, x2, y2), _ in zip(boxes, scores):
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="#19e8b4", linewidth=1.2))
        ax.scatter((x1 + x2) / 2.0, (y1 + y2) / 2.0, s=4, c="#ff7840")

    ax.set(
        xlim=(0, w),
        ylim=(h, 0),
        aspect="equal",
        title=f"{name}: {len(boxes)} detected pedestrians",
        xlabel="Image x (pixels)",
        ylabel="Image y (pixels)",
    )
    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_occupancy_and_trajectories(
    tracks: pd.DataFrame,
    occupancy: pd.DataFrame,
    width: int,
    height: int,
    label: str = "Observed video",
    min_track_seconds: float = 0.4,
    background_rgb: np.ndarray | None = None,
    save_prefix: str | Path | None = None,
    show: bool = True,
) -> tuple[plt.Figure, plt.Figure]:
    """Generate occupancy time-series and gap-aware movement trajectory figures."""
    fig_occ, ax_occ = plt.subplots(figsize=(11, 4))
    ax_occ.plot(occupancy["time_s"], occupancy["detected_count"], label="Detected count", alpha=0.65, color="#d59845")
    ax_occ.plot(occupancy["time_s"], occupancy["tracked_count"], label="Assigned tracks", color="#007d85", lw=2)
    ax_occ.set(
        xlabel="Source time (seconds)",
        ylabel="People (estimated)",
        title=f"{label} | detected vs tracked occupancy",
        ylim=(0, None),
    )
    ax_occ.legend()
    plt.tight_layout()
    if save_prefix is not None:
        p = Path(f"{save_prefix}_occupancy.png")
        p.parent.mkdir(parents=True, exist_ok=True)
        fig_occ.savefig(p, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig_occ)

    sample_interval = float(occupancy["sample_seconds"].median())
    fig_trj, ax_trj = plt.subplots(figsize=(12, 6.5))
    if background_rgb is not None:
        ax_trj.imshow(background_rgb, alpha=0.58)
    else:
        ax_trj.set_facecolor("#f8fafc")
    if tracks.empty:
        ax_trj.text(width / 2, height / 2, "No assigned tracks", ha="center")
    else:
        min_obs = max(2, math.ceil(min_track_seconds / max(sample_interval, 1e-6)))
        gap_limit = max(0.5, 2.5 * sample_interval)
        for _, g in tracks.groupby("track_id"):
            g = g.sort_values("frame")
            if len(g) < min_obs:
                continue
            groups = g["time_s"].diff().gt(gap_limit).cumsum()
            for _, seg in g.groupby(groups):
                ax_trj.plot(seg["x_px"], seg["y_px"], lw=1.7 if background_rgb is not None else 1.1, alpha=0.85)
    ax_trj.set(
        xlim=(0, width),
        ylim=(height, 0),
        aspect="equal",
        xlabel="Image x (pixels)",
        ylabel="Image y (pixels)",
        title=f"{label} | movement trajectories",
    )
    plt.tight_layout()
    if save_prefix is not None:
        p = Path(f"{save_prefix}_trajectories.png")
        p.parent.mkdir(parents=True, exist_ok=True)
        fig_trj.savefig(p, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig_trj)
    return fig_occ, fig_trj


def plot_activity_heatmap(
    heat: np.ndarray,
    width: int,
    height: int,
    label: str = "Observed video",
    background_rgb: np.ndarray | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> plt.Figure:
    """Plot duration-weighted person-seconds per spatial bin (optionally over the video frame)."""
    fig, ax = plt.subplots(figsize=(12, 6.5))
    if background_rgb is not None:
        ax.imshow(background_rgb, alpha=0.55)
        masked_heat = np.ma.masked_where(heat.T <= 0, heat.T)
        im = ax.imshow(
            masked_heat,
            extent=[0, width, height, 0],
            origin="upper",
            cmap="magma",
            interpolation="nearest",
            aspect="equal",
            alpha=0.72,
        )
    else:
        im = ax.imshow(
            heat.T,
            extent=[0, width, height, 0],
            origin="upper",
            cmap="magma",
            interpolation="nearest",
            aspect="equal",
        )
    fig.colorbar(im, ax=ax, label="Estimated person-seconds / image bin")
    ax.set(xlabel="Image x (pixels)", ylabel="Image y (pixels)", title=f"{label} | spatial activity")
    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_track_diagnostics(
    track_diagnostics: pd.DataFrame,
    label: str = "Observed video",
    save_path: str | Path | None = None,
    show: bool = True,
) -> plt.Figure:
    """Plot track duration distribution and per-track peak pixel speed to spot fragmentation/swaps."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    if track_diagnostics.empty:
        for ax in axes:
            ax.text(0.5, 0.5, "No track diagnostics", ha="center", va="center", transform=ax.transAxes)
    else:
        axes[0].hist(track_diagnostics["duration_s"], bins=15, color="#007d85", alpha=0.85, edgecolor="white")
        axes[0].set(
            xlabel="Track duration (s)",
            ylabel="Track ID count",
            title=f"{label} | Track longevity",
        )
        axes[1].scatter(
            track_diagnostics["duration_s"],
            track_diagnostics["max_speed_px_s"],
            c=np.where(track_diagnostics["jump_flags"] > 0, "#e0483e", "#2b6cb0"),
            alpha=0.75,
        )
        axes[1].set(
            xlabel="Track duration (s)",
            ylabel="Peak step speed (px/s)",
            title=f"{label} | Candidate jump / swap check",
        )
    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def export_phase1_bundle(
    output_dir: str | Path,
    tracks: pd.DataFrame,
    occupancy: pd.DataFrame,
    heat: np.ndarray,
    metadata: Mapping[str, Any],
    comparison: pd.DataFrame | None = None,
    validation: pd.DataFrame | None = None,
    track_diagnostics: pd.DataFrame | None = None,
    create_zip: bool = True,
) -> Path:
    """Write all Phase 1 CSV tables and optionally package them into a ZIP archive."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    tracks.to_csv(out / "track_observations.csv", index=False)
    occupancy.to_csv(out / "frame_occupancy.csv", index=False)
    pd.DataFrame(heat.T).to_csv(out / "activity_grid.csv", index=False)
    (comparison if comparison is not None else pd.DataFrame()).to_csv(out / "detection_comparison.csv", index=False)
    (validation if validation is not None else pd.DataFrame()).to_csv(out / "manual_count_validation.csv", index=False)
    (track_diagnostics if track_diagnostics is not None else pd.DataFrame()).to_csv(
        out / "track_diagnostics.csv", index=False
    )

    clean_meta = {
        k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in metadata.items()
    }
    pd.DataFrame([clean_meta]).to_csv(out / "metadata.csv", index=False)

    if create_zip:
        archive_path = shutil.make_archive(str(out), "zip", str(out))
        return Path(archive_path)
    return out
