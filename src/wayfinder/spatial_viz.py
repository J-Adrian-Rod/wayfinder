"""Phase 2 visualizations and structured bundle export."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon as MplPolygon

from wayfinder.analytics import compute_activity_grid
from wayfinder.spatial import (
    BoundaryLine,
    HomographyCalibrator,
    ZonePolygon,
    compute_spatial_speed_grid,
)

STATUS_COLORS = {
    "Candidate bottleneck": "#d9483b",
    "Moderate watch": "#e69f24",
    "Free-flowing": "#2a9d8f",
}


def plot_zone_and_screenline_map(
    enriched_tracks: pd.DataFrame,
    zones: Sequence[ZonePolygon],
    lines: Sequence[BoundaryLine],
    width: int,
    height: int,
    bottlenecks: pd.DataFrame | None = None,
    calibrator: HomographyCalibrator | None = None,
    background_rgb: np.ndarray | None = None,
    title: str = "WAYFINDER Phase 2 | Zone Map & Screenlines",
    save_path: str | Path | None = None,
    show: bool = True,
) -> plt.Figure:
    """Plot polygon zones (colored by candidate bottleneck status), screenlines, calibration anchors, and trajectories."""
    status_lookup = {}
    score_lookup = {}
    los_lookup = {}
    if bottlenecks is not None and not bottlenecks.empty:
        status_lookup = dict(zip(bottlenecks["zone"], bottlenecks["candidate_status"]))
        score_lookup = dict(zip(bottlenecks["zone"], bottlenecks["congestion_index"]))
        if "peak_fruin_los" in bottlenecks.columns:
            los_lookup = dict(zip(bottlenecks["zone"], bottlenecks["peak_fruin_los"]))

    fig, ax = plt.subplots(figsize=(13, 7))
    if background_rgb is not None:
        ax.imshow(background_rgb)
    else:
        ax.set_facecolor("#f3f5f8")

    # Draw trajectories underneath zone labels
    if not enriched_tracks.empty:
        for _, grp in enriched_tracks.groupby("track_id"):
            g = grp.sort_values("frame")
            seg_ids = g["is_gap"].cumsum() if "is_gap" in g.columns else 0
            for _, seg in g.groupby(seg_ids):
                ax.plot(seg["x_px"], seg["y_px"], color="#2b59c3", lw=1.1, alpha=0.45)

    for z in zones:
        pts = z.as_array()
        status = status_lookup.get(z.name, "Free-flowing")
        color = STATUS_COLORS.get(status, "#4a6fa5")
        ax.add_patch(
            MplPolygon(pts, closed=True, facecolor=color, edgecolor=color, alpha=0.22, linewidth=2.0)
        )
        cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
        score_txt = f"\nCI: {score_lookup[z.name]:.1f}" if z.name in score_lookup else ""
        los_val = los_lookup.get(z.name, "")
        los_txt = f" | {los_val.split(' ')[0]} {los_val.split(' ')[1]}" if los_val.startswith("LOS ") else ""
        ax.text(
            cx,
            cy,
            f"{z.name}{score_txt}{los_txt}",
            ha="center",
            va="center",
            fontsize=9.2,
            fontweight="bold",
            color="#111827",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=color, alpha=0.90),
        )

    for line in lines:
        x1, y1 = line.p1_px
        x2, y2 = line.p2_px
        ax.plot([x1, x2], [y1, y2], color="#111827", lw=2.2, linestyle="--")
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        ax.text(
            mx,
            my - 12,
            line.name,
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#111827",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#fffbeb", edgecolor="#d97706", alpha=0.9),
        )

    if calibrator is not None and calibrator.is_calibrated and calibrator.control_points_px:
        for (px, py), (wx, wy) in zip(calibrator.control_points_px, calibrator.control_points_m):
            ax.scatter(px, py, s=75, marker="D", color="#facc15", edgecolor="#111827", linewidth=1.2, zorder=6)
            ax.text(
                px + 18,
                py - 18,
                f"({wx:.1f}m, {wy:.1f}m)",
                fontsize=7.8,
                fontweight="bold",
                color="#111827",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#fef08a", edgecolor="#ca8a04", alpha=0.9),
                zorder=6,
            )

    ax.set(
        xlim=(0, width),
        ylim=(height, 0),
        aspect="equal",
        xlabel="Image x (pixels)",
        ylabel="Image y (pixels)",
        title=title,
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


def plot_zone_occupancy_and_flow(
    zone_ts: pd.DataFrame,
    crossing_events: pd.DataFrame,
    lines: Sequence[BoundaryLine],
    title_prefix: str = "Phase 2",
    save_path: str | Path | None = None,
    show: bool = True,
) -> plt.Figure:
    """Plot multi-zone occupancy over time alongside cumulative directional screenline crossings."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), sharex=False)

    if not zone_ts.empty:
        for z_name, grp in zone_ts.groupby("zone"):
            g = grp.sort_values("time_s")
            axes[0].plot(g["time_s"], g["occupancy"], lw=1.8, label=z_name)
    axes[0].set(
        xlabel="Source time (seconds)",
        ylabel="Observed occupancy (people)",
        title=f"{title_prefix} | Zone Occupancy Over Time",
        ylim=(0, None),
    )
    axes[0].legend(loc="upper right", ncol=2, fontsize=8.5)
    axes[0].grid(alpha=0.25)

    if not crossing_events.empty:
        for line in lines:
            sub = crossing_events[crossing_events["line"] == line.name].sort_values("time_s")
            if sub.empty:
                continue
            cum_fwd = (sub["direction_sign"] > 0).cumsum()
            axes[1].step(
                sub["time_s"],
                cum_fwd,
                where="post",
                lw=2.0,
                label=f"{line.name} ({line.forward_label})",
            )
    else:
        axes[1].text(0.5, 0.5, "No screenline crossings observed", ha="center", va="center", transform=axes[1].transAxes)
    axes[1].set(
        xlabel="Source time (seconds)",
        ylabel="Cumulative forward crossings",
        title=f"{title_prefix} | Cumulative Screenline Throughput",
        ylim=(0, None),
    )
    if not crossing_events.empty:
        axes[1].legend(loc="upper left", fontsize=8.5)
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_dwell_and_bottlenecks(
    dwell_visits: pd.DataFrame,
    bottlenecks: pd.DataFrame,
    title_prefix: str = "Phase 2",
    save_path: str | Path | None = None,
    show: bool = True,
) -> plt.Figure:
    """Plot observed vs. complete dwell distributions and candidate bottleneck ranking."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    if not bottlenecks.empty:
        ordered = bottlenecks.sort_values("congestion_index", ascending=True)
        colors = [STATUS_COLORS.get(s, "#4a6fa5") for s in ordered["candidate_status"]]
        axes[0].barh(ordered["zone"], ordered["congestion_index"], color=colors, alpha=0.9)
        for idx, (val, drv) in enumerate(zip(ordered["congestion_index"], ordered["drivers"])):
            axes[0].text(min(val + 1.5, 98), idx, f"{val:.1f} ({drv})", va="center", fontsize=8)
        axes[0].set(
            xlim=(0, 115),
            xlabel="Candidate Congestion Index (0-100)",
            title=f"{title_prefix} | Candidate Bottleneck Ranking",
        )
        axes[0].grid(axis="x", alpha=0.25)
    else:
        axes[0].text(0.5, 0.5, "No zone metrics available", ha="center", va="center", transform=axes[0].transAxes)

    if not dwell_visits.empty:
        zones_order = list(bottlenecks["zone"]) if not bottlenecks.empty else sorted(dwell_visits["zone"].unique())
        data_all = [dwell_visits.loc[dwell_visits["zone"] == z, "dwell_s"].to_numpy() for z in zones_order]
        non_empty_labels = [z for z, arr in zip(zones_order, data_all) if len(arr) > 0]
        non_empty_data = [arr for arr in data_all if len(arr) > 0]
        if non_empty_data:
            bp = axes[1].boxplot(non_empty_data, tick_labels=non_empty_labels, vert=False, patch_artist=True)
            for patch in bp["boxes"]:
                patch.set_facecolor("#60a5fa")
                patch.set_alpha(0.65)
            axes[1].set(
                xlabel="Observed visit dwell time (s) — includes censored visits",
                title=f"{title_prefix} | Zone Dwell Distribution",
            )
            axes[1].grid(axis="x", alpha=0.25)
        else:
            axes[1].text(0.5, 0.5, "No zone dwell visits", ha="center", va="center", transform=axes[1].transAxes)
    else:
        axes[1].text(0.5, 0.5, "No zone dwell visits", ha="center", va="center", transform=axes[1].transAxes)

    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_speed_vs_activity_maps(
    enriched_tracks: pd.DataFrame,
    occupancy: pd.DataFrame,
    width: int,
    height: int,
    calibrator: HomographyCalibrator | None = None,
    grid_x: int = 32,
    grid_y: int = 18,
    title_prefix: str = "Phase 2",
    save_path: str | Path | None = None,
    show: bool = True,
) -> plt.Figure:
    """Side-by-side spatial activity (person-seconds) and mean movement speed heatmaps."""
    cal = calibrator or HomographyCalibrator.uncalibrated()
    heat, _, _ = compute_activity_grid(enriched_tracks, occupancy, width, height, grid_x=grid_x, grid_y=grid_y)
    mean_speed, _ = compute_spatial_speed_grid(
        enriched_tracks, width, height, grid_x=grid_x, grid_y=grid_y, use_metric=cal.is_calibrated
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    im0 = axes[0].imshow(
        heat.T, extent=[0, width, height, 0], origin="upper", cmap="magma", interpolation="nearest", aspect="equal"
    )
    fig.colorbar(im0, ax=axes[0], label="Estimated person-seconds / bin")
    axes[0].set(
        xlabel="Image x (pixels)",
        ylabel="Image y (pixels)",
        title=f"{title_prefix} | Cumulative Spatial Activity",
    )

    cmap_speed = plt.cm.viridis.copy()
    cmap_speed.set_bad(color="#e5e7eb")
    im1 = axes[1].imshow(
        mean_speed.T,
        extent=[0, width, height, 0],
        origin="upper",
        cmap=cmap_speed,
        interpolation="nearest",
        aspect="equal",
    )
    unit = "m/s (calibrated)" if cal.is_calibrated else "px/s (uncalibrated)"
    fig.colorbar(im1, ax=axes[1], label=f"Mean speed ({unit})")
    axes[1].set(
        xlabel="Image x (pixels)",
        ylabel="Image y (pixels)",
        title=f"{title_prefix} | Spatial Speed Field (darker = slower)",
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


def export_phase2_bundle(
    output_dir: str | Path,
    zone_summary: pd.DataFrame,
    zone_ts: pd.DataFrame,
    crossing_events: pd.DataFrame,
    crossing_summary: pd.DataFrame,
    dwell_visits: pd.DataFrame,
    dwell_summary: pd.DataFrame,
    bottlenecks: pd.DataFrame,
    metadata: Mapping[str, Any],
    create_zip: bool = True,
) -> Path:
    """Write all Phase 2 analytical CSV tables and optionally package into a ZIP archive."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    zone_summary.to_csv(out / "phase2_zone_summary.csv", index=False)
    zone_ts.to_csv(out / "phase2_zone_timeseries.csv", index=False)
    crossing_events.to_csv(out / "phase2_crossing_events.csv", index=False)
    crossing_summary.to_csv(out / "phase2_crossing_summary.csv", index=False)
    dwell_visits.to_csv(out / "phase2_dwell_visits.csv", index=False)
    dwell_summary.to_csv(out / "phase2_dwell_summary.csv", index=False)
    bottlenecks.to_csv(out / "phase2_candidate_bottlenecks.csv", index=False)

    clean_meta = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in metadata.items()}
    pd.DataFrame([clean_meta]).to_csv(out / "phase2_metadata.csv", index=False)

    if create_zip:
        return Path(shutil.make_archive(str(out), "zip", str(out)))
    return out
