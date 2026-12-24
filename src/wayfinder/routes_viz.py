"""Phase 3 visualizations (route cluster map, O-D matrix, behaviors, eps sweep) and ZIP export."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROUTE_PALETTE = [
    "#0ea5e9",  # sky blue
    "#ef4444",  # red
    "#10b981",  # emerald
    "#f59e0b",  # amber
    "#8b5cf6",  # violet
    "#ec4899",  # pink
    "#14b8a6",  # teal
    "#f97316",  # orange
]

BEHAVIOR_COLORS = {
    "Direct Transit": "#10b981",
    "Meandering / Browsing": "#f59e0b",
    "Stationary / Waiting": "#ef4444",
}


def plot_route_clusters_map(
    enriched_tracks: pd.DataFrame,
    clustered_features: pd.DataFrame,
    centroids_px: Mapping[int, np.ndarray],
    profiles_df: pd.DataFrame,
    width: int,
    height: int,
    background_rgb: np.ndarray | None = None,
    title: str = "WAYFINDER Phase 3 | Discovered Pedestrian Route Clusters",
    save_path: str | Path | None = None,
    show: bool = True,
) -> plt.Figure:
    """Plot clustered pedestrian trajectories and bold directional route centroids over the scene."""
    fig, ax = plt.subplots(figsize=(13, 7))
    if background_rgb is not None:
        ax.imshow(background_rgb, alpha=0.55)
    else:
        ax.set_facecolor("#f8fafc")

    # Map each (track_id, start_s, end_s) segment to its cluster label
    if not enriched_tracks.empty and not clustered_features.empty:
        # Re-match segments deterministically using track_id + time bounds
        for _, row in clustered_features.iterrows():
            cid = int(row["route_cluster"])
            tid = int(row["track_id"])
            seg = enriched_tracks[
                (enriched_tracks["track_id"] == tid)
                & (enriched_tracks["time_s"] >= float(row["start_s"]) - 1e-4)
                & (enriched_tracks["time_s"] <= float(row["end_s"]) + 1e-4)
            ].sort_values("frame")
            if len(seg) < 2:
                continue
            if cid == -1:
                ax.plot(seg["x_px"], seg["y_px"], color="#94a3b8", lw=0.8, alpha=0.35, linestyle=":")
            else:
                color = ROUTE_PALETTE[(cid - 1) % len(ROUTE_PALETTE)]
                ax.plot(seg["x_px"], seg["y_px"], color=color, lw=1.2, alpha=0.45)

    # Overlay bold directional centroid polylines
    count_lookup = (
        dict(zip(profiles_df["route_cluster"], profiles_df["trajectory_count"]))
        if not profiles_df.empty
        else {}
    )
    for cid, pts in sorted(centroids_px.items()):
        color = ROUTE_PALETTE[(cid - 1) % len(ROUTE_PALETTE)]
        ax.plot(pts[:, 0], pts[:, 1], color="white", lw=5.2, alpha=0.85, zorder=5)
        ax.plot(pts[:, 0], pts[:, 1], color=color, lw=3.0, alpha=0.95, zorder=6)

        # Draw direction arrow on final segment if centroid actually displaced
        dx = float(pts[-1, 0] - pts[0, 0])
        dy = float(pts[-1, 1] - pts[0, 1])
        if np.hypot(dx, dy) >= 20.0:
            ax.annotate(
                "",
                xy=(pts[-1, 0], pts[-1, 1]),
                xytext=(pts[-2, 0], pts[-2, 1]),
                arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.65", color=color, lw=2.8),
                zorder=7,
            )
        else:
            ax.scatter(pts[0, 0], pts[0, 1], s=110, color=color, edgecolor="white", linewidth=2.0, zorder=7)

        mid = pts[len(pts) // 2]
        n_traj = count_lookup.get(cid, 0)
        ax.text(
            mid[0],
            mid[1] - 18,
            f"R{cid} (n={n_traj})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=color, alpha=0.92),
            zorder=8,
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


def plot_od_matrix_and_behaviors(
    od_matrix: pd.DataFrame,
    clustered_features: pd.DataFrame,
    title_prefix: str = "Phase 3",
    save_path: str | Path | None = None,
    show: bool = True,
) -> plt.Figure:
    """Plot Origin-Destination transition matrix heatmap alongside guest behavior breakdown."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    if not od_matrix.empty:
        mat = od_matrix.to_numpy(dtype=float)
        im = axes[0].imshow(mat, cmap="YlGnBu", aspect="auto")
        fig.colorbar(im, ax=axes[0], label="Trajectory segments")
        labels = [str(z) for z in od_matrix.index]
        short_labels = [lbl if len(lbl) <= 18 else lbl[:16] + "…" for lbl in labels]
        axes[0].set_xticks(range(len(labels)))
        axes[0].set_yticks(range(len(labels)))
        axes[0].set_xticklabels(short_labels, rotation=30, ha="right", fontsize=8.5)
        axes[0].set_yticklabels(short_labels, fontsize=8.5)
        thresh = mat.max() * 0.55 if mat.size and mat.max() > 0 else 1.0
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                val = int(mat[r, c])
                axes[0].text(
                    c,
                    r,
                    str(val),
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="bold" if val > 0 else "normal",
                    color="white" if val >= thresh and val > 0 else "#0f172a",
                )
        axes[0].set(
            xlabel="Destination Zone",
            ylabel="Origin Zone",
            title=f"{title_prefix} | Origin-Destination Flow Matrix",
        )
    else:
        axes[0].text(0.5, 0.5, "No O-D transitions", ha="center", va="center", transform=axes[0].transAxes)

    if not clustered_features.empty:
        counts = clustered_features["behavior_type"].value_counts()
        order = [b for b in ["Direct Transit", "Meandering / Browsing", "Stationary / Waiting"] if b in counts.index]
        vals = [int(counts[b]) for b in order]
        total = max(sum(vals), 1)
        colors = [BEHAVIOR_COLORS.get(b, "#64748b") for b in order]
        bars = axes[1].bar(order, vals, color=colors, alpha=0.9, width=0.55)
        for bar, v in zip(bars, vals):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2.0,
                v + max(vals) * 0.02,
                f"{v} ({v / total * 100:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        axes[1].set(
            ylabel="Trajectory segments",
            ylim=(0, max(vals) * 1.18 if vals else 1),
            title=f"{title_prefix} | Movement Behavior Breakdown",
        )
        axes[1].grid(axis="y", alpha=0.25)
    else:
        axes[1].text(0.5, 0.5, "No trajectories", ha="center", va="center", transform=axes[1].transAxes)

    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_route_profiles_and_sweep(
    profiles_df: pd.DataFrame,
    eps_sweep_df: pd.DataFrame,
    chosen_eps: float,
    stability_summary: Mapping[str, Any],
    use_metric: bool = False,
    title_prefix: str = "Phase 3",
    save_path: str | Path | None = None,
    show: bool = True,
) -> plt.Figure:
    """Plot top discovered route cluster profiles alongside DBSCAN eps sensitivity & ARI stability."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    if not profiles_df.empty:
        top = profiles_df.head(8).iloc[::-1]
        colors = [ROUTE_PALETTE[(int(cid) - 1) % len(ROUTE_PALETTE)] for cid in top["route_cluster"]]
        labels = [
            f"R{int(r.route_cluster)}: {r.dominant_sequence[:28]}"
            for r in top.itertuples()
        ]
        axes[0].barh(labels, top["trajectory_count"], color=colors, alpha=0.9)
        spd_col = "median_speed_m_s" if use_metric else "median_speed_px_s"
        unit = "m/s" if use_metric else "px/s"
        max_c = float(top["trajectory_count"].max())
        for idx, row in enumerate(top.itertuples()):
            spd = getattr(row, spd_col)
            spd_txt = f"{spd:.2f} {unit}" if pd.notna(spd) else "n/a"
            axes[0].text(
                row.trajectory_count + max_c * 0.02,
                idx,
                f"n={row.trajectory_count} ({row.share_pct:.0f}%) | {spd_txt} | str={row.median_straightness:.2f}",
                va="center",
                fontsize=8,
            )
        axes[0].set(
            xlim=(0, max_c * 1.55),
            xlabel="Clustered trajectory segments",
            title=f"{title_prefix} | Top Discovered Route Clusters",
        )
        axes[0].grid(axis="x", alpha=0.25)
    else:
        axes[0].text(0.5, 0.5, "No clusters discovered at current eps", ha="center", va="center", transform=axes[0].transAxes)

    if not eps_sweep_df.empty:
        ax_l = axes[1]
        ax_r = ax_l.twinx()
        l1 = ax_l.plot(eps_sweep_df["eps"], eps_sweep_df["n_clusters"], marker="o", color="#0ea5e9", lw=2, label="Clusters")
        l2 = ax_r.plot(eps_sweep_df["eps"], eps_sweep_df["noise_pct"], marker="s", color="#ef4444", lw=2, ls="--", label="Noise %")
        ax_l.axvline(chosen_eps, color="#111827", ls=":", lw=1.8)
        ari_txt = (
            f"Subsample stability ARI: {stability_summary['mean_ari']:.2f} ± {stability_summary['std_ari']:.2f}"
            if pd.notna(stability_summary.get("mean_ari"))
            else "Stability ARI: n/a"
        )
        ax_l.set(
            xlabel="DBSCAN eps (normalized RMS path distance)",
            ylabel="Number of clusters",
            title=f"{title_prefix} | eps Sensitivity ({ari_txt})",
        )
        ax_r.set_ylabel("Noise trajectories (%)")
        lines = l1 + l2
        ax_l.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=8.5)
        ax_l.grid(alpha=0.25)
    else:
        axes[1].text(0.5, 0.5, "No eps sweep data", ha="center", va="center", transform=axes[1].transAxes)

    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def export_phase3_bundle(
    output_dir: str | Path,
    clustered_features: pd.DataFrame,
    profiles_df: pd.DataFrame,
    od_matrix: pd.DataFrame,
    zone_sequences: pd.DataFrame,
    eps_sweep: pd.DataFrame,
    stability_df: pd.DataFrame,
    metadata: Mapping[str, Any],
    create_zip: bool = True,
) -> Path:
    """Export all Phase 3 CSV tables and optionally package into a ZIP archive."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    clustered_features.to_csv(out / "phase3_trajectory_features.csv", index=False)
    profiles_df.to_csv(out / "phase3_route_clusters.csv", index=False)
    od_matrix.to_csv(out / "phase3_od_matrix.csv", index=True)
    zone_sequences.to_csv(out / "phase3_zone_sequences.csv", index=False)
    eps_sweep.to_csv(out / "phase3_eps_sweep.csv", index=False)
    stability_df.to_csv(out / "phase3_stability.csv", index=False)

    clean_meta = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in metadata.items()}
    pd.DataFrame([clean_meta]).to_csv(out / "phase3_metadata.csv", index=False)

    if create_zip:
        return Path(shutil.make_archive(str(out), "zip", str(out)))
    return out
