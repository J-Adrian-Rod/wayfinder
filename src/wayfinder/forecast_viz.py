"""Phase 4 congestion forecasting visualizations and ZIP bundle export."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_COLORS = {
    "Persistence": "#64748b",
    "Rolling Mean": "#94a3b8",
    "Ridge": "#0ea5e9",
    "Random Forest": "#10b981",
    "Gradient Boosting": "#f59e0b",
}


def summarize_best_models(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Select the lowest-RMSE model per (zone, horizon_s) and compare against Persistence."""
    if metrics_df.empty:
        return pd.DataFrame()
    best_rows = []
    for (zone, h_s), grp in metrics_df.groupby(["zone", "horizon_s"]):
        best = grp.sort_values("rmse").iloc[0]
        pers = grp[grp["model"] == "Persistence"]
        pers_rmse = float(pers["rmse"].iloc[0]) if not pers.empty else np.nan
        best_rows.append(
            {
                "zone": zone,
                "horizon_s": float(h_s),
                "best_model": str(best["model"]),
                "best_mae": float(best["mae"]),
                "best_rmse": float(best["rmse"]),
                "persistence_rmse": pers_rmse,
                "skill_vs_persistence_pct": float(best["skill_vs_persistence_pct"]),
                "r2": float(best["r2"]) if pd.notna(best["r2"]) else np.nan,
                "pi90_half_width": float(best["pi90_half_width"]),
            }
        )
    return pd.DataFrame(best_rows).sort_values(["zone", "horizon_s"]).reset_index(drop=True)


def plot_forecast_trajectories(
    predictions_df: pd.DataFrame,
    horizon_s: float | None = None,
    zones: Sequence[str] | None = None,
    title_prefix: str = "Phase 4",
    save_path: str | Path | None = None,
    show: bool = True,
) -> plt.Figure:
    """Plot held-out test actual vs. Persistence vs. Best ML forecast with 90% prediction bands."""
    if predictions_df.empty:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(0.5, 0.5, "No forecast predictions available", ha="center", va="center", transform=ax.transAxes)
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
        else:
            plt.close(fig)
        return fig

    avail_h = sorted(predictions_df["horizon_s"].unique())
    chosen_h = horizon_s if (horizon_s in avail_h) else avail_h[min(1, len(avail_h) - 1)]
    sub_h = predictions_df[predictions_df["horizon_s"] == chosen_h]

    avail_zones = list(sub_h["zone"].unique())
    plot_zones = [z for z in (zones or avail_zones[:2]) if z in avail_zones][:3]

    fig, axes = plt.subplots(len(plot_zones), 1, figsize=(13, 3.8 * len(plot_zones)), sharex=False)
    if len(plot_zones) == 1:
        axes = [axes]

    for ax, zone in zip(axes, plot_zones):
        g = sub_h[sub_h["zone"] == zone].sort_values("target_time_s")
        best_name = str(g["best_ml_model"].iloc[0])
        ax.fill_between(
            g["target_time_s"],
            g["pi90_lower"],
            g["pi90_upper"],
            color="#0ea5e9",
            alpha=0.18,
            label="90% residual interval",
        )
        ax.plot(g["target_time_s"], g["actual_occupancy"], color="#0f172a", lw=2.0, label="Actual occupancy")
        ax.plot(
            g["target_time_s"],
            g["persistence_pred"],
            color="#64748b",
            lw=1.4,
            ls="--",
            alpha=0.8,
            label="Persistence baseline",
        )
        ax.plot(
            g["target_time_s"],
            g["best_ml_pred"],
            color="#0ea5e9",
            lw=2.0,
            label=f"Best ML ({best_name})",
        )
        ax.set(
            xlabel="Target time (seconds, held-out chronological test window)",
            ylabel="Occupancy (people)",
            title=f"{title_prefix} | {zone} — +{chosen_h:g}s Ahead Forecast",
            ylim=(0, None),
        )
        ax.legend(loc="upper right", ncol=2, fontsize=8.5)
        ax.grid(alpha=0.25)

    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_horizon_benchmarks(
    metrics_df: pd.DataFrame,
    title_prefix: str = "Phase 4",
    save_path: str | Path | None = None,
    show: bool = True,
) -> plt.Figure:
    """Plot RMSE across forecast horizons per model alongside a Zone x Horizon Persistence Skill heatmap."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    if metrics_df.empty:
        for ax in axes:
            ax.text(0.5, 0.5, "No benchmark metrics", ha="center", va="center", transform=ax.transAxes)
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
        else:
            plt.close(fig)
        return fig

    avg_rmse = metrics_df.groupby(["horizon_s", "model"], as_index=False)["rmse"].mean()
    for m_name in ["Persistence", "Rolling Mean", "Ridge", "Random Forest", "Gradient Boosting"]:
        sub = avg_rmse[avg_rmse["model"] == m_name].sort_values("horizon_s")
        if sub.empty:
            continue
        is_base = m_name in {"Persistence", "Rolling Mean"}
        axes[0].plot(
            sub["horizon_s"],
            sub["rmse"],
            marker="o",
            lw=1.8 if is_base else 2.4,
            ls="--" if is_base else "-",
            color=MODEL_COLORS.get(m_name, "#334155"),
            label=m_name,
        )
    axes[0].set(
        xlabel="Forecast horizon (seconds ahead)",
        ylabel="Mean RMSE across zones (people)",
        title=f"{title_prefix} | Model RMSE by Forecast Horizon",
    )
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.25)

    # Best ML skill vs persistence heatmap (Zone x Horizon)
    ml_only = metrics_df[~metrics_df["model"].isin(["Persistence", "Rolling Mean"])]
    best_skill = (
        ml_only.groupby(["zone", "horizon_s"])["skill_vs_persistence_pct"]
        .max()
        .unstack()
    )
    mat = best_skill.to_numpy(dtype=float)
    vmax = max(25.0, float(np.nanmax(np.abs(mat)))) if mat.size else 25.0
    im = axes[1].imshow(mat, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
    fig.colorbar(im, ax=axes[1], label="Best ML Skill vs. Persistence (%)")
    axes[1].set_xticks(range(len(best_skill.columns)))
    axes[1].set_xticklabels([f"+{h:g}s" for h in best_skill.columns], fontsize=9)
    axes[1].set_yticks(range(len(best_skill.index)))
    axes[1].set_yticklabels([z if len(z) <= 20 else z[:18] + "…" for z in best_skill.index], fontsize=8.5)
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            val = mat[r, c]
            txt = f"{val:+.1f}%" if np.isfinite(val) else "n/a"
            axes[1].text(c, r, txt, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0f172a")
    axes[1].set(
        xlabel="Forecast horizon",
        ylabel="Zone",
        title=f"{title_prefix} | Best ML Skill vs. Persistence (+ = beats naive)",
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


def plot_feature_importance(
    importance_df: pd.DataFrame,
    top_n: int = 12,
    title_prefix: str = "Phase 4",
    save_path: str | Path | None = None,
    show: bool = True,
) -> plt.Figure:
    """Plot top aggregated Gradient Boosting lag/rolling/cross-zone feature importances."""
    fig, ax = plt.subplots(figsize=(10, 5.2))
    if importance_df.empty:
        ax.text(0.5, 0.5, "No feature importances", ha="center", va="center", transform=ax.transAxes)
    else:
        agg = (
            importance_df.groupby("feature", as_index=False)["importance"]
            .mean()
            .sort_values("importance", ascending=False)
            .head(top_n)
            .iloc[::-1]
        )
        colors = ["#f59e0b" if f.startswith("other_") or f.startswith("total_") else "#0ea5e9" for f in agg["feature"]]
        ax.barh(agg["feature"], agg["importance"], color=colors, alpha=0.9)
        ax.set(
            xlabel="Mean normalized importance (blue = own-zone lag/rolling, amber = cross-zone coupling)",
            title=f"{title_prefix} | Top Predictive Congestion Features",
        )
        ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def export_phase4_bundle(
    output_dir: str | Path,
    metrics_df: pd.DataFrame,
    best_models_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    importance_df: pd.DataFrame,
    metadata: Mapping[str, Any],
    create_zip: bool = True,
) -> Path:
    """Write Phase 4 benchmark CSVs and optionally package into a ZIP archive."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    metrics_df.to_csv(out / "phase4_model_metrics.csv", index=False)
    best_models_df.to_csv(out / "phase4_best_models.csv", index=False)
    predictions_df.to_csv(out / "phase4_test_predictions.csv", index=False)
    importance_df.to_csv(out / "phase4_feature_importance.csv", index=False)

    clean_meta = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in metadata.items()}
    pd.DataFrame([clean_meta]).to_csv(out / "phase4_metadata.csv", index=False)

    if create_zip:
        return Path(shutil.make_archive(str(out), "zip", str(out)))
    return out
