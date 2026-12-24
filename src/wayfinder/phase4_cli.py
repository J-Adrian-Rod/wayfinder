"""Command-line entry point for WAYFINDER Phase 4 Congestion Forecasting."""

from __future__ import annotations

import argparse
from pathlib import Path

from wayfinder.forecast_viz import (
    export_phase4_bundle,
    plot_feature_importance,
    plot_forecast_trajectories,
    plot_horizon_benchmarks,
    summarize_best_models,
)
from wayfinder.forecasting import (
    ForecastConfig,
    evaluate_forecast_models,
    generate_extended_pier_timeseries,
    load_multi_clip_timeseries,
    load_phase2_timeseries,
    resample_zone_timeseries,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="WAYFINDER Phase 4 — Congestion Forecasting Benchmarks")
    parser.add_argument(
        "--phase2-inputs",
        nargs="+",
        default=[],
        help="One or more chronological Phase 2 output folders or ZIP archives",
    )
    parser.add_argument(
        "--extended-pier-demo",
        action="store_true",
        help="Run 15-minute multi-cycle Santa Monica Pier benchmark calibrated to Phase 2 zones",
    )
    parser.add_argument("--step-seconds", type=float, default=5.0, help="Uniform resampling interval in seconds")
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=[1, 3, 6, 12],
        help="Forecast horizons in resampled steps (e.g. 1 3 6 12 -> +5s +15s +30s +60s at 5s step)",
    )
    parser.add_argument("--train-frac", type=float, default=0.70, help="Chronological training fraction")
    parser.add_argument("--output-dir", type=str, default="outputs/phase4_run", help="Output directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    figs_dir = out_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)

    if args.extended_pier_demo:
        zone_ts = generate_extended_pier_timeseries(duration_seconds=900.0, step_seconds=args.step_seconds)
        source_label = "Extended Santa Monica Pier multi-cycle benchmark (15 min)"
    elif len(args.phase2_inputs) == 1:
        zone_ts, meta = load_phase2_timeseries(args.phase2_inputs[0])
        source_label = str(meta.get("source", args.phase2_inputs[0]))
    elif len(args.phase2_inputs) > 1:
        zone_ts = load_multi_clip_timeseries(args.phase2_inputs)
        source_label = f"Multi-clip Phase 2 series ({len(args.phase2_inputs)} clips)"
    else:
        raise SystemExit("Provide --phase2-inputs <zip_or_dir ...> or pass --extended-pier-demo.")

    wide = resample_zone_timeseries(zone_ts, step_seconds=args.step_seconds)
    cfg = ForecastConfig(
        step_seconds=args.step_seconds,
        horizons_steps=tuple(args.horizons),
        train_frac=args.train_frac,
    )

    metrics_df, preds_df, imp_df, diag = evaluate_forecast_models(wide, cfg=cfg)
    best_df = summarize_best_models(metrics_df)

    print(f"Source: {source_label}")
    print(f"Resampled bins: {diag['n_bins']} ({diag['duration_s']}s at {diag['step_seconds']}s step)")
    if diag["warnings"]:
        print("\nDATA-SUFFICIENCY WARNINGS:")
        for w in diag["warnings"]:
            print("  -", w)

    if not metrics_df.empty:
        print("\n=== Mean RMSE & MAE by Model (All Zones & Horizons) ===")
        overall = (
            metrics_df.groupby("model", as_index=False)
            .agg(mean_mae=("mae", "mean"), mean_rmse=("rmse", "mean"), mean_skill_pct=("skill_vs_persistence_pct", "mean"))
            .sort_values("mean_rmse")
        )
        print(overall.round(3).to_string(index=False))

        print("\n=== Best Model per Zone & Horizon ===")
        print(best_df.to_string(index=False))

    plot_forecast_trajectories(
        preds_df,
        zones=["NW Pier Waiting Corner", "Scramble Crosswalk"],
        save_path=figs_dir / "forecast_comparison.png",
        show=False,
    )
    plot_horizon_benchmarks(metrics_df, save_path=figs_dir / "model_benchmark_by_horizon.png", show=False)
    plot_feature_importance(imp_df, save_path=figs_dir / "feature_importance.png", show=False)

    archive = export_phase4_bundle(
        output_dir=out_dir,
        metrics_df=metrics_df,
        best_models_df=best_df,
        predictions_df=preds_df,
        importance_df=imp_df,
        metadata={
            "source": source_label,
            "diagnostics": diag,
            "horizons_steps": list(cfg.horizons_steps),
            "lags": list(cfg.lags),
            "rolling_windows": list(cfg.rolling_windows),
        },
    )
    print(f"\nExported Phase 4 bundle: {archive}")


if __name__ == "__main__":
    main()
