"""Unit and integration tests for WAYFINDER Phase 4 Congestion Forecasting."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wayfinder.forecast_viz import export_phase4_bundle, summarize_best_models
from wayfinder.forecasting import (
    ForecastConfig,
    build_supervised_forecast_dataset,
    evaluate_forecast_models,
    generate_extended_pier_timeseries,
    load_phase2_timeseries,
    resample_zone_timeseries,
)


def test_build_supervised_dataset_is_strictly_leak_free():
    # Simple linearly increasing series: occupancy(t) == t
    idx = np.arange(0.0, 20.0, 1.0)
    wide = pd.DataFrame({"ZoneA": idx, "ZoneB": idx * 2.0}, index=idx)
    wide.index.name = "time_s"

    X, y, target_t = build_supervised_forecast_dataset(
        wide, target_zone="ZoneA", horizon_steps=3, lags=(1, 2), rolling_windows=(3,), include_cross_zone=True
    )
    assert not X.empty
    # Every row at origin time t must predict target y == t + 3, while own_lag_0 == t and own_lag_1 == t - 1
    origins = X.index.to_numpy(dtype=float)
    assert np.allclose(X["own_lag_0"].to_numpy(), origins)
    assert np.allclose(X["own_lag_1"].to_numpy(), origins - 1.0)
    assert np.allclose(y.to_numpy(), origins + 3.0)
    assert np.allclose(target_t.to_numpy(), origins + 3.0)
    assert np.allclose(X["other_zoneb_lag_0"].to_numpy(), origins * 2.0)


def test_short_clip_triggers_data_sufficiency_warning(tmp_path: Path):
    # Create a tiny 5-second Phase 2 ZIP to test loader + short-clip warning
    rows = [
        {"frame": i, "time_s": i * 0.2, "sample_seconds": 0.2, "zone": "NW", "occupancy": 10 + (i % 4)}
        for i in range(25)
    ]
    ts_df = pd.DataFrame(rows)
    p2_zip = tmp_path / "p2_short.zip"
    csv_path = tmp_path / "phase2_zone_timeseries.csv"
    ts_df.to_csv(csv_path, index=False)
    with zipfile.ZipFile(p2_zip, "w") as zf:
        zf.write(csv_path, arcname="phase2_zone_timeseries.csv")

    loaded_ts, _ = load_phase2_timeseries(p2_zip)
    wide = resample_zone_timeseries(loaded_ts, step_seconds=0.2)
    cfg = ForecastConfig(step_seconds=0.2, horizons_steps=(1, 2), lags=(1, 2), rolling_windows=(3,))
    metrics, preds, imp, diag = evaluate_forecast_models(wide, cfg=cfg)

    assert diag["data_sufficient"] is False
    assert len(diag["warnings"]) >= 1
    assert not metrics.empty
    assert not preds.empty


def test_extended_pier_benchmark_beats_persistence_and_exports(tmp_path: Path):
    zone_ts = generate_extended_pier_timeseries(duration_seconds=900.0, step_seconds=5.0, seed=42)
    wide = resample_zone_timeseries(zone_ts, step_seconds=5.0)
    cfg = ForecastConfig(step_seconds=5.0, horizons_steps=(1, 3, 6), lags=(1, 2, 3, 6), rolling_windows=(3, 6))

    metrics, preds, imp, diag = evaluate_forecast_models(wide, cfg=cfg)
    assert diag["data_sufficient"] is True
    assert set(metrics["model"].unique()) == {
        "Persistence",
        "Rolling Mean",
        "Ridge",
        "Random Forest",
        "Gradient Boosting",
    }

    # On multi-cycle Pier dynamics, ML models should outperform naive Persistence on average RMSE
    avg = metrics.groupby("model")["rmse"].mean()
    best_ml_rmse = min(avg["Ridge"], avg["Random Forest"], avg["Gradient Boosting"])
    assert best_ml_rmse < avg["Persistence"]

    best_df = summarize_best_models(metrics)
    assert not best_df.empty
    assert (preds["pi90_upper"] >= preds["pi90_lower"]).all()

    archive = export_phase4_bundle(
        output_dir=tmp_path / "p4",
        metrics_df=metrics,
        best_models_df=best_df,
        predictions_df=preds,
        importance_df=imp,
        metadata={"test": True},
    )
    assert archive.is_file()
    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
    assert {
        "phase4_model_metrics.csv",
        "phase4_best_models.csv",
        "phase4_test_predictions.csv",
        "phase4_feature_importance.csv",
        "phase4_metadata.csv",
    }.issubset(names)
