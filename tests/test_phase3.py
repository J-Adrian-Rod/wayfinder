"""Unit and integration tests for WAYFINDER Phase 3 Route Discovery."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

from wayfinder.routes import (
    RouteClusteringConfig,
    cluster_trajectories_dbscan,
    compress_zone_sequence,
    compute_cluster_stability,
    compute_od_matrix,
    extract_trajectory_features,
    resample_polyline,
    sweep_dbscan_eps,
)
from wayfinder.routes_viz import export_phase3_bundle
from wayfinder.spatial import (
    HomographyCalibrator,
    default_plaza_zones,
    enrich_tracks_with_kinematics,
    generate_synthetic_plaza_scenario,
)


def test_resample_polyline_arc_length_and_stationary():
    # Straight horizontal segment 0 -> 100
    pts = resample_polyline(np.array([0.0, 20.0, 100.0]), np.array([5.0, 5.0, 5.0]), n_points=5)
    assert pts.shape == (5, 2)
    assert np.allclose(pts[:, 0], [0.0, 25.0, 50.0, 75.0, 100.0])
    assert np.allclose(pts[:, 1], 5.0)

    # Stationary point
    stat = resample_polyline(np.array([10.0, 10.0, 10.0]), np.array([20.0, 20.0, 20.0]), n_points=4)
    assert stat.shape == (4, 2)
    assert np.allclose(stat[:, 0], 10.0)
    assert np.allclose(stat[:, 1], 20.0)


def test_compress_zone_sequence():
    assert compress_zone_sequence(["A", "A", "Outside", "B", "B", "C"]) == "A -> B -> C"
    assert compress_zone_sequence(["Outside", "Outside"]) == "Outside"


def test_phase3_end_to_end_on_synthetic_multi_route_plaza(tmp_path: Path):
    tracks, occ, meta = generate_synthetic_plaza_scenario(n_people=45, n_frames=300, seed=42)
    w, h = meta["width_px"], meta["height_px"]
    zones, _ = default_plaza_zones(w, h)
    cal = HomographyCalibrator.from_point_pairs(
        [(0, 0), (w, 0), (w, h), (0, h)],
        [(0.0, 0.0), (32.0, 0.0), (32.0, 18.0), (0.0, 18.0)],
    )
    enriched = enrich_tracks_with_kinematics(tracks, occ, zones=zones, calibrator=cal)
    cfg = RouteClusteringConfig(dbscan_eps=0.10, dbscan_min_samples=3)

    features, vecs = extract_trajectory_features(enriched, w, h, calibrator=cal, cfg=cfg)
    assert len(features) >= 35
    assert vecs.shape == (len(features), 2 * cfg.n_resample)
    assert (features["straightness"].between(0.0, 1.0)).all()
    assert features["is_through_trip"].sum() >= 25

    clustered, profiles, centroids, metrics = cluster_trajectories_dbscan(features, vecs, w, h, cfg=cfg)
    assert metrics["n_clusters"] >= 2
    assert len(profiles) == metrics["n_clusters"]
    assert len(centroids) == metrics["n_clusters"]
    assert np.isfinite(metrics["silhouette_score"]) and metrics["silhouette_score"] > 0.25

    stab_df, stab_sum = compute_cluster_stability(vecs, clustered["route_cluster"].to_numpy(), cfg=cfg)
    assert len(stab_df) == cfg.stability_runs
    assert stab_sum["mean_ari"] > 0.40

    sweep = sweep_dbscan_eps(vecs, eps_grid=(0.05, 0.10, 0.15), min_samples=3)
    assert len(sweep) == 3

    od, seqs = compute_od_matrix(clustered, zones=zones)
    assert od.shape == (len(zones), len(zones))
    assert od.to_numpy().sum() > 0
    assert not seqs.empty

    archive = export_phase3_bundle(
        output_dir=tmp_path / "p3",
        clustered_features=clustered,
        profiles_df=profiles,
        od_matrix=od,
        zone_sequences=seqs,
        eps_sweep=sweep,
        stability_df=stab_df,
        metadata={"test": True},
    )
    assert archive.is_file()
    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
    assert {
        "phase3_trajectory_features.csv",
        "phase3_route_clusters.csv",
        "phase3_od_matrix.csv",
        "phase3_zone_sequences.csv",
        "phase3_stability.csv",
    }.issubset(names)
