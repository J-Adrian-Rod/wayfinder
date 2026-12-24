"""Command-line entry point for WAYFINDER Phase 3 Route Discovery & O-D Flow Analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

from wayfinder.routes import (
    RouteClusteringConfig,
    cluster_trajectories_dbscan,
    compute_cluster_stability,
    compute_od_matrix,
    extract_trajectory_features,
    sweep_dbscan_eps,
)
from wayfinder.routes_viz import (
    export_phase3_bundle,
    plot_od_matrix_and_behaviors,
    plot_route_clusters_map,
    plot_route_profiles_and_sweep,
)
from wayfinder.spatial import (
    HomographyCalibrator,
    default_plaza_zones,
    enrich_tracks_with_kinematics,
    generate_synthetic_plaza_scenario,
    load_phase1_outputs,
    santa_monica_pier_calibrator,
    santa_monica_pier_zones,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="WAYFINDER Phase 3 — Route Discovery & Origin-Destination Analysis")
    parser.add_argument("--phase1-input", type=str, default="", help="Path to Phase 1 output folder or ZIP archive")
    parser.add_argument("--synthetic-plaza", action="store_true", help="Run built-in synthetic multi-route concourse demo")
    parser.add_argument("--zone-preset", choices=["default_plaza", "santa_monica_pier"], default="default_plaza")
    parser.add_argument("--calibration-preset", choices=["none", "santa_monica_pier", "demo"], default="none")
    parser.add_argument("--background-video", type=str, default="", help="Optional video path for street-frame route overlay")
    parser.add_argument("--eps", type=float, default=0.09, help="DBSCAN eps (normalized RMS path distance)")
    parser.add_argument("--min-samples", type=int, default=3, help="DBSCAN min_samples per route cluster")
    parser.add_argument("--output-dir", type=str, default="outputs/phase3_run", help="Output directory for CSVs and figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    figs_dir = out_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic_plaza:
        tracks, occupancy, meta = generate_synthetic_plaza_scenario()
    elif args.phase1_input:
        tracks, occupancy, meta = load_phase1_outputs(args.phase1_input)
    else:
        raise SystemExit("Provide --phase1-input <dir_or_zip> or pass --synthetic-plaza.")

    width = int(meta.get("width_px", max(1280, int(tracks["x_px"].max()) + 1 if not tracks.empty else 1280)))
    height = int(meta.get("height_px", max(720, int(tracks["y_px"].max()) + 1 if not tracks.empty else 720)))

    zones, _ = santa_monica_pier_zones(width, height) if args.zone_preset == "santa_monica_pier" else default_plaza_zones(width, height)

    if args.calibration_preset == "santa_monica_pier":
        calibrator = santa_monica_pier_calibrator(width, height)
    elif args.calibration_preset == "demo":
        calibrator = HomographyCalibrator.from_point_pairs(
            [(0, 0), (width, 0), (width, height), (0, height)],
            [(0.0, 0.0), (32.0, 0.0), (32.0, 18.0), (0.0, 18.0)],
        )
    else:
        calibrator = HomographyCalibrator.uncalibrated()

    background_rgb = None
    if args.background_video:
        import cv2
        from wayfinder.tracking import read_frame_at

        background_rgb = cv2.cvtColor(read_frame_at(args.background_video, 0.0), cv2.COLOR_BGR2RGB)

    enriched = enrich_tracks_with_kinematics(tracks, occupancy, zones=zones, calibrator=calibrator)
    cfg = RouteClusteringConfig(dbscan_eps=args.eps, dbscan_min_samples=args.min_samples)

    features_df, path_vecs = extract_trajectory_features(enriched, width, height, calibrator=calibrator, cfg=cfg)
    clustered, profiles_df, centroids_px, cluster_metrics = cluster_trajectories_dbscan(
        features_df, path_vecs, width, height, cfg=cfg
    )
    stability_df, stability_summary = compute_cluster_stability(
        path_vecs, clustered["route_cluster"].to_numpy() if not clustered.empty else [], cfg=cfg
    )
    eps_sweep = sweep_dbscan_eps(path_vecs, min_samples=cfg.dbscan_min_samples)
    od_matrix, zone_sequences = compute_od_matrix(clustered, zones=zones, include_outside=False)

    print("=== Phase 3 Route Clustering Summary ===")
    print(cluster_metrics)
    print("Stability (80% subsample ARI):", stability_summary)

    if not profiles_df.empty:
        spd_col = "median_speed_m_s" if calibrator.is_calibrated else "median_speed_px_s"
        cols = ["route_cluster", "trajectory_count", "share_pct", "dominant_sequence", "dominant_behavior", spd_col, "median_straightness"]
        print("\n=== Discovered Route Clusters ===")
        print(profiles_df[cols].to_string(index=False))

    print("\n=== Top Zone Sequences ===")
    print(zone_sequences.head(8).to_string(index=False))

    print("\n=== Origin-Destination Matrix ===")
    print(od_matrix.to_string())

    plot_route_clusters_map(
        enriched,
        clustered,
        centroids_px,
        profiles_df,
        width,
        height,
        background_rgb=background_rgb,
        save_path=figs_dir / "route_clusters_map.png",
        show=False,
    )
    plot_od_matrix_and_behaviors(
        od_matrix,
        clustered,
        save_path=figs_dir / "od_matrix_and_behaviors.png",
        show=False,
    )
    plot_route_profiles_and_sweep(
        profiles_df,
        eps_sweep,
        chosen_eps=cfg.dbscan_eps,
        stability_summary=stability_summary,
        use_metric=calibrator.is_calibrated,
        save_path=figs_dir / "route_profiles.png",
        show=False,
    )

    archive = export_phase3_bundle(
        output_dir=out_dir,
        clustered_features=clustered,
        profiles_df=profiles_df,
        od_matrix=od_matrix,
        zone_sequences=zone_sequences,
        eps_sweep=eps_sweep,
        stability_df=stability_df,
        metadata={
            "source": meta.get("source", "Phase 1 input"),
            "width_px": width,
            "height_px": height,
            "zone_preset": args.zone_preset,
            "is_calibrated": calibrator.is_calibrated,
            "cluster_metrics": cluster_metrics,
            "stability_summary": stability_summary,
        },
    )
    print(f"\nExported Phase 3 bundle: {archive}")


if __name__ == "__main__":
    main()
