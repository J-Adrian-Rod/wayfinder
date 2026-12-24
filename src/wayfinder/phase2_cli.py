"""Command-line entry point for WAYFINDER Phase 2 Spatial Analytics."""

from __future__ import annotations

import argparse
from pathlib import Path

from wayfinder.spatial import (
    HomographyCalibrator,
    compute_zone_dwell_times,
    compute_zone_timeseries,
    count_boundary_crossings,
    default_plaza_zones,
    enrich_tracks_with_kinematics,
    generate_synthetic_plaza_scenario,
    load_phase1_outputs,
    santa_monica_pier_calibrator,
    santa_monica_pier_zones,
    score_candidate_bottlenecks,
)
from wayfinder.spatial_viz import (
    export_phase2_bundle,
    plot_dwell_and_bottlenecks,
    plot_speed_vs_activity_maps,
    plot_zone_and_screenline_map,
    plot_zone_occupancy_and_flow,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="WAYFINDER Phase 2 — Spatial Analytics & Bottleneck Detection")
    parser.add_argument(
        "--phase1-input",
        type=str,
        default="",
        help="Path to Phase 1 output folder or ZIP archive (contains track_observations.csv & frame_occupancy.csv)",
    )
    parser.add_argument("--synthetic-plaza", action="store_true", help="Run built-in synthetic bottleneck concourse demo")
    parser.add_argument(
        "--zone-preset",
        choices=["default_plaza", "santa_monica_pier"],
        default="default_plaza",
        help="Polygon zone & screenline preset",
    )
    parser.add_argument(
        "--calibration-preset",
        choices=["none", "santa_monica_pier", "demo"],
        default="none",
        help="Planar floor-plane homography preset",
    )
    parser.add_argument("--background-video", type=str, default="", help="Optional video path to use frame 0 as map background")
    parser.add_argument("--calibrate-demo", action="store_true", help="Alias for --calibration-preset demo")
    parser.add_argument("--output-dir", type=str, default="outputs/phase2_run", help="Directory for Phase 2 CSVs & charts")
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

    if args.zone_preset == "santa_monica_pier":
        zones, lines = santa_monica_pier_zones(width, height)
    else:
        zones, lines = default_plaza_zones(width, height)

    background_rgb = None
    if args.background_video:
        import cv2
        from wayfinder.tracking import read_frame_at

        bg_bgr = read_frame_at(args.background_video, 0.0)
        background_rgb = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB)

    cal_preset = "demo" if args.calibrate_demo else args.calibration_preset
    if cal_preset == "santa_monica_pier":
        calibrator = santa_monica_pier_calibrator(width, height)
        print(
            f"Calibrated floor plane: santa_monica_pier (~19.5m curb-to-curb, RMSE={calibrator.reprojection_rmse_m} m; "
            "approximate +/-10-15% without survey control)"
        )
    elif cal_preset == "demo":
        calibrator = HomographyCalibrator.from_point_pairs(
            image_points_px=[(0, 0), (width, 0), (width, height), (0, height)],
            world_points_m=[(0.0, 0.0), (32.0, 0.0), (32.0, 18.0), (0.0, 18.0)],
        )
        print(f"Calibrated floor plane: demo 32m x 18m (RMSE={calibrator.reprojection_rmse_m} m)")
    else:
        calibrator = HomographyCalibrator.uncalibrated()
        print("Uncalibrated mode: speeds reported in px/s; density reported in person-seconds/bin.")

    enriched = enrich_tracks_with_kinematics(tracks, occupancy, zones=zones, calibrator=calibrator)
    zone_ts, zone_summary = compute_zone_timeseries(enriched, occupancy, zones=zones, calibrator=calibrator)
    crossing_events, crossing_summary = count_boundary_crossings(enriched, occupancy, lines=lines)
    dwell_visits, dwell_summary = compute_zone_dwell_times(enriched, occupancy, zones=zones)
    bottlenecks = score_candidate_bottlenecks(zone_summary, dwell_summary, enriched, calibrator=calibrator)

    print("\n=== Zone Summary & Candidate Bottlenecks ===")
    if calibrator.is_calibrated:
        cols = [
            "zone",
            "area_m2",
            "mean_occupancy",
            "peak_density_p_m2",
            "peak_fruin_los",
            "median_speed_m_s",
            "censored_pct",
            "congestion_index",
            "candidate_status",
        ]
    else:
        cols = [
            "zone",
            "mean_occupancy",
            "peak_occupancy",
            "median_speed_px_s",
            "km_median_dwell_s",
            "censored_pct",
            "congestion_index",
            "candidate_status",
            "drivers",
        ]
    print(bottlenecks[cols].to_string(index=False))

    print("\n=== Directed Screenline Crossings ===")
    print(crossing_summary[["line", "forward_count", "reverse_count", "net_flow", "flow_rate_per_min"]].to_string(index=False))

    plot_zone_and_screenline_map(
        enriched,
        zones,
        lines,
        width,
        height,
        bottlenecks=bottlenecks,
        calibrator=calibrator,
        background_rgb=background_rgb,
        save_path=figs_dir / "zone_map.png",
        show=False,
    )
    plot_zone_occupancy_and_flow(
        zone_ts, crossing_events, lines, save_path=figs_dir / "occupancy_and_flow.png", show=False
    )
    plot_dwell_and_bottlenecks(
        dwell_visits, bottlenecks, save_path=figs_dir / "dwell_and_bottlenecks.png", show=False
    )
    plot_speed_vs_activity_maps(
        enriched, occupancy, width, height, calibrator=calibrator, save_path=figs_dir / "speed_vs_activity.png", show=False
    )

    archive = export_phase2_bundle(
        output_dir=out_dir,
        zone_summary=zone_summary,
        zone_ts=zone_ts,
        crossing_events=crossing_events,
        crossing_summary=crossing_summary,
        dwell_visits=dwell_visits,
        dwell_summary=dwell_summary,
        bottlenecks=bottlenecks,
        metadata={
            "source": meta.get("source", "Phase 1 input"),
            "width_px": width,
            "height_px": height,
            "is_calibrated": calibrator.is_calibrated,
            "reprojection_rmse_m": calibrator.reprojection_rmse_m,
            "zones": [z.name for z in zones],
            "screenlines": [l.name for l in lines],
        },
    )
    print(f"\nExported Phase 2 bundle: {archive}")


if __name__ == "__main__":
    main()
