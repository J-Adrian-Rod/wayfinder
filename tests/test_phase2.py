"""Unit and integration tests for WAYFINDER Phase 2 Spatial Analytics."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wayfinder.spatial import (
    BoundaryLine,
    HomographyCalibrator,
    ZonePolygon,
    compute_zone_dwell_times,
    compute_zone_timeseries,
    count_boundary_crossings,
    default_plaza_zones,
    enrich_tracks_with_kinematics,
    generate_synthetic_plaza_scenario,
    kaplan_meier_median,
    load_phase1_outputs,
    score_candidate_bottlenecks,
)
from wayfinder.spatial_viz import export_phase2_bundle


def test_homography_calibrator_transform_and_area():
    # Exact 100 px = 1 meter scaling
    cal = HomographyCalibrator.from_point_pairs(
        image_points_px=[(0, 0), (1000, 0), (1000, 500), (0, 500)],
        world_points_m=[(0.0, 0.0), (10.0, 0.0), (10.0, 5.0), (0.0, 5.0)],
    )
    assert cal.is_calibrated
    assert cal.reprojection_rmse_m == pytest.approx(0.0, abs=1e-4)

    pts = cal.transform_points(np.array([[250.0, 200.0]]))
    assert pts[0, 0] == pytest.approx(2.5, abs=1e-4)
    assert pts[0, 1] == pytest.approx(2.0, abs=1e-4)

    zone = ZonePolygon("Box", ((100, 100), (300, 100), (300, 400), (100, 400)))
    assert cal.polygon_area_m2(zone) == pytest.approx(6.0, abs=1e-4)


def test_load_phase1_outputs_v2_schema_and_zip(tmp_path: Path):
    # Test v2 schema (6 columns, without box_w_px / box_h_px) inside a ZIP
    v2_tracks = pd.DataFrame(
        [[0, 0.0, 1, 100.0, 200.0, 0.9], [1, 0.1, 1, 110.0, 200.0, 0.9]],
        columns=["frame", "time_s", "track_id", "x_px", "y_px", "confidence"],
    )
    v2_occ = pd.DataFrame(
        [[0, 0.0, 1, 1, 0.1], [1, 0.1, 1, 1, 0.1]],
        columns=["frame", "time_s", "detected_count", "tracked_count", "sample_seconds"],
    )
    folder = tmp_path / "p1_v2"
    folder.mkdir()
    v2_tracks.to_csv(folder / "track_observations.csv", index=False)
    v2_occ.to_csv(folder / "frame_occupancy.csv", index=False)

    zpath = tmp_path / "p1_v2.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.write(folder / "track_observations.csv", arcname="track_observations.csv")
        zf.write(folder / "frame_occupancy.csv", arcname="frame_occupancy.csv")

    t_loaded, o_loaded, meta = load_phase1_outputs(zpath)
    assert len(t_loaded) == 2
    assert len(o_loaded) == 2
    assert isinstance(meta, dict)


def test_boundary_crossings_directional_and_gap_safe():
    # Vertical screenline at x=100 from y=0 to y=200 (p1=(100,0) -> p2=(100,200))
    # Track 1 crosses left->right (forward) cleanly.
    # Track 2 crosses right->left (reverse) cleanly.
    # Track 3 jumps across x=100 across a 2.0s occlusion gap -> MUST NOT count.
    line = BoundaryLine("Gate", (100.0, 0.0), (100.0, 200.0), "eastbound", "westbound")
    zones = [ZonePolygon("All", ((0, 0), (200, 0), (200, 200), (0, 200)))]

    tracks = pd.DataFrame(
        [
            [0, 0.0, 1, 80.0, 100.0, 0.9],
            [1, 0.1, 1, 120.0, 100.0, 0.9],
            [0, 0.0, 2, 120.0, 100.0, 0.9],
            [1, 0.1, 2, 80.0, 100.0, 0.9],
            [0, 0.0, 3, 80.0, 100.0, 0.9],
            [20, 2.0, 3, 120.0, 100.0, 0.9],  # gap > 0.5s
        ],
        columns=["frame", "time_s", "track_id", "x_px", "y_px", "confidence"],
    )
    occupancy = pd.DataFrame(
        {
            "frame": [0, 1, 20],
            "time_s": [0.0, 0.1, 2.0],
            "sample_seconds": [0.1, 0.1, 0.1],
        }
    )

    enriched = enrich_tracks_with_kinematics(tracks, occupancy, zones=zones)
    events, summary = count_boundary_crossings(enriched, occupancy, lines=[line])

    assert len(events) == 2
    by_track = events.set_index("track_id")["direction_sign"].to_dict()
    assert by_track == {1: 1, 2: -1}
    assert int(summary.loc[0, "forward_count"]) == 1
    assert int(summary.loc[0, "reverse_count"]) == 1
    assert int(summary.loc[0, "net_flow"]) == 0


def test_dwell_censoring_and_kaplan_meier():
    # KM check: 4 visits; 3 complete at 2s, 4s, 6s and 1 right-censored at 8s -> median at 6s (or 4s depending on <=0.5)
    # At t=2: S = 3/4 = 0.75; at t=4: S = 0.75 * (2/3) = 0.50 -> median = 4.0s
    assert kaplan_meier_median(np.array([2.0, 4.0, 6.0, 8.0]), np.array([True, True, True, False])) == pytest.approx(4.0)

    zones = [
        ZonePolygon("Entry", ((0, 0), (50, 0), (50, 100), (0, 100))),
        ZonePolygon("Mid", ((50, 0), (150, 0), (150, 100), (50, 100))),
        ZonePolygon("Exit", ((150, 0), (200, 0), (200, 100), (150, 100))),
    ]
    # Track 1 enters Mid from Entry and exits to Exit -> complete visit in Mid
    # Track 2 enters Mid from Entry and stays until end of clip -> right-censored in Mid
    tracks = pd.DataFrame(
        [
            [0, 0.0, 1, 25.0, 50.0, 0.9],
            [1, 0.5, 1, 75.0, 50.0, 0.9],
            [2, 1.0, 1, 125.0, 50.0, 0.9],
            [3, 1.5, 1, 175.0, 50.0, 0.9],
            [0, 0.0, 2, 25.0, 50.0, 0.9],
            [1, 0.5, 2, 75.0, 50.0, 0.9],
            [2, 1.0, 2, 100.0, 50.0, 0.9],
            [3, 1.5, 2, 125.0, 50.0, 0.9],
        ],
        columns=["frame", "time_s", "track_id", "x_px", "y_px", "confidence"],
    )
    occupancy = pd.DataFrame({"frame": [0, 1, 2, 3], "time_s": [0.0, 0.5, 1.0, 1.5], "sample_seconds": [0.5] * 4})
    enriched = enrich_tracks_with_kinematics(tracks, occupancy, zones=zones)
    visits, summary = compute_zone_dwell_times(enriched, occupancy, zones=zones)

    mid_visits = visits[visits["zone"] == "Mid"].sort_values("track_id").reset_index(drop=True)
    assert len(mid_visits) == 2
    assert bool(mid_visits.loc[0, "is_complete"]) is True
    assert bool(mid_visits.loc[1, "right_censored"]) is True
    assert bool(mid_visits.loc[1, "is_complete"]) is False

    mid_sum = summary[summary["zone"] == "Mid"].iloc[0]
    assert int(mid_sum["total_visits"]) == 2
    assert int(mid_sum["complete_visits"]) == 1
    assert float(mid_sum["censored_pct"]) == pytest.approx(50.0)


def test_synthetic_plaza_identifies_central_bottleneck_and_exports(tmp_path: Path):
    tracks, occupancy, meta = generate_synthetic_plaza_scenario()
    zones, lines = default_plaza_zones(meta["width_px"], meta["height_px"])
    cal = HomographyCalibrator.from_point_pairs(
        image_points_px=[(0, 0), (1280, 0), (1280, 720), (0, 720)],
        world_points_m=[(0.0, 0.0), (32.0, 0.0), (32.0, 18.0), (0.0, 18.0)],
    )
    enriched = enrich_tracks_with_kinematics(tracks, occupancy, zones=zones, calibrator=cal)
    zone_ts, zone_summary = compute_zone_timeseries(enriched, occupancy, zones=zones, calibrator=cal)
    crossing_events, crossing_summary = count_boundary_crossings(enriched, occupancy, lines=lines)
    dwell_visits, dwell_summary = compute_zone_dwell_times(enriched, occupancy, zones=zones)
    bottlenecks = score_candidate_bottlenecks(zone_summary, dwell_summary, enriched, calibrator=cal)

    top_zone = bottlenecks.iloc[0]
    assert top_zone["zone"] == "Central Concourse"
    assert top_zone["candidate_status"] == "Candidate bottleneck"

    bypass = bottlenecks[bottlenecks["zone"] == "South Bypass"].iloc[0]
    assert float(top_zone["congestion_index"]) > float(bypass["congestion_index"]) + 20.0
    assert float(top_zone["median_speed_m_s"]) < float(bypass["median_speed_m_s"])

    archive = export_phase2_bundle(
        output_dir=tmp_path / "p2",
        zone_summary=zone_summary,
        zone_ts=zone_ts,
        crossing_events=crossing_events,
        crossing_summary=crossing_summary,
        dwell_visits=dwell_visits,
        dwell_summary=dwell_summary,
        bottlenecks=bottlenecks,
        metadata={"is_calibrated": True},
    )
    assert archive.is_file()
    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
    assert {
        "phase2_zone_summary.csv",
        "phase2_zone_timeseries.csv",
        "phase2_crossing_summary.csv",
        "phase2_dwell_visits.csv",
        "phase2_candidate_bottlenecks.csv",
    }.issubset(names)


def test_santa_monica_pier_calibrator_and_fruin_los():
    from wayfinder.spatial import fruin_level_of_service, santa_monica_pier_calibrator, santa_monica_pier_zones

    cal = santa_monica_pier_calibrator(3840, 2160)
    assert cal.is_calibrated
    assert cal.reprojection_rmse_m == pytest.approx(0.0, abs=1e-4)

    zones, lines = santa_monica_pier_zones(3840, 2160)
    assert len(zones) == 5
    assert len(lines) == 3
    crosswalk = next(z for z in zones if z.name == "Scramble Crosswalk")
    assert 400.0 < cal.polygon_area_m2(crosswalk) < 700.0

    assert fruin_level_of_service(None) == "Uncalibrated"
    assert fruin_level_of_service(0.15).startswith("LOS A")
    assert fruin_level_of_service(0.38).startswith("LOS B")
    assert fruin_level_of_service(0.55).startswith("LOS C")
    assert fruin_level_of_service(0.90).startswith("LOS D")
    assert fruin_level_of_service(1.50).startswith("LOS E")
    assert fruin_level_of_service(2.50).startswith("LOS F")
