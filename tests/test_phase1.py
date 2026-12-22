"""Unit and integration tests for WAYFINDER Phase 1 detection, tracking, and analytics."""

from __future__ import annotations

import zipfile
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import pytest

from wayfinder.analytics import compute_activity_grid, export_phase1_bundle, summarize_phase1
from wayfinder.detection import (
    DEFAULT_EXPERIMENTS,
    DetectorConfig,
    axis_starts,
    compute_detection_metrics,
    filter_boxes,
    nms_xyxy,
    tile_bounds,
)
from wayfinder.tracking import (
    TRACK_COLUMNS,
    TrackingConfig,
    compute_track_diagnostics,
    generate_synthetic_tracks,
    track_video,
)


def test_tile_bounds_covers_4k_boundaries():
    bounds = tile_bounds(3840, 2160, tile=960, overlap=0.20)
    assert len(bounds) > 0
    assert min(b[0] for b in bounds) == 0
    assert min(b[1] for b in bounds) == 0
    assert max(b[2] for b in bounds) == 3840
    assert max(b[3] for b in bounds) == 2160
    for x1, y1, x2, y2 in bounds:
        assert x2 - x1 <= 960
        assert y2 - y1 <= 960


def test_axis_starts_invalid_args():
    with pytest.raises(ValueError):
        axis_starts(1000, tile=0, overlap=0.2)
    with pytest.raises(ValueError):
        axis_starts(1000, tile=500, overlap=1.0)


def test_nms_xyxy_suppresses_iou_and_edge_clipped_ios():
    # Box 0: full pedestrian box (high confidence)
    # Box 1: partial tile-edge clipped box sitting inside Box 0 (IoU=0.35 < 0.40, but IoS=1.0 > 0.65)
    # Box 2: separate adjacent pedestrian
    boxes = np.array(
        [
            [100.0, 100.0, 140.0, 160.0],
            [100.0, 100.0, 114.0, 160.0],
            [155.0, 100.0, 195.0, 160.0],
        ],
        dtype=np.float32,
    )
    scores = np.array([0.85, 0.55, 0.70], dtype=np.float32)

    keep_iou_only = nms_xyxy(boxes, scores, iou_threshold=0.40, ios_threshold=None)
    assert set(keep_iou_only.tolist()) == {0, 1, 2}

    keep_with_ios = nms_xyxy(boxes, scores, iou_threshold=0.40, ios_threshold=0.65)
    assert set(keep_with_ios.tolist()) == {0, 2}


def test_filter_boxes_removes_tiny_and_oversized():
    boxes = np.array(
        [
            [10, 10, 40, 50],       # valid
            [10, 10, 12, 12],       # too small (< 4px)
            [0, 0, 900, 600],       # oversized (> 25% of 1000x1000)
        ],
        dtype=np.float32,
    )
    scores = np.array([0.8, 0.9, 0.7], dtype=np.float32)
    kept_b, kept_s = filter_boxes(boxes, scores, width=1000, height=1000, min_box_px=4.0, max_box_area_frac=0.25)
    assert len(kept_b) == 1
    assert float(kept_s[0]) == pytest.approx(0.8)


def test_compute_detection_metrics():
    gt = [[10, 10, 50, 50], [100, 100, 140, 140]]
    pred = [[12, 12, 50, 50], [200, 200, 240, 240]]
    scores = [0.9, 0.7]
    metrics = compute_detection_metrics(pred, scores, gt, iou_threshold=0.50)
    assert metrics["tp"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)


def test_track_diagnostics_detects_gap_and_jump():
    tracks = pd.DataFrame(
        [
            [0, 0.0, 1, 100.0, 100.0, 30.0, 30.0, 0.9],
            [3, 0.1, 1, 110.0, 100.0, 30.0, 30.0, 0.9],
            [6, 0.2, 1, 250.0, 100.0, 30.0, 30.0, 0.9],   # 1400 px/s jump
            [36, 1.2, 1, 260.0, 100.0, 30.0, 30.0, 0.9],  # 1.0s occlusion gap
        ],
        columns=TRACK_COLUMNS,
    )
    occupancy = pd.DataFrame(
        {
            "frame": [0, 3, 6, 36],
            "time_s": [0.0, 0.1, 0.2, 1.2],
            "detected_count": [1, 1, 1, 1],
            "tracked_count": [1, 1, 1, 1],
            "sample_seconds": [0.1, 0.1, 0.1, 0.1],
        }
    )
    diag_df, summary = compute_track_diagnostics(tracks, occupancy, jump_px_per_s=450.0)
    assert len(diag_df) == 1
    assert int(diag_df.loc[0, "gap_count"]) == 1
    assert int(diag_df.loc[0, "jump_flags"]) == 1
    assert summary["candidate_jump_events"] == 1


def test_synthetic_analytics_and_bundle_export(tmp_path: Path):
    tracks, occupancy, meta = generate_synthetic_tracks(n_people=10, n_frames=60)
    summary = summarize_phase1(tracks, occupancy, meta["width"], meta["height"], label="Synthetic")
    assert summary["Duplicate frame/ID pairs"] == 0
    assert summary["Out-of-bounds points"] == 0

    heat, _, _ = compute_activity_grid(tracks, occupancy, meta["width"], meta["height"])
    assert heat.sum() == pytest.approx(float(tracks["frame"].map(occupancy.set_index("frame")["sample_seconds"]).sum()))

    archive = export_phase1_bundle(
        output_dir=tmp_path / "bundle",
        tracks=tracks,
        occupancy=occupancy,
        heat=heat,
        metadata={"source": "Synthetic", "fps": meta["fps"]},
        create_zip=True,
    )
    assert archive.is_file()
    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
    assert {"track_observations.csv", "frame_occupancy.csv", "activity_grid.csv", "metadata.csv"}.issubset(names)


def test_track_video_and_annotated_mp4_rendering(tmp_path: Path):
    # Create a tiny synthetic 1-second video (30 frames at 30 FPS)
    video_path = tmp_path / "mini.mp4"
    w, h, fps = 320, 240, 30.0
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(30):
        frame = np.full((h, w, 3), 40, dtype=np.uint8)
        cx = 40 + i * 6
        cv2.circle(frame, (cx, 120), 12, (220, 220, 220), -1)
        writer.write(frame)
    writer.release()

    call_idx = {"n": 0}

    def fake_detect(frame, cfg, device="cpu", model_cache=None):
        i = call_idx["n"] * 3
        call_idx["n"] += 1
        cx = 40 + i * 6
        box = np.array([[cx - 12, 108, cx + 12, 132]], dtype=np.float32)
        score = np.array([0.88], dtype=np.float32)
        return box, score

    annotated_out = tmp_path / "annotated.mp4"
    with patch("wayfinder.tracking.detect_frame", side_effect=fake_detect):
        result = track_video(
            video_path=video_path,
            detector_cfg=DEFAULT_EXPERIMENTS["tiled_960_n"],
            tracking_cfg=TrackingConfig(max_seconds=1.0, frame_stride=3, annotated_max_width=320),
            experiment_name="tiled_960_n",
            annotated_video_path=annotated_out,
        )

    assert len(result.occupancy) == 10
    assert not result.tracks.empty
    assert result.tracks["track_id"].nunique() >= 1
    assert annotated_out.is_file()
    assert annotated_out.stat().st_size > 0
