"""Global pedestrian tracking with ByteTrack, annotated video rendering, and diagnostics."""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import cv2
import numpy as np
import pandas as pd

from wayfinder.detection import DetectorConfig, detect_frame

TRACK_COLUMNS = ["frame", "time_s", "track_id", "x_px", "y_px", "box_w_px", "box_h_px", "confidence"]
FRAME_COLUMNS = ["frame", "time_s", "detected_count", "tracked_count", "sample_seconds"]


@dataclass(frozen=True)
class VideoInfo:
    """Basic metadata extracted from an OpenCV-readable video file."""

    path: Path
    width: int
    height: int
    fps: float
    total_frames: int
    duration_s: float | None


@dataclass(frozen=True)
class TrackingConfig:
    """Configuration for single-tracker global ByteTrack inference."""

    max_seconds: float = 5.0
    frame_stride: int = 3
    track_activation_threshold: float = 0.15
    # Supervision scales lost_track_buffer by (frame_rate / 30.0), so
    # lost_track_buffer = round(lost_track_seconds * 30) keeps memory constant in seconds.
    lost_track_seconds: float = 1.0
    minimum_matching_threshold: float = 0.80
    minimum_consecutive_frames: int = 1
    anchor: str = "center"  # "center" for overhead; "bottom_center" for oblique
    trail_length: int = 25
    annotated_max_width: int = 1280


@dataclass
class TrackingResult:
    """Structured output returned by track_video."""

    tracks: pd.DataFrame
    occupancy: pd.DataFrame
    track_diagnostics: pd.DataFrame
    diagnostics_summary: dict[str, Any]
    video_info: VideoInfo
    wall_seconds: float
    annotated_video_path: Path | None = None


def probe_video(video_path: str | Path) -> VideoInfo:
    """Read video dimensions, frame rate, and approximate duration."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"OpenCV cannot open video: {path}. Try an H.264 MP4.")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, first_frame = cap.read()
        if not ok or not np.isfinite(fps) or fps <= 0:
            raise ValueError("Missing first frame or invalid frame rate.")
        height, width = first_frame.shape[:2]
    finally:
        cap.release()
    duration_s = round(total_frames / fps, 2) if total_frames > 0 else None
    return VideoInfo(
        path=path,
        width=width,
        height=height,
        fps=fps,
        total_frames=total_frames,
        duration_s=duration_s,
    )


def read_frame_at(video_path: str | Path, seconds: float, fps: float | None = None) -> np.ndarray:
    """Read a single BGR frame at the requested timestamp in seconds."""
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")
    try:
        video_fps = fps if fps is not None else float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(video_fps) or video_fps <= 0:
            raise ValueError("Video has an invalid frame rate.")
        frame_idx = max(0, round(seconds * video_fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, img = cap.read()
        if not ok:
            raise ValueError(f"Could not read frame at {seconds}s (frame {frame_idx}).")
        return img
    finally:
        cap.release()


def _track_color(track_id: int) -> tuple[int, int, int]:
    """Deterministic vibrant BGR color per temporary track ID."""
    hue = (int(track_id) * 47) % 180
    hsv = np.uint8([[[hue, 220, 240]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _render_annotated_frame(
    frame: np.ndarray,
    tracked_boxes: np.ndarray,
    tracked_ids: np.ndarray,
    tracked_confs: np.ndarray,
    trails: dict[int, deque[tuple[float, float]]],
    time_s: float,
    detected_count: int,
    experiment_name: str,
    max_width: int = 1280,
) -> np.ndarray:
    """Render boxes, track IDs, motion trails, and a HUD onto a scaled copy of the frame."""
    h, w = frame.shape[:2]
    scale = min(1.0, max_width / float(w)) if max_width > 0 else 1.0
    if scale < 1.0:
        out_w = max(2, int(round(w * scale)) // 2 * 2)
        out_h = max(2, int(round(h * scale)) // 2 * 2)
        canvas = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
    else:
        canvas = frame.copy()

    for box, track_id, conf in zip(tracked_boxes, tracked_ids, tracked_confs):
        tid = int(track_id)
        if tid < 0:
            continue
        color = _track_color(tid)
        x1, y1, x2, y2 = (box * scale).astype(int)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        pts = trails.get(tid)
        if pts and len(pts) >= 2:
            scaled_pts = np.array([[int(px * scale), int(py * scale)] for px, py in pts], dtype=np.int32)
            cv2.polylines(canvas, [scaled_pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)

        label = f"#{tid} {conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ly = max(th + 4, y1 - 3)
        cv2.rectangle(canvas, (x1, ly - th - 4), (x1 + tw + 6, ly + baseline), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 3, ly - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (15, 15, 15),
            1,
            cv2.LINE_AA,
        )

    hud = (
        f"WAYFINDER | {experiment_name} | t={time_s:5.2f}s | "
        f"Det: {detected_count} | Tracked: {len(tracked_ids)}"
    )
    cv2.rectangle(canvas, (10, 10), (min(canvas.shape[1] - 10, 680), 42), (18, 22, 28), -1)
    cv2.putText(
        canvas,
        hud,
        (20, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (235, 242, 248),
        1,
        cv2.LINE_AA,
    )
    return canvas


def compute_track_diagnostics(
    tracks: pd.DataFrame,
    occupancy: pd.DataFrame,
    short_track_threshold_s: float = 0.5,
    jump_px_per_s: float = 450.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute per-track continuity, fragmentation, and candidate ID-swap jump diagnostics."""
    diag_cols = [
        "track_id",
        "observations",
        "start_s",
        "end_s",
        "duration_s",
        "gap_count",
        "path_length_px",
        "max_speed_px_s",
        "jump_flags",
        "mean_conf",
    ]
    if tracks.empty:
        empty_df = pd.DataFrame(columns=diag_cols)
        return empty_df, {
            "total_track_ids": 0,
            "median_duration_s": 0.0,
            "p90_duration_s": 0.0,
            "short_fragment_pct": 0.0,
            "tracks_with_gaps": 0,
            "candidate_jump_events": 0,
            "detection_to_track_ratio": 0.0,
        }

    sample_interval = float(occupancy["sample_seconds"].median()) if not occupancy.empty else 0.1
    gap_threshold = max(0.5, 2.5 * sample_interval)

    rows = []
    for tid, grp in tracks.groupby("track_id"):
        g = grp.sort_values("frame")
        dt = g["time_s"].diff().dropna()
        dx = g["x_px"].diff().dropna()
        dy = g["y_px"].diff().dropna()
        step_dist = np.hypot(dx.to_numpy(dtype=float), dy.to_numpy(dtype=float))
        dt_arr = dt.to_numpy(dtype=float)
        speeds = np.divide(step_dist, dt_arr, out=np.zeros_like(step_dist), where=dt_arr > 0)

        gap_count = int((dt_arr > gap_threshold).sum()) if len(dt_arr) else 0
        jump_flags = int((speeds > jump_px_per_s).sum()) if len(speeds) else 0
        start_s = float(g["time_s"].iloc[0])
        end_s = float(g["time_s"].iloc[-1])

        rows.append(
            {
                "track_id": int(tid),
                "observations": int(len(g)),
                "start_s": round(start_s, 3),
                "end_s": round(end_s, 3),
                "duration_s": round(end_s - start_s, 3),
                "gap_count": gap_count,
                "path_length_px": round(float(step_dist.sum()), 1) if len(step_dist) else 0.0,
                "max_speed_px_s": round(float(speeds.max()), 1) if len(speeds) else 0.0,
                "jump_flags": jump_flags,
                "mean_conf": round(float(g["confidence"].mean()), 3),
            }
        )

    diag_df = pd.DataFrame(rows, columns=diag_cols).sort_values("duration_s", ascending=False).reset_index(drop=True)
    total_det = float(occupancy["detected_count"].sum()) if not occupancy.empty else 0.0
    total_trk = float(occupancy["tracked_count"].sum()) if not occupancy.empty else 0.0

    summary = {
        "total_track_ids": int(len(diag_df)),
        "median_duration_s": round(float(diag_df["duration_s"].median()), 3),
        "p90_duration_s": round(float(diag_df["duration_s"].quantile(0.90)), 3),
        "short_fragment_pct": round(float((diag_df["duration_s"] < short_track_threshold_s).mean() * 100.0), 1),
        "tracks_with_gaps": int((diag_df["gap_count"] > 0).sum()),
        "candidate_jump_events": int(diag_df["jump_flags"].sum()),
        "detection_to_track_ratio": round(total_trk / total_det, 3) if total_det > 0 else 0.0,
    }
    return diag_df, summary


def track_video(
    video_path: str | Path,
    detector_cfg: DetectorConfig | Mapping[str, Any],
    tracking_cfg: TrackingConfig | None = None,
    device: int | str = "cpu",
    model_cache: dict[str, Any] | None = None,
    experiment_name: str = "custom",
    annotated_video_path: str | Path | None = None,
    progress_callback: Callable[[float, float, int], None] | None = None,
) -> TrackingResult:
    """Run global ByteTrack over sampled frames and optionally export an annotated MP4."""
    import supervision as sv

    t_cfg = tracking_cfg or TrackingConfig()
    if t_cfg.max_seconds <= 0 or t_cfg.frame_stride < 1:
        raise ValueError("max_seconds must be > 0 and frame_stride must be >= 1.")
    if t_cfg.anchor not in {"center", "bottom_center"}:
        raise ValueError("anchor must be 'center' or 'bottom_center'.")

    info = probe_video(video_path)
    sample_fps = max(1, round(info.fps / t_cfg.frame_stride))
    lost_buffer = max(1, int(round(t_cfg.lost_track_seconds * 30.0)))

    tracker = sv.ByteTrack(
        track_activation_threshold=t_cfg.track_activation_threshold,
        lost_track_buffer=lost_buffer,
        minimum_matching_threshold=t_cfg.minimum_matching_threshold,
        frame_rate=sample_fps,
        minimum_consecutive_frames=t_cfg.minimum_consecutive_frames,
    )

    cap = cv2.VideoCapture(str(info.path))
    if not cap.isOpened():
        raise ValueError(f"Could not reopen video: {info.path}")

    writer: cv2.VideoWriter | None = None
    out_video_path: Path | None = Path(annotated_video_path) if annotated_video_path else None
    if out_video_path is not None:
        out_video_path.parent.mkdir(parents=True, exist_ok=True)
        scale = min(1.0, t_cfg.annotated_max_width / float(info.width)) if t_cfg.annotated_max_width > 0 else 1.0
        out_w = max(2, int(round(info.width * scale)) // 2 * 2)
        out_h = max(2, int(round(info.height * scale)) // 2 * 2)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_video_path), fourcc, float(info.fps / t_cfg.frame_stride), (out_w, out_h))

    records: list[list[Any]] = []
    frame_rows: list[list[Any]] = []
    trails: dict[int, deque[tuple[float, float]]] = defaultdict(lambda: deque(maxlen=t_cfg.trail_length))

    source_index = 0
    end_limit = max(1, int(t_cfg.max_seconds * info.fps))
    started = time.perf_counter()

    try:
        while source_index < end_limit:
            ok, frame = cap.read()
            if not ok:
                break
            idx = source_index
            source_index += 1
            if idx % t_cfg.frame_stride != 0:
                continue

            boxes, scores = detect_frame(frame, detector_cfg, device=device, model_cache=model_cache)
            detections = sv.Detections(
                xyxy=boxes,
                confidence=scores,
                class_id=np.zeros(len(boxes), dtype=int),
            )
            tracked = tracker.update_with_detections(detections)

            t_boxes_list: list[np.ndarray] = []
            t_ids_list: list[int] = []
            t_confs_list: list[float] = []
            tracked_count = 0

            if tracked.tracker_id is not None and len(tracked.tracker_id) > 0:
                confs = (
                    tracked.confidence
                    if tracked.confidence is not None
                    else np.ones(len(tracked.tracker_id), dtype=np.float32)
                )
                for box, conf, track_id in zip(tracked.xyxy, confs, tracked.tracker_id):
                    if track_id is None or int(track_id) < 0:
                        continue
                    tid = int(track_id)
                    x1, y1, x2, y2 = [float(v) for v in box]
                    x = float(np.clip((x1 + x2) / 2.0, 0.0, info.width - 1))
                    y = float(np.clip((y1 + y2) / 2.0 if t_cfg.anchor == "center" else y2, 0.0, info.height - 1))
                    records.append([idx, idx / info.fps, tid, x, y, x2 - x1, y2 - y1, float(conf)])
                    trails[tid].append((x, y))
                    t_boxes_list.append(box)
                    t_ids_list.append(tid)
                    t_confs_list.append(float(conf))
                    tracked_count += 1

            frame_rows.append([idx, idx / info.fps, len(boxes), tracked_count])

            if writer is not None:
                annotated = _render_annotated_frame(
                    frame=frame,
                    tracked_boxes=np.asarray(t_boxes_list, dtype=np.float32)
                    if t_boxes_list
                    else np.empty((0, 4), dtype=np.float32),
                    tracked_ids=np.asarray(t_ids_list, dtype=int),
                    tracked_confs=np.asarray(t_confs_list, dtype=np.float32),
                    trails=trails,
                    time_s=idx / info.fps,
                    detected_count=len(boxes),
                    experiment_name=experiment_name,
                    max_width=t_cfg.annotated_max_width,
                )
                writer.write(annotated)

            if progress_callback and len(frame_rows) % 10 == 0:
                progress_callback(idx / info.fps, time.perf_counter() - started, len(frame_rows))
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    tracks = pd.DataFrame(records, columns=TRACK_COLUMNS)
    occupancy = pd.DataFrame(frame_rows, columns=FRAME_COLUMNS[:-1])
    if occupancy.empty:
        raise ValueError("No frames were processed from video.")
    next_frames = np.r_[occupancy["frame"].to_numpy()[1:], source_index]
    occupancy["sample_seconds"] = (next_frames - occupancy["frame"].to_numpy()) / info.fps

    diag_df, diag_summary = compute_track_diagnostics(tracks, occupancy)
    wall_seconds = time.perf_counter() - started

    return TrackingResult(
        tracks=tracks,
        occupancy=occupancy,
        track_diagnostics=diag_df,
        diagnostics_summary=diag_summary,
        video_info=info,
        wall_seconds=wall_seconds,
        annotated_video_path=out_video_path,
    )


def generate_synthetic_tracks(
    n_people: int = 25,
    n_frames: int = 200,
    fps: float = 10.0,
    width: int = 1280,
    height: int = 720,
    seed: int = 21,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Generate deterministic synthetic trajectories matching Phase 1 output schemas."""
    rng = np.random.default_rng(seed)
    rows = []
    for person in range(n_people):
        start = int(rng.integers(0, max(1, n_frames - 60)))
        span = int(rng.integers(35, min(100, n_frames - start + 1)))
        lane = float(rng.uniform(0.12 * height, 0.88 * height))
        for f in range(start, min(start + span, n_frames)):
            progress = (f - start) / max(1, span)
            y = lane * (1.0 - min(1.0, 2.0 * progress)) + (height / 2.0) * min(1.0, 2.0 * progress)
            x = 0.06 * width + 0.86 * width * progress
            rows.append([f, f / fps, person + 1, x, y, 28.0, 32.0, 0.95])

    tracks = pd.DataFrame(rows, columns=TRACK_COLUMNS)
    occupancy = pd.DataFrame({"frame": np.arange(n_frames)})
    occupancy["time_s"] = occupancy["frame"] / fps
    occupancy["tracked_count"] = (
        occupancy["frame"].map(tracks.groupby("frame")["track_id"].nunique()).fillna(0).astype(int)
    )
    occupancy["detected_count"] = occupancy["tracked_count"]
    occupancy["sample_seconds"] = 1.0 / fps
    meta = {"fps": fps, "width": width, "height": height, "n_frames": n_frames}
    return tracks, occupancy, meta
