"""Phase 2 spatial analytics: homography calibration, zones, boundary crossings, censored dwell, and bottlenecks."""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath


@dataclass(frozen=True)
class ZonePolygon:
    """Named polygonal region in image pixel coordinates."""

    name: str
    vertices_px: tuple[tuple[float, float], ...]
    role: str = "walkway"  # walkway, queue, intersection, plaza, entry, exit

    def as_array(self) -> np.ndarray:
        arr = np.asarray(self.vertices_px, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 3:
            raise ValueError(f"Zone {self.name!r} requires at least 3 (x, y) vertices.")
        return arr

    def area_px2(self) -> float:
        pts = self.as_array()
        x, y = pts[:, 0], pts[:, 1]
        return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


@dataclass(frozen=True)
class BoundaryLine:
    """Directed screenline segment (p1 -> p2) for counting directional pedestrian crossings.

    A movement vector crossing from the left side of (p1 -> p2) to the right side in image
    coordinates (y-down) counts as +1 ('forward'); the opposite direction counts as -1 ('reverse').
    """

    name: str
    p1_px: tuple[float, float]
    p2_px: tuple[float, float]
    forward_label: str = "in"
    reverse_label: str = "out"


@dataclass(frozen=True)
class HomographyCalibrator:
    """Planar image-to-floor-plane calibrator transforming pixel coordinates to meters."""

    matrix: np.ndarray | None = None
    reprojection_rmse_m: float | None = None
    control_points_px: tuple[tuple[float, float], ...] = ()
    control_points_m: tuple[tuple[float, float], ...] = ()

    @property
    def is_calibrated(self) -> bool:
        return self.matrix is not None

    @classmethod
    def uncalibrated(cls) -> "HomographyCalibrator":
        return cls(matrix=None, reprojection_rmse_m=None)

    @classmethod
    def from_point_pairs(
        cls,
        image_points_px: Sequence[tuple[float, float]],
        world_points_m: Sequence[tuple[float, float]],
    ) -> "HomographyCalibrator":
        src = np.asarray(image_points_px, dtype=np.float64)
        dst = np.asarray(world_points_m, dtype=np.float64)
        if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or len(src) < 4:
            raise ValueError("Calibration requires at least 4 matching (x, y) image and world points.")
        H, _ = cv2.findHomography(src, dst, method=0)
        if H is None:
            raise ValueError("Could not solve planar homography from the provided control points.")
        projected = _apply_homography(src, H)
        rmse = float(np.sqrt(np.mean(np.sum((projected - dst) ** 2, axis=1))))
        return cls(
            matrix=H,
            reprojection_rmse_m=round(rmse, 4),
            control_points_px=tuple((float(x), float(y)) for x, y in src),
            control_points_m=tuple((float(x), float(y)) for x, y in dst),
        )

    def transform_points(self, points_px: np.ndarray) -> np.ndarray:
        if self.matrix is None:
            raise RuntimeError("Calibrator is uncalibrated; cannot transform to metric coordinates.")
        return _apply_homography(points_px, self.matrix)

    def polygon_area_m2(self, zone: ZonePolygon) -> float | None:
        if self.matrix is None:
            return None
        pts_m = self.transform_points(zone.as_array())
        x, y = pts_m[:, 0], pts_m[:, 1]
        return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _apply_homography(points: np.ndarray, H: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return np.empty((0, 2), dtype=np.float64)
    hom = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float64)])
    proj = hom @ H.T
    w = proj[:, 2:3]
    if np.any(np.abs(w) < 1e-9):
        raise ValueError("Homography projection encountered near-zero homogeneous divisor.")
    return proj[:, :2] / w


def load_phase1_outputs(source: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load Phase 1 track_observations, frame_occupancy, and metadata from a folder or ZIP archive."""
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Phase 1 output path not found: {path}")

    if path.is_file() and path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            names = {Path(n).name: n for n in zf.namelist()}
            if "track_observations.csv" not in names or "frame_occupancy.csv" not in names:
                raise ValueError("ZIP archive must contain track_observations.csv and frame_occupancy.csv.")
            with zf.open(names["track_observations.csv"]) as f:
                tracks = pd.read_csv(f)
            with zf.open(names["frame_occupancy.csv"]) as f:
                occupancy = pd.read_csv(f)
            if "metadata.csv" in names:
                with zf.open(names["metadata.csv"]) as f:
                    meta_df = pd.read_csv(f)
                metadata = meta_df.iloc[0].to_dict() if not meta_df.empty else {}
            else:
                metadata = {}
    else:
        tracks = pd.read_csv(path / "track_observations.csv")
        occupancy = pd.read_csv(path / "frame_occupancy.csv")
        meta_path = path / "metadata.csv"
        if meta_path.is_file():
            meta_df = pd.read_csv(meta_path)
            metadata = meta_df.iloc[0].to_dict() if not meta_df.empty else {}
        else:
            metadata = {}

    required_track_cols = {"frame", "time_s", "track_id", "x_px", "y_px"}
    missing_t = required_track_cols - set(tracks.columns)
    if missing_t:
        raise ValueError(f"track_observations.csv missing required columns: {sorted(missing_t)}")

    required_occ_cols = {"frame", "time_s", "sample_seconds"}
    missing_o = required_occ_cols - set(occupancy.columns)
    if missing_o:
        raise ValueError(f"frame_occupancy.csv missing required columns: {sorted(missing_o)}")

    return tracks, occupancy, metadata


def default_plaza_zones(width: int, height: int) -> tuple[list[ZonePolygon], list[BoundaryLine]]:
    """Create a 5-zone attraction concourse template and 3 directed screenlines scaled to image dimensions."""
    w, h = float(width), float(height)
    zones = [
        ZonePolygon(
            name="West Entry",
            vertices_px=((0.02 * w, 0.15 * h), (0.28 * w, 0.15 * h), (0.28 * w, 0.85 * h), (0.02 * w, 0.85 * h)),
            role="entry",
        ),
        ZonePolygon(
            name="Central Concourse",
            vertices_px=((0.28 * w, 0.22 * h), (0.62 * w, 0.22 * h), (0.62 * w, 0.78 * h), (0.28 * w, 0.78 * h)),
            role="plaza",
        ),
        ZonePolygon(
            name="North Queue Pocket",
            vertices_px=((0.28 * w, 0.03 * h), (0.62 * w, 0.03 * h), (0.62 * w, 0.22 * h), (0.28 * w, 0.22 * h)),
            role="queue",
        ),
        ZonePolygon(
            name="South Bypass",
            vertices_px=((0.28 * w, 0.78 * h), (0.62 * w, 0.78 * h), (0.62 * w, 0.97 * h), (0.28 * w, 0.97 * h)),
            role="walkway",
        ),
        ZonePolygon(
            name="East Exit",
            vertices_px=((0.62 * w, 0.15 * h), (0.98 * w, 0.15 * h), (0.98 * w, 0.85 * h), (0.62 * w, 0.85 * h)),
            role="exit",
        ),
    ]
    lines = [
        BoundaryLine(
            name="West Gate",
            p1_px=(0.28 * w, 0.15 * h),
            p2_px=(0.28 * w, 0.85 * h),
            forward_label="eastbound",
            reverse_label="westbound",
        ),
        BoundaryLine(
            name="Mid Plaza Screenline",
            p1_px=(0.45 * w, 0.05 * h),
            p2_px=(0.45 * w, 0.95 * h),
            forward_label="eastbound",
            reverse_label="westbound",
        ),
        BoundaryLine(
            name="East Gate",
            p1_px=(0.62 * w, 0.15 * h),
            p2_px=(0.62 * w, 0.85 * h),
            forward_label="eastbound",
            reverse_label="westbound",
        ),
    ]
    return zones, lines


def santa_monica_pier_zones(width: int, height: int) -> tuple[list[ZonePolygon], list[BoundaryLine]]:
    """5-zone and 3-screenline layout calibrated to the overhead Santa Monica Pier scramble crosswalk."""
    sx, sy = float(width) / 3840.0, float(height) / 2160.0

    def pt(x: float, y: float) -> tuple[float, float]:
        return (x * sx, y * sy)

    zones = [
        ZonePolygon(
            name="NW Pier Waiting Corner",
            vertices_px=(pt(420, 0), pt(1660, 0), pt(1660, 780), pt(420, 780)),
            role="queue",
        ),
        ZonePolygon(
            name="Pier Entrance Archway",
            vertices_px=(pt(200, 780), pt(1450, 780), pt(1450, 1650), pt(200, 1650)),
            role="entry",
        ),
        ZonePolygon(
            name="Scramble Crosswalk",
            vertices_px=(pt(1450, 0), pt(3220, 0), pt(3220, 2160), pt(1450, 2160)),
            role="intersection",
        ),
        ZonePolygon(
            name="NE Curb Approach",
            vertices_px=(pt(3220, 0), pt(3840, 0), pt(3840, 820), pt(3220, 820)),
            role="walkway",
        ),
        ZonePolygon(
            name="SE Waiting Corner",
            vertices_px=(pt(3220, 1280), pt(3840, 1280), pt(3840, 2160), pt(3220, 2160)),
            role="queue",
        ),
    ]
    lines = [
        BoundaryLine(
            name="Pier Arch Threshold",
            p1_px=pt(1380, 780),
            p2_px=pt(1380, 1650),
            forward_label="exiting_pier",
            reverse_label="entering_pier",
        ),
        BoundaryLine(
            name="West Crosswalk Curb",
            p1_px=pt(1660, 20),
            p2_px=pt(1660, 2140),
            forward_label="eastbound_crosswalk",
            reverse_label="westbound_pier",
        ),
        BoundaryLine(
            name="East Crosswalk Curb",
            p1_px=pt(3220, 20),
            p2_px=pt(3220, 2140),
            forward_label="eastbound_city",
            reverse_label="westbound_crosswalk",
        ),
    ]
    return zones, lines


def santa_monica_pier_calibrator(width: int = 3840, height: int = 2160) -> HomographyCalibrator:
    """Approximate 4-point planar homography anchored on Ocean Ave / Colorado Ave crosswalk geometry.

    Assumes ~19.5m curb-to-curb width across the scramble crosswalk (~80 px/m at 4K),
    cross-checked against CA MUTCD crosswalk stripe pitch, adjacent vehicle width, and
    ~1.3 m/s free-flow pedestrian speed (+/-10-15% uncertainty without ground survey control).
    """
    sx, sy = float(width) / 3840.0, float(height) / 2160.0
    image_pts = [
        (1660.0 * sx, 200.0 * sy),
        (3220.0 * sx, 200.0 * sy),
        (3220.0 * sx, 1900.0 * sy),
        (1660.0 * sx, 1900.0 * sy),
    ]
    world_pts_m = [
        (0.0, 0.0),
        (19.5, 0.0),
        (19.5, 21.25),
        (0.0, 21.25),
    ]
    return HomographyCalibrator.from_point_pairs(image_pts, world_pts_m)


def fruin_level_of_service(density_p_m2: float | None) -> str:
    """Classify calibrated pedestrian density (people/m^2) into Fruin / HCM Level-of-Service (A-F)."""
    if density_p_m2 is None or not np.isfinite(density_p_m2):
        return "Uncalibrated"
    d = float(density_p_m2)
    if d < 0.31:
        return "LOS A (Free flow)"
    if d < 0.43:
        return "LOS B (Minor conflict)"
    if d < 0.72:
        return "LOS C (Restricted)"
    if d < 1.08:
        return "LOS D (Crowded)"
    if d < 2.17:
        return "LOS E (Severe)"
    return "LOS F (Breakdown)"


def enrich_tracks_with_kinematics(
    tracks: pd.DataFrame,
    occupancy: pd.DataFrame,
    zones: Sequence[ZonePolygon],
    calibrator: HomographyCalibrator | None = None,
    max_speed_px_s: float = 450.0,
) -> pd.DataFrame:
    """Assign zones, compute gap-aware speeds, and attach optional metric coordinates."""
    cal = calibrator or HomographyCalibrator.uncalibrated()
    if tracks.empty:
        out = tracks.copy()
        for col in ["sample_seconds", "zone", "dt_s", "is_gap", "speed_px_s", "x_m", "y_m", "speed_m_s"]:
            out[col] = pd.Series(dtype=float if col not in {"zone", "is_gap"} else object)
        return out

    df = tracks.sort_values(["track_id", "frame"]).reset_index(drop=True).copy()
    sample_map = occupancy.set_index("frame")["sample_seconds"]
    df["sample_seconds"] = df["frame"].map(sample_map).astype(float)
    if df["sample_seconds"].isna().any():
        raise ValueError("Some track frames do not exist in frame_occupancy.csv.")

    sample_interval = float(occupancy["sample_seconds"].median())
    gap_threshold = max(0.5, 2.5 * sample_interval)

    # Point-in-polygon assignment (first matching zone wins; deterministic order)
    pts_px = df[["x_px", "y_px"]].to_numpy(dtype=np.float64)
    zone_labels = np.full(len(df), "Outside", dtype=object)
    for zone in zones:
        poly_path = MplPath(zone.as_array())
        inside = poly_path.contains_points(pts_px)
        unassigned = zone_labels == "Outside"
        zone_labels[inside & unassigned] = zone.name
    df["zone"] = zone_labels

    if cal.is_calibrated:
        pts_m = cal.transform_points(pts_px)
        df["x_m"] = pts_m[:, 0]
        df["y_m"] = pts_m[:, 1]
    else:
        df["x_m"] = np.nan
        df["y_m"] = np.nan

    # Gap-aware per-track kinematics
    same_track = df["track_id"].eq(df["track_id"].shift(1))
    dt = df["time_s"].diff().where(same_track)
    is_gap = dt.gt(gap_threshold).fillna(False)

    dx_px = df["x_px"].diff().where(same_track & ~is_gap)
    dy_px = df["y_px"].diff().where(same_track & ~is_gap)
    step_px = np.hypot(dx_px, dy_px)
    speed_px = np.where(dt > 0, step_px / dt, np.nan)
    # Mask extreme jump spikes (candidate ID swaps) so they don't distort zone speed averages
    speed_px = np.where(speed_px <= max_speed_px_s, speed_px, np.nan)

    df["dt_s"] = dt
    df["is_gap"] = is_gap
    df["speed_px_s"] = speed_px

    if cal.is_calibrated:
        dx_m = df["x_m"].diff().where(same_track & ~is_gap)
        dy_m = df["y_m"].diff().where(same_track & ~is_gap)
        step_m = np.hypot(dx_m, dy_m)
        speed_m = np.where((dt > 0) & np.isfinite(speed_px), step_m / dt, np.nan)
        df["speed_m_s"] = speed_m
    else:
        df["speed_m_s"] = np.nan

    return df


def compute_zone_timeseries(
    enriched_tracks: pd.DataFrame,
    occupancy: pd.DataFrame,
    zones: Sequence[ZonePolygon],
    calibrator: HomographyCalibrator | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-frame zone occupancy time-series and per-zone aggregate summary."""
    cal = calibrator or HomographyCalibrator.uncalibrated()
    zone_names = [z.name for z in zones]
    zone_meta = {z.name: z for z in zones}

    base_frames = occupancy[["frame", "time_s", "sample_seconds"]].sort_values("frame").reset_index(drop=True)
    ts_rows = []
    if enriched_tracks.empty:
        counts_pivot = pd.DataFrame(0, index=base_frames["frame"], columns=zone_names)
    else:
        grouped = enriched_tracks.groupby(["frame", "zone"])["track_id"].nunique().unstack(fill_value=0)
        counts_pivot = grouped.reindex(index=base_frames["frame"], columns=zone_names, fill_value=0)

    for z_name in zone_names:
        area_m2 = cal.polygon_area_m2(zone_meta[z_name])
        occ_vals = counts_pivot[z_name].to_numpy(dtype=int)
        for frame_id, t_s, dt_s, count in zip(
            base_frames["frame"], base_frames["time_s"], base_frames["sample_seconds"], occ_vals
        ):
            ts_rows.append(
                {
                    "frame": int(frame_id),
                    "time_s": float(t_s),
                    "sample_seconds": float(dt_s),
                    "zone": z_name,
                    "occupancy": int(count),
                    "density_p_m2": round(count / area_m2, 4) if (area_m2 and area_m2 > 0) else np.nan,
                }
            )
    zone_ts = pd.DataFrame(ts_rows)

    summary_rows = []
    total_duration = float(base_frames["sample_seconds"].sum())
    for z in zones:
        z_ts = zone_ts[zone_ts["zone"] == z.name]
        z_tr = enriched_tracks[enriched_tracks["zone"] == z.name] if not enriched_tracks.empty else enriched_tracks
        weights = z_ts["sample_seconds"].to_numpy(dtype=float)
        occ = z_ts["occupancy"].to_numpy(dtype=float)
        person_seconds = float(np.sum(occ * weights))
        mean_occ = float(np.average(occ, weights=weights)) if weights.sum() > 0 else 0.0
        peak_occ = int(occ.max()) if len(occ) else 0
        area_m2 = cal.polygon_area_m2(z)

        med_spd_px = float(z_tr["speed_px_s"].dropna().median()) if (not z_tr.empty and z_tr["speed_px_s"].notna().any()) else np.nan
        med_spd_m = float(z_tr["speed_m_s"].dropna().median()) if (not z_tr.empty and z_tr["speed_m_s"].notna().any()) else np.nan

        mean_dens = (mean_occ / area_m2) if (area_m2 and area_m2 > 0) else np.nan
        peak_dens = (peak_occ / area_m2) if (area_m2 and area_m2 > 0) else np.nan
        summary_rows.append(
            {
                "zone": z.name,
                "role": z.role,
                "area_px2": round(z.area_px2(), 1),
                "area_m2": round(area_m2, 2) if area_m2 is not None else np.nan,
                "unique_track_ids": int(z_tr["track_id"].nunique()) if not z_tr.empty else 0,
                "person_seconds": round(person_seconds, 2),
                "mean_occupancy": round(mean_occ, 3),
                "peak_occupancy": peak_occ,
                "mean_density_p_m2": round(mean_dens, 4) if np.isfinite(mean_dens) else np.nan,
                "peak_density_p_m2": round(peak_dens, 4) if np.isfinite(peak_dens) else np.nan,
                "mean_fruin_los": fruin_level_of_service(mean_dens),
                "peak_fruin_los": fruin_level_of_service(peak_dens),
                "median_speed_px_s": round(med_spd_px, 2) if np.isfinite(med_spd_px) else np.nan,
                "median_speed_m_s": round(med_spd_m, 3) if np.isfinite(med_spd_m) else np.nan,
                "represented_seconds": round(total_duration, 2),
            }
        )
    zone_summary = pd.DataFrame(summary_rows)
    return zone_ts, zone_summary


def _cross2d(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _segment_crossing_direction(
    a1: np.ndarray,
    a2: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
) -> int:
    """Return +1 (forward), -1 (reverse), or 0 (no crossing) for movement a1->a2 across line b1->b2."""
    r = a2 - a1
    s = b2 - b1
    denom = _cross2d(r, s)
    if abs(denom) < 1e-9:
        return 0  # Parallel or collinear
    qp = b1 - a1
    t = _cross2d(qp, s) / denom
    u = _cross2d(qp, r) / denom
    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        # In image coords (x right, y down), cross(r, s) > 0 corresponds to crossing left->right
        # across a top-to-bottom segment b1->b2.
        return 1 if denom > 0 else -1
    return 0


def count_boundary_crossings(
    enriched_tracks: pd.DataFrame,
    occupancy: pd.DataFrame,
    lines: Sequence[BoundaryLine],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Count directional boundary crossings while excluding occlusion-gap jumps."""
    event_cols = ["line", "frame", "time_s", "track_id", "direction_sign", "direction_label", "x_px", "y_px"]
    total_duration_min = max(float(occupancy["sample_seconds"].sum()) / 60.0, 1e-9)

    events: list[dict[str, Any]] = []
    if not enriched_tracks.empty and lines:
        for tid, grp in enriched_tracks.groupby("track_id"):
            g = grp.sort_values("frame")
            xs = g["x_px"].to_numpy(dtype=np.float64)
            ys = g["y_px"].to_numpy(dtype=np.float64)
            frames = g["frame"].to_numpy(dtype=int)
            times = g["time_s"].to_numpy(dtype=float)
            gaps = g["is_gap"].to_numpy(dtype=bool)

            for i in range(1, len(g)):
                if gaps[i]:
                    continue  # Never count phantom crossings across missing-frame gaps
                a1 = np.array([xs[i - 1], ys[i - 1]], dtype=np.float64)
                a2 = np.array([xs[i], ys[i]], dtype=np.float64)
                for line in lines:
                    b1 = np.asarray(line.p1_px, dtype=np.float64)
                    b2 = np.asarray(line.p2_px, dtype=np.float64)
                    direction = _segment_crossing_direction(a1, a2, b1, b2)
                    if direction != 0:
                        events.append(
                            {
                                "line": line.name,
                                "frame": int(frames[i]),
                                "time_s": float(times[i]),
                                "track_id": int(tid),
                                "direction_sign": int(direction),
                                "direction_label": line.forward_label if direction > 0 else line.reverse_label,
                                "x_px": float(0.5 * (a1[0] + a2[0])),
                                "y_px": float(0.5 * (a1[1] + a2[1])),
                            }
                        )

    events_df = pd.DataFrame(events, columns=event_cols)
    summary_rows = []
    for line in lines:
        sub = events_df[events_df["line"] == line.name] if not events_df.empty else events_df
        fwd = int((sub["direction_sign"] > 0).sum()) if not sub.empty else 0
        rev = int((sub["direction_sign"] < 0).sum()) if not sub.empty else 0
        total = fwd + rev
        summary_rows.append(
            {
                "line": line.name,
                "forward_label": line.forward_label,
                "reverse_label": line.reverse_label,
                "forward_count": fwd,
                "reverse_count": rev,
                "net_flow": fwd - rev,
                "total_crossings": total,
                "flow_rate_per_min": round(total / total_duration_min, 2),
                "forward_rate_per_min": round(fwd / total_duration_min, 2),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    return events_df, summary_df


def kaplan_meier_median(durations: np.ndarray, observed_complete: np.ndarray) -> float:
    """Compute Kaplan-Meier survival median accounting for right-censored dwell durations.

    Args:
        durations: 1D array of positive dwell durations (seconds).
        observed_complete: 1D boolean array (True = exact exit observed, False = right-censored).

    Returns:
        Estimated median dwell time (seconds), or NaN if survival never drops to <= 0.5.
    """
    d = np.asarray(durations, dtype=float)
    e = np.asarray(observed_complete, dtype=bool)
    valid = np.isfinite(d) & (d >= 0)
    d, e = d[valid], e[valid]
    if len(d) == 0:
        return float("nan")

    event_times = np.sort(np.unique(d[e]))
    if len(event_times) == 0:
        return float("nan")

    surv = 1.0
    for t in event_times:
        at_risk = int(np.sum(d >= t))
        events_at_t = int(np.sum((d == t) & e))
        if at_risk > 0:
            surv *= 1.0 - (events_at_t / at_risk)
        if surv <= 0.5:
            return float(t)
    return float("nan")


def compute_zone_dwell_times(
    enriched_tracks: pd.DataFrame,
    occupancy: pd.DataFrame,
    zones: Sequence[ZonePolygon],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract contiguous zone visits with explicit left/right censoring flags and KM medians."""
    visit_cols = [
        "track_id",
        "zone",
        "visit_index",
        "start_frame",
        "end_frame",
        "start_s",
        "end_s",
        "dwell_s",
        "observations",
        "left_censored",
        "right_censored",
        "is_complete",
    ]
    if enriched_tracks.empty:
        empty_visits = pd.DataFrame(columns=visit_cols)
        empty_summary = pd.DataFrame(
            [
                {
                    "zone": z.name,
                    "total_visits": 0,
                    "complete_visits": 0,
                    "censored_pct": 0.0,
                    "observed_median_dwell_s": np.nan,
                    "complete_median_dwell_s": np.nan,
                    "km_median_dwell_s": np.nan,
                    "p90_observed_dwell_s": np.nan,
                }
                for z in zones
            ]
        )
        return empty_visits, empty_summary

    first_clip_frame = int(occupancy["frame"].min())
    last_clip_frame = int(occupancy["frame"].max())

    visits: list[dict[str, Any]] = []
    for tid, grp in enriched_tracks.groupby("track_id"):
        g = grp.sort_values("frame").reset_index(drop=True)
        zone_changed = g["zone"].ne(g["zone"].shift(1))
        seg_ids = (zone_changed | g["is_gap"]).cumsum()

        visit_counter: dict[str, int] = {}
        for _, seg in g.groupby(seg_ids):
            z_name = str(seg["zone"].iloc[0])
            if z_name == "Outside":
                continue
            visit_counter[z_name] = visit_counter.get(z_name, 0) + 1
            start_idx = int(seg.index[0])
            end_idx = int(seg.index[-1])
            start_frame = int(seg["frame"].iloc[0])
            end_frame = int(seg["frame"].iloc[-1])

            # Left-censored if visit starts at clip start, after a missing-frame gap,
            # or at track birth inside a non-entry zone (unknown prior presence).
            left_cens = bool(
                start_frame == first_clip_frame
                or bool(seg["is_gap"].iloc[0])
                or start_idx == 0
            )
            # Right-censored if visit ends at clip end, immediately precedes a gap,
            # or ends because the track disappeared inside the zone.
            next_is_gap = bool(g["is_gap"].iloc[end_idx + 1]) if end_idx + 1 < len(g) else False
            right_cens = bool(
                end_frame == last_clip_frame
                or next_is_gap
                or end_idx == len(g) - 1
            )
            dwell_s = float(seg["sample_seconds"].sum())
            visits.append(
                {
                    "track_id": int(tid),
                    "zone": z_name,
                    "visit_index": visit_counter[z_name],
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                    "start_s": round(float(seg["time_s"].iloc[0]), 3),
                    "end_s": round(float(seg["time_s"].iloc[-1]), 3),
                    "dwell_s": round(dwell_s, 3),
                    "observations": int(len(seg)),
                    "left_censored": left_cens,
                    "right_censored": right_cens,
                    "is_complete": not (left_cens or right_cens),
                }
            )

    visits_df = pd.DataFrame(visits, columns=visit_cols)
    summary_rows = []
    for z in zones:
        sub = visits_df[visits_df["zone"] == z.name] if not visits_df.empty else visits_df
        total = len(sub)
        complete = sub[sub["is_complete"]] if total else sub
        # For KM survival on right-censored visits, exclude left-censored visits (unknown entry time)
        km_sub = sub[~sub["left_censored"]] if total else sub
        km_med = (
            kaplan_meier_median(
                km_sub["dwell_s"].to_numpy(dtype=float),
                (~km_sub["right_censored"]).to_numpy(dtype=bool),
            )
            if len(km_sub)
            else float("nan")
        )
        summary_rows.append(
            {
                "zone": z.name,
                "total_visits": int(total),
                "complete_visits": int(len(complete)),
                "censored_pct": round(float((~sub["is_complete"]).mean() * 100.0), 1) if total else 0.0,
                "observed_median_dwell_s": round(float(sub["dwell_s"].median()), 3) if total else np.nan,
                "complete_median_dwell_s": round(float(complete["dwell_s"].median()), 3) if len(complete) else np.nan,
                "km_median_dwell_s": round(km_med, 3) if np.isfinite(km_med) else np.nan,
                "p90_observed_dwell_s": round(float(sub["dwell_s"].quantile(0.90)), 3) if total else np.nan,
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    return visits_df, summary_df


def score_candidate_bottlenecks(
    zone_summary: pd.DataFrame,
    dwell_summary: pd.DataFrame,
    enriched_tracks: pd.DataFrame,
    calibrator: HomographyCalibrator | None = None,
) -> pd.DataFrame:
    """Rank zones by a composite candidate congestion index (0-100).

    Combines persistent occupancy (or calibrated density), speed slowdown relative to scene
    free-flow speed (85th percentile), and elevated dwell time so fast busy corridors are not
    misclassified as bottlenecks.
    """
    cal = calibrator or HomographyCalibrator.uncalibrated()
    merged = zone_summary.merge(dwell_summary, on="zone", how="left")
    if merged.empty:
        return merged

    spd_col = "speed_m_s" if cal.is_calibrated else "speed_px_s"
    zone_spd_col = "median_speed_m_s" if cal.is_calibrated else "median_speed_px_s"
    occ_col = "mean_density_p_m2" if (cal.is_calibrated and merged["mean_density_p_m2"].notna().any()) else "mean_occupancy"

    valid_speeds = enriched_tracks[spd_col].dropna() if not enriched_tracks.empty else pd.Series(dtype=float)
    free_flow_speed = float(valid_speeds.quantile(0.85)) if len(valid_speeds) >= 5 else float("nan")

    max_occ = float(merged[occ_col].max()) if merged[occ_col].notna().any() else 0.0
    dwell_vals = merged["km_median_dwell_s"].fillna(merged["observed_median_dwell_s"]).fillna(0.0)
    max_dwell = float(dwell_vals.max()) if len(dwell_vals) else 0.0

    occ_score = (merged[occ_col].fillna(0.0) / max_occ).clip(0.0, 1.0) if max_occ > 0 else pd.Series(0.0, index=merged.index)
    if np.isfinite(free_flow_speed) and free_flow_speed > 0:
        slowdown_score = (1.0 - (merged[zone_spd_col].fillna(free_flow_speed) / free_flow_speed)).clip(0.0, 1.0)
    else:
        slowdown_score = pd.Series(0.0, index=merged.index)
    dwell_score = (dwell_vals / max_dwell).clip(0.0, 1.0) if max_dwell > 0 else pd.Series(0.0, index=merged.index)

    # Zero-occupancy zones cannot be bottlenecks
    active_mask = merged["mean_occupancy"] > 0
    composite = np.where(
        active_mask,
        100.0 * (0.40 * occ_score + 0.35 * slowdown_score + 0.25 * dwell_score),
        0.0,
    )

    reasons = []
    for o_s, s_s, d_s, act in zip(occ_score, slowdown_score, dwell_score, active_mask):
        if not act:
            reasons.append("inactive")
            continue
        tags = []
        if o_s >= 0.60:
            tags.append("high occupancy")
        if s_s >= 0.35:
            tags.append("slowed movement")
        if d_s >= 0.60:
            tags.append("elevated dwell")
        reasons.append(" + ".join(tags) if tags else "free-flowing")

    result = merged.copy()
    result["free_flow_speed_ref"] = round(free_flow_speed, 3) if np.isfinite(free_flow_speed) else np.nan
    result["occupancy_component"] = occ_score.round(3)
    result["slowdown_component"] = slowdown_score.round(3)
    result["dwell_component"] = dwell_score.round(3)
    result["congestion_index"] = np.round(composite, 1)
    result["candidate_status"] = pd.cut(
        result["congestion_index"],
        bins=[-0.1, 35.0, 60.0, 100.1],
        labels=["Free-flowing", "Moderate watch", "Candidate bottleneck"],
    ).astype(str)
    result["drivers"] = reasons
    result["is_calibrated"] = cal.is_calibrated
    return result.sort_values("congestion_index", ascending=False).reset_index(drop=True)


def compute_spatial_speed_grid(
    enriched_tracks: pd.DataFrame,
    width: int,
    height: int,
    grid_x: int = 32,
    grid_y: int = 18,
    use_metric: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute binned mean speed and observation count grids for spatial slowdown heatmaps."""
    spd_col = "speed_m_s" if use_metric else "speed_px_s"
    valid = enriched_tracks.dropna(subset=[spd_col]) if not enriched_tracks.empty else enriched_tracks
    if valid.empty:
        return np.full((grid_x, grid_y), np.nan), np.zeros((grid_x, grid_y), dtype=float)

    counts, _, _ = np.histogram2d(
        valid["x_px"], valid["y_px"], bins=[grid_x, grid_y], range=[[0, width], [0, height]]
    )
    speed_sum, _, _ = np.histogram2d(
        valid["x_px"],
        valid["y_px"],
        bins=[grid_x, grid_y],
        range=[[0, width], [0, height]],
        weights=valid[spd_col].to_numpy(dtype=float),
    )
    mean_speed = np.divide(speed_sum, counts, out=np.full_like(speed_sum, np.nan), where=counts > 0)
    return mean_speed, counts


def generate_synthetic_plaza_scenario(
    n_people: int = 45,
    n_frames: int = 300,
    fps: float = 10.0,
    width: int = 1280,
    height: int = 720,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Generate a realistic synthetic concourse with a clear Central Concourse slowdown/bottleneck."""
    rng = np.random.default_rng(seed)
    rows = []

    for pid in range(1, n_people + 1):
        start_f = int(rng.integers(0, max(1, n_frames - 90)))
        route_choice = float(rng.random())
        # 65% pass through the congested Central Concourse; 20% use fast South Bypass; 15% dwell in North Queue
        if route_choice < 0.65:
            y_target = float(rng.uniform(0.32 * height, 0.68 * height))
            in_central_slowdown = True
        elif route_choice < 0.85:
            y_target = float(rng.uniform(0.82 * height, 0.93 * height))
            in_central_slowdown = False
        else:
            y_target = float(rng.uniform(0.08 * height, 0.19 * height))
            in_central_slowdown = True

        x = float(rng.uniform(0.05 * width, 0.14 * width))
        y = float(rng.uniform(0.25 * height, 0.75 * height))
        base_vx = float(rng.uniform(11.0, 15.0))  # px per frame (~110-150 px/s)

        for f in range(start_f, n_frames):
            # Move smoothly toward chosen lane
            y += 0.12 * (y_target - y) + float(rng.normal(0.0, 0.8))
            y = float(np.clip(y, 15.0, height - 15.0))

            # Slow down sharply inside Central Concourse / North Queue (x in [0.28w, 0.62w])
            if in_central_slowdown and (0.28 * width <= x <= 0.62 * width):
                vx = base_vx * float(rng.uniform(0.22, 0.36))
            else:
                vx = base_vx * float(rng.uniform(0.90, 1.12))

            x += vx
            if x >= width - 15.0:
                break
            rows.append([f, f / fps, pid, x, y, 26.0, 30.0, 0.94])

    tracks = pd.DataFrame(
        rows, columns=["frame", "time_s", "track_id", "x_px", "y_px", "box_w_px", "box_h_px", "confidence"]
    )
    occupancy = pd.DataFrame({"frame": np.arange(n_frames)})
    occupancy["time_s"] = occupancy["frame"] / fps
    occupancy["tracked_count"] = (
        occupancy["frame"].map(tracks.groupby("frame")["track_id"].nunique()).fillna(0).astype(int)
    )
    occupancy["detected_count"] = occupancy["tracked_count"]
    occupancy["sample_seconds"] = 1.0 / fps
    metadata = {
        "source": "Synthetic attraction concourse (bottleneck demo)",
        "fps": fps,
        "width_px": width,
        "height_px": height,
        "represented_seconds": float(occupancy["sample_seconds"].sum()),
        "processed_frames": n_frames,
    }
    return tracks, occupancy, metadata
