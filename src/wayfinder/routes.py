"""Phase 3 route discovery: resampled trajectory clustering, behavioral profiling, stability & O-D matrices."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score, silhouette_score

from wayfinder.spatial import HomographyCalibrator, ZonePolygon


@dataclass(frozen=True)
class RouteClusteringConfig:
    """Configuration for trajectory extraction, behavioral labeling, and DBSCAN route clustering."""

    min_observations: int = 4
    min_duration_s: float = 0.4
    n_resample: int = 10
    # Normalized RMS path distance threshold (fraction of frame width/height)
    dbscan_eps: float = 0.09
    dbscan_min_samples: int = 3
    # Behavioral thresholds (metric when calibrated; pixel fallback otherwise)
    stationary_disp_m: float = 1.5
    stationary_speed_m_s: float = 0.35
    stationary_disp_px: float = 120.0
    stationary_speed_px_s: float = 28.0
    direct_straightness_min: float = 0.72
    stability_runs: int = 10
    stability_subsample_frac: float = 0.80
    random_seed: int = 42


def resample_polyline(xs: np.ndarray, ys: np.ndarray, n_points: int = 10) -> np.ndarray:
    """Resample a 2D polyline to n_points uniformly spaced along arc length.

    Returns an (n_points, 2) float64 array. Stationary polylines return repeated anchor points.
    """
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if len(x) == 0:
        raise ValueError("Cannot resample an empty polyline.")
    if len(x) == 1:
        return np.repeat([[x[0], y[0]]], n_points, axis=0)

    seg_len = np.hypot(np.diff(x), np.diff(y))
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = float(cum[-1])
    if total <= 1e-9:
        return np.repeat([[float(np.mean(x)), float(np.mean(y))]], n_points, axis=0)

    target = np.linspace(0.0, total, n_points)
    rx = np.interp(target, cum, x)
    ry = np.interp(target, cum, y)
    return np.column_stack([rx, ry])


def compress_zone_sequence(zones: Sequence[str], drop_outside: bool = True) -> str:
    """Collapse consecutive duplicate zone labels into a readable route string."""
    seq: list[str] = []
    for z in zones:
        z_str = str(z)
        if drop_outside and z_str == "Outside":
            continue
        if not seq or seq[-1] != z_str:
            seq.append(z_str)
    if not seq:
        return "Outside"
    return " -> ".join(seq)


def extract_trajectory_features(
    enriched_tracks: pd.DataFrame,
    width: int,
    height: int,
    calibrator: HomographyCalibrator | None = None,
    cfg: RouteClusteringConfig | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Extract continuous trajectory segments, geometric/behavioral features, and resampled path vectors.

    Returns:
        features_df: One row per continuous trajectory segment meeting duration/observation minimums.
        path_vectors: (M, 2 * n_resample) normalized array scaled by 1/sqrt(n_resample) so
            Euclidean distance directly equals RMS normalized path distance.
    """
    c = cfg or RouteClusteringConfig()
    cal = calibrator or HomographyCalibrator.uncalibrated()
    is_cal = cal.is_calibrated and ("x_m" in enriched_tracks.columns) and enriched_tracks["x_m"].notna().any()

    cols = [
        "segment_id",
        "track_id",
        "observations",
        "start_s",
        "end_s",
        "duration_s",
        "start_x_px",
        "start_y_px",
        "end_x_px",
        "end_y_px",
        "path_length_px",
        "net_disp_px",
        "path_length_m",
        "net_disp_m",
        "straightness",
        "heading_deg",
        "mean_speed_px_s",
        "mean_speed_m_s",
        "origin_zone",
        "destination_zone",
        "zone_sequence",
        "is_through_trip",
        "behavior_type",
    ]
    if enriched_tracks.empty:
        return pd.DataFrame(columns=cols), np.empty((0, 2 * c.n_resample), dtype=np.float64)

    rows: list[dict[str, Any]] = []
    vectors: list[np.ndarray] = []
    seg_counter = 0

    for tid, grp in enriched_tracks.groupby("track_id"):
        g = grp.sort_values("frame").reset_index(drop=True)
        gap_ids = g["is_gap"].cumsum() if "is_gap" in g.columns else 0
        for _, seg in g.groupby(gap_ids):
            if len(seg) < c.min_observations:
                continue
            start_s = float(seg["time_s"].iloc[0])
            end_s = float(seg["time_s"].iloc[-1])
            dur_s = end_s - start_s
            if dur_s < c.min_duration_s:
                continue

            xs = seg["x_px"].to_numpy(dtype=np.float64)
            ys = seg["y_px"].to_numpy(dtype=np.float64)
            step_px = np.hypot(np.diff(xs), np.diff(ys))
            path_px = float(step_px.sum())
            dx_net, dy_net = float(xs[-1] - xs[0]), float(ys[-1] - ys[0])
            disp_px = float(np.hypot(dx_net, dy_net))
            straightness = float(np.clip(disp_px / path_px, 0.0, 1.0)) if path_px > 1e-6 else 0.0
            heading_deg = float(np.degrees(np.arctan2(-dy_net, dx_net)))  # +90 = north/up, 0 = east/right

            spd_px = float(seg["speed_px_s"].dropna().mean()) if ("speed_px_s" in seg.columns and seg["speed_px_s"].notna().any()) else (path_px / max(dur_s, 1e-6))

            if is_cal and seg["x_m"].notna().all():
                xm = seg["x_m"].to_numpy(dtype=np.float64)
                ym = seg["y_m"].to_numpy(dtype=np.float64)
                path_m = float(np.hypot(np.diff(xm), np.diff(ym)).sum())
                disp_m = float(np.hypot(xm[-1] - xm[0], ym[-1] - ym[0]))
                spd_m = float(seg["speed_m_s"].dropna().mean()) if ("speed_m_s" in seg.columns and seg["speed_m_s"].notna().any()) else (path_m / max(dur_s, 1e-6))
            else:
                path_m, disp_m, spd_m = np.nan, np.nan, np.nan

            # Behavioral classification
            if is_cal and np.isfinite(disp_m) and np.isfinite(spd_m):
                is_stationary = (disp_m < c.stationary_disp_m) and (spd_m < c.stationary_speed_m_s)
            else:
                is_stationary = (disp_px < c.stationary_disp_px) and (spd_px < c.stationary_speed_px_s)

            if is_stationary:
                behavior = "Stationary / Waiting"
            elif straightness >= c.direct_straightness_min:
                behavior = "Direct Transit"
            else:
                behavior = "Meandering / Browsing"

            zone_list = seg["zone"].astype(str).tolist() if "zone" in seg.columns else ["Outside"]
            non_out = [z for z in zone_list if z != "Outside"]
            origin_z = non_out[0] if non_out else "Outside"
            dest_z = non_out[-1] if non_out else "Outside"
            z_seq = compress_zone_sequence(zone_list, drop_outside=True)

            # Normalized resampled polyline scaled by 1/sqrt(n_resample) so Euclidean dist == RMS path dist
            resampled = resample_polyline(xs / float(width), ys / float(height), n_points=c.n_resample)
            vec = resampled.reshape(-1) / np.sqrt(float(c.n_resample))

            seg_counter += 1
            rows.append(
                {
                    "segment_id": seg_counter,
                    "track_id": int(tid),
                    "observations": int(len(seg)),
                    "start_s": round(start_s, 3),
                    "end_s": round(end_s, 3),
                    "duration_s": round(dur_s, 3),
                    "start_x_px": round(float(xs[0]), 1),
                    "start_y_px": round(float(ys[0]), 1),
                    "end_x_px": round(float(xs[-1]), 1),
                    "end_y_px": round(float(ys[-1]), 1),
                    "path_length_px": round(path_px, 1),
                    "net_disp_px": round(disp_px, 1),
                    "path_length_m": round(path_m, 2) if np.isfinite(path_m) else np.nan,
                    "net_disp_m": round(disp_m, 2) if np.isfinite(disp_m) else np.nan,
                    "straightness": round(straightness, 3),
                    "heading_deg": round(heading_deg, 1),
                    "mean_speed_px_s": round(spd_px, 2) if np.isfinite(spd_px) else np.nan,
                    "mean_speed_m_s": round(spd_m, 3) if np.isfinite(spd_m) else np.nan,
                    "origin_zone": origin_z,
                    "destination_zone": dest_z,
                    "zone_sequence": z_seq,
                    "is_through_trip": bool(origin_z != dest_z and origin_z != "Outside" and dest_z != "Outside"),
                    "behavior_type": behavior,
                }
            )
            vectors.append(vec)

    if not rows:
        return pd.DataFrame(columns=cols), np.empty((0, 2 * c.n_resample), dtype=np.float64)
    return pd.DataFrame(rows, columns=cols), np.vstack(vectors)


def cluster_trajectories_dbscan(
    features_df: pd.DataFrame,
    path_vectors: np.ndarray,
    width: int,
    height: int,
    cfg: RouteClusteringConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, np.ndarray], dict[str, Any]]:
    """Cluster resampled spatial trajectories with DBSCAN and build cluster profiles + centroid paths."""
    c = cfg or RouteClusteringConfig()
    clustered = features_df.copy()

    if len(clustered) == 0:
        clustered["route_cluster"] = pd.Series(dtype=int)
        return clustered, pd.DataFrame(), {}, {
            "n_trajectories": 0,
            "n_clusters": 0,
            "noise_pct": 0.0,
            "silhouette_score": np.nan,
        }

    model = DBSCAN(eps=c.dbscan_eps, min_samples=c.dbscan_min_samples, metric="euclidean")
    raw_labels = model.fit_predict(path_vectors)

    # Relabel non-noise clusters by descending trajectory count (Route 1 = largest cluster)
    non_noise = [lbl for lbl in np.unique(raw_labels) if lbl >= 0]
    counts = sorted(non_noise, key=lambda lbl: int(np.sum(raw_labels == lbl)), reverse=True)
    remap = {old: new_id for new_id, old in enumerate(counts, start=1)}
    labels = np.array([remap[lbl] if lbl in remap else -1 for lbl in raw_labels], dtype=int)
    clustered["route_cluster"] = labels

    valid_mask = labels > 0
    n_clusters = len(counts)
    noise_pct = round(float(np.mean(labels == -1) * 100.0), 1)
    if n_clusters >= 2 and int(valid_mask.sum()) > n_clusters:
        sil = round(float(silhouette_score(path_vectors[valid_mask], labels[valid_mask])), 4)
    else:
        sil = float("nan")

    # Compute cluster profiles and centroid polylines in pixel coordinates
    centroids_px: dict[int, np.ndarray] = {}
    profile_rows: list[dict[str, Any]] = []
    scale = np.sqrt(float(c.n_resample))

    for cid in range(1, n_clusters + 1):
        mask = labels == cid
        sub = clustered[mask]
        mean_vec = path_vectors[mask].mean(axis=0) * scale
        pts_norm = mean_vec.reshape(c.n_resample, 2)
        pts_px = np.column_stack([pts_norm[:, 0] * float(width), pts_norm[:, 1] * float(height)])
        centroids_px[cid] = pts_px

        dom_seq = str(sub["zone_sequence"].mode().iloc[0]) if not sub["zone_sequence"].empty else "Unknown"
        dom_beh = str(sub["behavior_type"].mode().iloc[0]) if not sub["behavior_type"].empty else "Unknown"
        med_spd_px = float(sub["mean_speed_px_s"].dropna().median()) if sub["mean_speed_px_s"].notna().any() else np.nan
        med_spd_m = float(sub["mean_speed_m_s"].dropna().median()) if sub["mean_speed_m_s"].notna().any() else np.nan
        med_len_m = float(sub["path_length_m"].dropna().median()) if sub["path_length_m"].notna().any() else np.nan

        profile_rows.append(
            {
                "route_cluster": cid,
                "route_label": f"Route {cid}: {dom_seq}",
                "trajectory_count": int(len(sub)),
                "share_pct": round(float(len(sub) / len(clustered) * 100.0), 1),
                "dominant_sequence": dom_seq,
                "dominant_behavior": dom_beh,
                "median_duration_s": round(float(sub["duration_s"].median()), 2),
                "median_straightness": round(float(sub["straightness"].median()), 3),
                "median_speed_px_s": round(med_spd_px, 2) if np.isfinite(med_spd_px) else np.nan,
                "median_speed_m_s": round(med_spd_m, 3) if np.isfinite(med_spd_m) else np.nan,
                "median_path_m": round(med_len_m, 2) if np.isfinite(med_len_m) else np.nan,
            }
        )

    profiles_df = pd.DataFrame(profile_rows)
    metrics = {
        "n_trajectories": int(len(clustered)),
        "n_clusters": int(n_clusters),
        "noise_count": int(np.sum(labels == -1)),
        "noise_pct": noise_pct,
        "silhouette_score": sil,
        "dbscan_eps": c.dbscan_eps,
        "dbscan_min_samples": c.dbscan_min_samples,
    }
    return clustered, profiles_df, centroids_px, metrics


def compute_cluster_stability(
    path_vectors: np.ndarray,
    full_labels: np.ndarray,
    cfg: RouteClusteringConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Quantify clustering stability via repeated random subsampling Adjusted Rand Index (ARI)."""
    c = cfg or RouteClusteringConfig()
    n = len(path_vectors)
    if n < max(6, c.dbscan_min_samples * 2):
        return pd.DataFrame(columns=["run", "sample_size", "n_clusters", "ari"]), {
            "mean_ari": float("nan"),
            "std_ari": float("nan"),
            "min_ari": float("nan"),
            "runs": 0,
        }

    rng = np.random.default_rng(c.random_seed)
    sub_size = max(c.dbscan_min_samples + 1, int(round(n * c.stability_subsample_frac)))
    rows = []
    for run in range(1, c.stability_runs + 1):
        idx = rng.choice(n, size=sub_size, replace=False)
        sub_labels = DBSCAN(eps=c.dbscan_eps, min_samples=c.dbscan_min_samples).fit_predict(path_vectors[idx])
        ari = float(adjusted_rand_score(full_labels[idx], sub_labels))
        n_cl = len([x for x in np.unique(sub_labels) if x >= 0])
        rows.append({"run": run, "sample_size": int(sub_size), "n_clusters": int(n_cl), "ari": round(ari, 4)})

    df = pd.DataFrame(rows)
    summary = {
        "mean_ari": round(float(df["ari"].mean()), 4),
        "std_ari": round(float(df["ari"].std(ddof=0)), 4),
        "min_ari": round(float(df["ari"].min()), 4),
        "runs": int(len(df)),
    }
    return df, summary


def sweep_dbscan_eps(
    path_vectors: np.ndarray,
    eps_grid: Sequence[float] = (0.04, 0.06, 0.08, 0.10, 0.12, 0.15),
    min_samples: int = 3,
) -> pd.DataFrame:
    """Evaluate DBSCAN cluster count, noise %, and silhouette score across candidate eps thresholds."""
    rows = []
    for eps in eps_grid:
        if len(path_vectors) == 0:
            rows.append({"eps": eps, "n_clusters": 0, "noise_pct": 0.0, "silhouette": np.nan})
            continue
        lbls = DBSCAN(eps=float(eps), min_samples=min_samples).fit_predict(path_vectors)
        non_noise = [x for x in np.unique(lbls) if x >= 0]
        valid = lbls >= 0
        sil = (
            round(float(silhouette_score(path_vectors[valid], lbls[valid])), 4)
            if len(non_noise) >= 2 and int(valid.sum()) > len(non_noise)
            else np.nan
        )
        rows.append(
            {
                "eps": float(eps),
                "n_clusters": len(non_noise),
                "noise_pct": round(float(np.mean(lbls == -1) * 100.0), 1),
                "silhouette": sil,
            }
        )
    return pd.DataFrame(rows)


def compute_od_matrix(
    features_df: pd.DataFrame,
    zones: Sequence[ZonePolygon] | None = None,
    include_outside: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build Origin x Destination count matrix and top zone-sequence transition summary."""
    zone_names = [z.name for z in zones] if zones else []
    if include_outside and "Outside" not in zone_names:
        zone_names.append("Outside")

    if features_df.empty:
        od = pd.DataFrame(0, index=zone_names, columns=zone_names, dtype=int)
        od.index.name = "origin_zone"
        return od, pd.DataFrame(columns=["zone_sequence", "trajectory_count", "share_pct", "is_through_trip"])

    sub = features_df if include_outside else features_df[
        (features_df["origin_zone"] != "Outside") & (features_df["destination_zone"] != "Outside")
    ]
    if not zone_names:
        zone_names = sorted(set(sub["origin_zone"]).union(set(sub["destination_zone"])))

    od = (
        pd.crosstab(sub["origin_zone"], sub["destination_zone"])
        .reindex(index=zone_names, columns=zone_names, fill_value=0)
        .astype(int)
    )
    od.index.name = "origin_zone"

    seq_counts = (
        features_df.groupby("zone_sequence", as_index=False)
        .agg(
            trajectory_count=("segment_id", "count"),
            through_trips=("is_through_trip", "sum"),
            median_speed_px_s=("mean_speed_px_s", "median"),
            median_speed_m_s=("mean_speed_m_s", "median"),
            median_straightness=("straightness", "median"),
        )
        .sort_values("trajectory_count", ascending=False)
        .reset_index(drop=True)
    )
    seq_counts["share_pct"] = (seq_counts["trajectory_count"] / len(features_df) * 100.0).round(1)
    seq_counts["median_speed_px_s"] = seq_counts["median_speed_px_s"].round(2)
    seq_counts["median_speed_m_s"] = seq_counts["median_speed_m_s"].round(3)
    seq_counts["median_straightness"] = seq_counts["median_straightness"].round(3)
    return od, seq_counts
