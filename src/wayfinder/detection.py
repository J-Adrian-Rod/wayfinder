"""Pedestrian detection engine supporting full-frame and overlapping tiled YOLO inference."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class DetectorConfig:
    """Configuration for a single pedestrian detection experiment."""

    weights: str = "yolo11n.pt"
    mode: str = "tiled"  # "full" or "tiled"
    imgsz: int = 960
    conf: float = 0.12
    iou: float = 0.50
    classes: tuple[int, ...] = (0,)
    max_det: int = 1000
    # Tiled inference parameters (used when mode == "tiled")
    tile_size: int = 960
    overlap: float = 0.20
    nms_iou: float = 0.40
    # Intersection-over-smaller-box threshold to suppress partial boxes clipped at tile borders.
    # Set to None to disable containment suppression.
    nms_ios: float | None = 0.65
    tile_batch: int = 2
    # Optional geometric sanity filters in pixels / frame-area fraction
    min_box_px: float = 4.0
    max_box_area_frac: float = 0.25

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["classes"] = list(self.classes)
        return data


DEFAULT_EXPERIMENTS: dict[str, DetectorConfig] = {
    "baseline": DetectorConfig(
        weights="yolo11n.pt",
        mode="full",
        imgsz=640,
        conf=0.25,
        nms_ios=None,
    ),
    "high_res": DetectorConfig(
        weights="yolo11n.pt",
        mode="full",
        imgsz=1280,
        conf=0.15,
        nms_ios=None,
    ),
    "tiled_960_n": DetectorConfig(
        weights="yolo11n.pt",
        mode="tiled",
        imgsz=960,
        conf=0.12,
        tile_size=960,
        overlap=0.20,
        nms_iou=0.40,
        nms_ios=0.65,
        tile_batch=2,
    ),
    "tiled_640_n": DetectorConfig(
        weights="yolo11n.pt",
        mode="tiled",
        imgsz=640,
        conf=0.12,
        tile_size=640,
        overlap=0.25,
        nms_iou=0.40,
        nms_ios=0.65,
        tile_batch=4,
    ),
    "tiled_960_s": DetectorConfig(
        weights="yolo11s.pt",
        mode="tiled",
        imgsz=960,
        conf=0.15,
        tile_size=960,
        overlap=0.20,
        nms_iou=0.40,
        nms_ios=0.65,
        tile_batch=2,
    ),
}


def axis_starts(length: int, tile: int, overlap: float) -> list[int]:
    """Compute tile start coordinates along one image axis with guaranteed boundary coverage."""
    if length < 1:
        raise ValueError("length must be positive.")
    if tile < 1 or not (0.0 <= overlap < 1.0):
        raise ValueError("tile must be positive and overlap must be in [0, 1).")
    last = max(0, length - tile)
    step = max(1, int(round(tile * (1.0 - overlap))))
    starts = list(range(0, last + 1, step))
    if starts[-1] != last:
        starts.append(last)
    return starts


def tile_bounds(width: int, height: int, tile: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """Return overlapping (x1, y1, x2, y2) tile bounds covering a width x height image."""
    return [
        (x, y, min(x + tile, width), min(y + tile, height))
        for y in axis_starts(height, tile, overlap)
        for x in axis_starts(width, tile, overlap)
    ]


def nms_xyxy(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.40,
    ios_threshold: float | None = None,
) -> np.ndarray:
    """Global non-maximum suppression with optional tile-edge containment (IoS) suppression.

    Args:
        boxes: (N, 4) float array in [x1, y1, x2, y2] format.
        scores: (N,) float confidence scores.
        iou_threshold: Suppress lower-scoring box if IoU > iou_threshold.
        ios_threshold: Optional intersection-over-smaller-box threshold. Suppresses partial
            edge-clipped boxes that sit largely inside a higher-scoring full box from an
            adjacent tile.
    """
    if len(boxes) == 0:
        return np.empty(0, dtype=int)
    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)

    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []

    while len(order) > 0:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        if len(rest) == 0:
            break

        lt = np.maximum(boxes[i, :2], boxes[rest, :2])
        rb = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        inter = np.prod(np.maximum(0.0, rb - lt), axis=1)

        union = areas[i] + areas[rest] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        keep_mask = iou <= iou_threshold

        if ios_threshold is not None:
            min_area = np.minimum(areas[i], areas[rest])
            ios = np.divide(inter, min_area, out=np.zeros_like(inter), where=min_area > 0)
            keep_mask = keep_mask & (ios <= ios_threshold)

        order = rest[keep_mask]

    return np.asarray(keep, dtype=int)


def extract_boxes(result: Any, offset: tuple[int, int] = (0, 0)) -> tuple[np.ndarray, np.ndarray]:
    """Extract [x1, y1, x2, y2] boxes and confidence scores from an Ultralytics Result."""
    if result.boxes is None or len(result.boxes) == 0:
        return np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32)
    boxes = result.boxes.xyxy.cpu().numpy().astype(np.float32).copy()
    scores = result.boxes.conf.cpu().numpy().astype(np.float32)
    boxes += np.asarray([offset[0], offset[1], offset[0], offset[1]], dtype=np.float32)
    return boxes, scores


def filter_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    width: int,
    height: int,
    min_box_px: float = 4.0,
    max_box_area_frac: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Clip detections to image bounds and filter invalid or extreme-size boxes."""
    if len(boxes) == 0:
        return np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.float32)
    boxes = np.asarray(boxes, dtype=np.float32).copy()
    scores = np.asarray(scores, dtype=np.float32).copy()

    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(width))
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(height))

    bw = boxes[:, 2] - boxes[:, 0]
    bh = boxes[:, 3] - boxes[:, 1]
    area = bw * bh
    max_area = float(width * height) * max_box_area_frac

    valid = (
        (bw >= min_box_px)
        & (bh >= min_box_px)
        & (area <= max_area)
        & np.isfinite(boxes).all(axis=1)
        & np.isfinite(scores)
    )
    return boxes[valid], scores[valid]


def get_yolo_model(weights: str, model_cache: dict[str, Any] | None = None) -> Any:
    """Load and optionally cache an Ultralytics YOLO model."""
    from ultralytics import YOLO

    if model_cache is not None and weights in model_cache:
        return model_cache[weights]
    model = YOLO(weights)
    if model_cache is not None:
        model_cache[weights] = model
    return model


def detect_frame(
    frame: np.ndarray,
    cfg: DetectorConfig | Mapping[str, Any],
    device: int | str = "cpu",
    model_cache: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run full-frame or tiled YOLO pedestrian detection on a single BGR frame."""
    if isinstance(cfg, Mapping):
        cfg = DetectorConfig(**{k: v for k, v in cfg.items() if k in DetectorConfig.__dataclass_fields__})

    model = get_yolo_model(cfg.weights, model_cache=model_cache)
    predict_args = dict(
        imgsz=cfg.imgsz,
        conf=cfg.conf,
        classes=list(cfg.classes),
        iou=cfg.iou,
        device=device,
        verbose=False,
        max_det=cfg.max_det,
    )
    h, w = frame.shape[:2]

    if cfg.mode == "full":
        boxes, scores = extract_boxes(model.predict(frame, **predict_args)[0])
    elif cfg.mode == "tiled":
        bounds = tile_bounds(w, h, cfg.tile_size, cfg.overlap)
        all_boxes: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        batch = max(1, int(cfg.tile_batch))
        for i in range(0, len(bounds), batch):
            group = bounds[i : i + batch]
            images = [frame[y1:y2, x1:x2].copy() for x1, y1, x2, y2 in group]
            results = model.predict(images, **predict_args)
            for result, (x, y, _, _) in zip(results, group):
                b, s = extract_boxes(result, (x, y))
                if len(b):
                    all_boxes.append(b)
                    all_scores.append(s)
        boxes = np.concatenate(all_boxes, axis=0) if all_boxes else np.empty((0, 4), dtype=np.float32)
        scores = np.concatenate(all_scores, axis=0) if all_scores else np.empty(0, dtype=np.float32)
    else:
        raise ValueError(f"Unknown detector mode: {cfg.mode!r}")

    boxes, scores = filter_boxes(
        boxes,
        scores,
        width=w,
        height=h,
        min_box_px=cfg.min_box_px,
        max_box_area_frac=cfg.max_box_area_frac,
    )

    if cfg.mode == "tiled" and len(boxes) > 0:
        keep = nms_xyxy(boxes, scores, iou_threshold=cfg.nms_iou, ios_threshold=cfg.nms_ios)
        boxes, scores = boxes[keep], scores[keep]

    return boxes, scores


def pairwise_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute (M, N) pairwise IoU matrix between two sets of [x1, y1, x2, y2] boxes."""
    a = np.asarray(boxes_a, dtype=np.float32)
    b = np.asarray(boxes_b, dtype=np.float32)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)

    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.maximum(0.0, rb - lt), axis=2)

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def compute_detection_metrics(
    pred_boxes: np.ndarray | Sequence[Sequence[float]],
    pred_scores: np.ndarray | Sequence[float],
    gt_boxes: np.ndarray | Sequence[Sequence[float]],
    iou_threshold: float = 0.50,
) -> dict[str, float | int]:
    """Greedy confidence-ordered IoU matching for precision, recall, F1, and count error."""
    p_boxes = np.asarray(pred_boxes, dtype=np.float32).reshape(-1, 4)
    p_scores = np.asarray(pred_scores, dtype=np.float32).reshape(-1)
    g_boxes = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4)

    n_pred = len(p_boxes)
    n_gt = len(g_boxes)
    if n_pred == 0 or n_gt == 0:
        tp = 0
        fp = n_pred
        fn = n_gt
        precision = 1.0 if (n_pred == 0 and n_gt == 0) else 0.0
        recall = 1.0 if (n_pred == 0 and n_gt == 0) else 0.0
        f1 = 1.0 if (n_pred == 0 and n_gt == 0) else 0.0
        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "count_error": abs(n_pred - n_gt),
        }

    order = np.argsort(-p_scores, kind="stable")
    iou_matrix = pairwise_iou(p_boxes[order], g_boxes)
    matched_gt: set[int] = set()
    tp = 0
    for row in range(n_pred):
        best_gt = -1
        best_iou = iou_threshold
        for col in range(n_gt):
            if col in matched_gt:
                continue
            val = float(iou_matrix[row, col])
            if val >= best_iou:
                best_iou = val
                best_gt = col
        if best_gt >= 0:
            matched_gt.add(best_gt)
            tp += 1

    fp = n_pred - tp
    fn = n_gt - tp
    precision = tp / n_pred if n_pred > 0 else 0.0
    recall = tp / n_gt if n_gt > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "count_error": int(abs(n_pred - n_gt)),
    }
