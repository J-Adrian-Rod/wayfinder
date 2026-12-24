"""Command-line entry point for running WAYFINDER Phase 1 comparisons and tracking."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from wayfinder.analytics import (
    compute_activity_grid,
    export_phase1_bundle,
    plot_activity_heatmap,
    plot_detections,
    plot_occupancy_and_trajectories,
    plot_track_diagnostics,
    summarize_phase1,
)
from wayfinder.detection import DEFAULT_EXPERIMENTS, detect_frame
from wayfinder.tracking import (
    TrackingConfig,
    compute_track_diagnostics,
    generate_synthetic_tracks,
    probe_video,
    read_frame_at,
    track_video,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="WAYFINDER Phase 1 — Aerial Pedestrian Detection & Tracking")
    parser.add_argument("--video", type=str, default="", help="Path to input video file (.mp4/.mov/.avi/.mkv)")
    parser.add_argument("--synthetic", action="store_true", help="Run synthetic analytics pipeline without video")
    parser.add_argument("--compare", action="store_true", help="Run detector comparison on --preview-time frame")
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=["baseline", "high_res", "tiled_960_n"],
        choices=sorted(DEFAULT_EXPERIMENTS.keys()),
        help="Detector experiments to compare",
    )
    parser.add_argument("--preview-time", type=float, default=0.0, help="Timestamp (s) for detector comparison")
    parser.add_argument("--track", action="store_true", help="Run ByteTrack over the clip")
    parser.add_argument(
        "--selected",
        type=str,
        default="tiled_960_n",
        choices=sorted(DEFAULT_EXPERIMENTS.keys()),
        help="Detector config to use for tracking",
    )
    parser.add_argument("--max-seconds", type=float, default=5.0, help="Seconds of source video to track")
    parser.add_argument("--frame-stride", type=int, default=3, help="Sample 1 out of every N source frames")
    parser.add_argument("--anchor", choices=["center", "bottom_center"], default="center", help="Track point anchor")
    parser.add_argument("--render-video", action="store_true", help="Save annotated tracking MP4")
    parser.add_argument("--output-dir", type=str, default="outputs/phase1_run", help="Directory for CSVs and figures")
    parser.add_argument("--device", type=str, default="auto", help="Inference device: auto, cpu, or 0")
    return parser.parse_args()


def resolve_device(device_arg: str) -> int | str:
    if device_arg != "auto":
        return int(device_arg) if device_arg.isdigit() else device_arg
    try:
        import torch

        return 0 if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    figs_dir = out_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        tracks, occupancy, meta = generate_synthetic_tracks()
        width, height, fps = meta["width"], meta["height"], meta["fps"]
        diag_df, diag_summary = compute_track_diagnostics(tracks, occupancy)
        summary = summarize_phase1(tracks, occupancy, width, height, label="Synthetic example")
        print(summary.to_string())
        print("\nTrack diagnostics:", diag_summary)

        heat, _, _ = compute_activity_grid(tracks, occupancy, width, height)
        plot_occupancy_and_trajectories(
            tracks, occupancy, width, height, label="Synthetic example", save_prefix=figs_dir / "synthetic", show=False
        )
        plot_activity_heatmap(heat, width, height, label="Synthetic example", save_path=figs_dir / "synthetic_heatmap.png", show=False)
        plot_track_diagnostics(diag_df, label="Synthetic example", save_path=figs_dir / "synthetic_diagnostics.png", show=False)

        archive = export_phase1_bundle(
            output_dir=out_dir,
            tracks=tracks,
            occupancy=occupancy,
            heat=heat,
            track_diagnostics=diag_df,
            metadata={
                "source": "Synthetic example",
                "fps": fps,
                "width_px": width,
                "height_px": height,
                "represented_seconds": float(occupancy["sample_seconds"].sum()),
                "processed_frames": len(occupancy),
                "frame_stride": 1,
                "anchor": None,
                "detector_experiment": None,
            },
        )
        print(f"\nExported bundle: {archive}")
        return

    if not args.video:
        raise SystemExit("Provide --video <path> or pass --synthetic.")

    device = resolve_device(args.device)
    info = probe_video(args.video)
    print(f"Video: {info.path.name} | {info.width}x{info.height} | {info.fps:.2f} FPS | duration={info.duration_s}s")
    print(f"Device: {device}")

    model_cache: dict = {}
    comparison = pd.DataFrame()

    if args.compare:
        frame = read_frame_at(info.path, args.preview_time, fps=info.fps)
        rows = []
        for name in args.experiments:
            cfg = DEFAULT_EXPERIMENTS[name]
            print(f"Comparing experiment: {name} ({cfg.mode}, {cfg.weights}, imgsz={cfg.imgsz})")
            t0 = time.perf_counter()
            boxes, scores = detect_frame(frame, cfg, device=device, model_cache=model_cache)
            elapsed = time.perf_counter() - t0
            rows.append(
                {
                    "experiment": name,
                    "mode": cfg.mode,
                    "weights": cfg.weights,
                    "imgsz": cfg.imgsz,
                    "conf": cfg.conf,
                    "detected_count": len(boxes),
                    "mean_confidence": round(float(scores.mean()), 3) if len(scores) else np.nan,
                    "wall_seconds": round(elapsed, 2),
                }
            )
            plot_detections(
                frame,
                boxes,
                scores,
                name=name,
                show_source=True,
                draw_tiles=True,
                cfg=cfg,
                save_path=figs_dir / f"compare_{name}.png",
                show=False,
            )
        comparison = pd.DataFrame(rows)
        comparison.to_csv(out_dir / "detection_comparison.csv", index=False)
        print("\nDetection comparison:")
        print(comparison.to_string(index=False))

    if args.track:
        cfg = DEFAULT_EXPERIMENTS[args.selected]
        t_cfg = TrackingConfig(
            max_seconds=args.max_seconds,
            frame_stride=args.frame_stride,
            anchor=args.anchor,
        )
        annotated_path = (out_dir / f"annotated_{args.selected}.mp4") if args.render_video else None
        result = track_video(
            video_path=info.path,
            detector_cfg=cfg,
            tracking_cfg=t_cfg,
            device=device,
            model_cache=model_cache,
            experiment_name=args.selected,
            annotated_video_path=annotated_path,
            progress_callback=lambda t_s, wall, n: print(f"  {t_s:.1f}s processed ({n} sampled frames) | {wall:.1f}s wall"),
        )
        summary = summarize_phase1(result.tracks, result.occupancy, info.width, info.height)
        print("\nPhase 1 summary:")
        print(summary.to_string())
        print("\nTrack diagnostics:", result.diagnostics_summary)

        import cv2

        bg_bgr = read_frame_at(info.path, 0.0, fps=info.fps)
        bg_rgb = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB)
        heat, _, _ = compute_activity_grid(result.tracks, result.occupancy, info.width, info.height)
        plot_occupancy_and_trajectories(
            result.tracks,
            result.occupancy,
            info.width,
            info.height,
            background_rgb=bg_rgb,
            save_prefix=figs_dir / "phase1",
            show=False,
        )
        plot_activity_heatmap(
            heat,
            info.width,
            info.height,
            background_rgb=bg_rgb,
            save_path=figs_dir / "phase1_heatmap.png",
            show=False,
        )
        plot_track_diagnostics(result.track_diagnostics, save_path=figs_dir / "phase1_diagnostics.png", show=False)

        archive = export_phase1_bundle(
            output_dir=out_dir,
            tracks=result.tracks,
            occupancy=result.occupancy,
            heat=heat,
            comparison=comparison,
            track_diagnostics=result.track_diagnostics,
            metadata={
                "source": "Observed video",
                "fps": info.fps,
                "width_px": info.width,
                "height_px": info.height,
                "represented_seconds": float(result.occupancy["sample_seconds"].sum()),
                "processed_frames": len(result.occupancy),
                "frame_stride": args.frame_stride,
                "anchor": args.anchor,
                "detector_experiment": args.selected,
                "detector_config": cfg.to_dict(),
                "track_activation_threshold": t_cfg.track_activation_threshold,
                "lost_track_seconds": t_cfg.lost_track_seconds,
            },
        )
        print(f"\nExported bundle: {archive}")
        if result.annotated_video_path:
            print(f"Annotated video: {result.annotated_video_path}")


if __name__ == "__main__":
    main()
