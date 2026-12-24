# WAYFINDER — Intelligent Guest Flow Analytics

An end-to-end computer vision, spatial analytics, forecasting, and operational simulation prototype for analyzing pedestrian movement in physical environments (attractions, concourses, queues, and plazas).

> **Portfolio context:** Designed by Adrian Rodriguez to bridge computer vision, spatial data science, and operational decision-support across attraction/venue design and mobility analytics. Research/portfolio prototype—not a safety-rated crowd management system.

---

## Launch Directly in Google Colab (T4 GPU)

| Notebook | Purpose | Launch |
|---|---|---|
| **Phase 1 v3 — Aerial Detection & Tracking** | Compare full-frame vs. overlapping tiled YOLO11 (`IoU + IoS` global NMS), run single-tracker ByteTrack, render annotated tracking MP4, inspect fragmentation/jump diagnostics | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/J-Adrian-Rod/wayfinder/blob/main/notebooks/WAYFINDER_Phase_1_v3_Aerial_Tracking.ipynb) |
| **Phase 2 — Spatial Analytics & Bottlenecks** | Polygon zones, directed gap-safe screenlines, 4-point homography floor-plane calibration, left/right-censored dwell + Kaplan-Meier medians, Fruin LOS & candidate congestion index | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/J-Adrian-Rod/wayfinder/blob/main/notebooks/WAYFINDER_Phase_2_Spatial_Analytics.ipynb) |
| **Phase 3 — Route Discovery & O–D Flow** | Arc-length trajectory resampling, DBSCAN route clustering, subsample ARI stability evaluation, behavioral profiling, and Origin–Destination (O–D) flow matrices | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/J-Adrian-Rod/wayfinder/blob/main/notebooks/WAYFINDER_Phase_3_Route_Discovery.ipynb) |
| **Phase 4 — Congestion Forecasting** | Leak-free lag/rolling/cross-zone features, strict chronological splits, Ridge/RF/GB vs. Persistence baselines, persistence skill %, and 90% prediction intervals | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/J-Adrian-Rod/wayfinder/blob/main/notebooks/WAYFINDER_Phase_4_Congestion_Forecasting.ipynb) |

**Colab + Google Drive workflow:** All notebooks automatically mount Google Drive when run in Colab, auto-locate `/content/drive/MyDrive/people_walking.mp4` and exported Phase 1/2 bundles, and persist outputs to `/content/drive/MyDrive/WAYFINDER/outputs/`.

---

## Architecture & Roadmap

```text
Prerecorded Video -> YOLO11s (Tiled + Global IoU/IoS NMS) -> Global ByteTrack
  -> Structured Track & Occupancy Tables -> Phase 2 Spatial Zones, Homography, Fruin LOS & Censored Dwell
  -> Phase 3 Route Clustering & O-D Matrix -> Phase 4 Chronological Occupancy Forecasting
  -> Phase 5 Operational Simulation -> Phase 6 Interactive Dashboard
```

| Phase | Scope | Status |
|---|---|---|
| **Phase 1** | Aerial detection experiments, global ByteTrack, annotated MP4, continuity diagnostics | Validated on 4K Santa Monica Pier footage |
| **Phase 2** | Polygon zones, boundary crossings, 4-point homography calibration, Fruin LOS, Kaplan-Meier dwell, bottleneck scoring | Validated on real tracks (`1.31 m/s` crosswalk vs. `0.30 m/s` NW queue) |
| **Phase 3** | Trajectory clustering (DBSCAN), subsample ARI stability, behavioral profiling & O–D flow matrices | Validated on real tracks (`5` clusters, `ARI 0.97`) |
| **Phase 4** | Time-series zone occupancy forecasting vs. persistence & rolling baselines, uncertainty bands | Built & benchmarked (ready for multi-minute clips) |
| **Phase 5** | Agent-based / queue layout simulation & sensitivity analysis | Planned |
| **Phase 6** | Interactive decision-support dashboard (Streamlit / Plotly) | Planned |

---

## Repository Structure

```text
wayfinder/
├── docs/
│   └── WAYFINDER_Project_Outline.md
├── notebooks/
│   ├── WAYFINDER_Phase_1_v2_Aerial_Tracking.ipynb    # Preserved v2 baseline
│   ├── WAYFINDER_Phase_1_v3_Aerial_Tracking.ipynb    # Upgraded Colab + Drive + local notebook
│   ├── WAYFINDER_Phase_2_Spatial_Analytics.ipynb     # Calibrated spatial analytics & bottlenecks
│   ├── WAYFINDER_Phase_3_Route_Discovery.ipynb       # Route clustering, stability & O-D flow
│   └── WAYFINDER_Phase_4_Congestion_Forecasting.ipynb # Multi-horizon forecasting & baselines
├── src/wayfinder/
│   ├── detection.py      # Full-frame & tiled YOLO11, IoU+IoS NMS, box filtering, IoU metrics
│   ├── tracking.py       # Single global ByteTrack, annotated MP4 renderer, track diagnostics
│   ├── analytics.py      # Phase 1 quality summaries, street-overlaid heatmaps, ZIP export
│   ├── spatial.py        # Homography calibration, zones, screenlines, Fruin LOS, KM dwell, bottlenecks
│   ├── spatial_viz.py    # Phase 2 charts & ZIP bundle export
│   ├── routes.py         # Resampled DBSCAN route clustering, ARI stability, behaviors, O-D matrix
│   ├── routes_viz.py     # Route cluster arrow map, O-D matrix heatmap, eps sensitivity & ZIP export
│   ├── forecasting.py    # Leak-free lag/rolling/cross-zone features, chronological ML vs. baselines
│   ├── forecast_viz.py   # Forecast curves w/ 90% PI, horizon RMSE, persistence skill & feature plots
│   ├── cli.py            # Phase 1 CLI runner
│   ├── phase2_cli.py     # Phase 2 CLI runner
│   ├── phase3_cli.py     # Phase 3 CLI runner
│   └── phase4_cli.py     # Phase 4 CLI runner
├── tests/
│   ├── test_phase1.py
│   ├── test_phase2.py
│   ├── test_phase3.py
│   └── test_phase4.py
└── pyproject.toml
```

---

## Local Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# Run test suite (Phase 1 + Phase 2)
pytest -v

# Run Phase 1 synthetic smoke test
python -m wayfinder.cli --synthetic --output-dir outputs/synthetic_check

# Run Phase 2 on synthetic bottleneck concourse (with demo floor-plane calibration)
python -m wayfinder.phase2_cli --synthetic-plaza --calibrate-demo --output-dir outputs/phase2_demo

# Run Phase 2 on any exported Phase 1 ZIP or folder
python -m wayfinder.phase2_cli --phase1-input outputs/wayfinder_phase_1_v3_output.zip --output-dir outputs/phase2_real
```

---

## Privacy, Calibration & Ethics

- Raw video footage and individual-level trajectory CSVs are `.gitignore`d and kept private—only aggregated metrics and code are committed to GitHub.
- Temporary tracking IDs are video-local associations, not persistent identities; no facial recognition or biometric profiling is used.
- Speeds and spatial activity are explicitly labeled in pixel units (`px/s`, `person-seconds/bin`) unless planar floor-plane homography calibration is supplied and verified via reprojection RMSE.
