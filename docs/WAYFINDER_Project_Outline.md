# WAYFINDER
## Intelligent Guest Flow Analytics
**Adrian Rodriguez | Imagineering portfolio project | December 2026**

### Purpose
Build an end-to-end computer vision and data science prototype that translates prerecorded video into anonymous-in-purpose, temporary pedestrian movement observations and aggregate insights. Use these insights to understand circulation in built environments, identify candidate bottlenecks, and evaluate layout and operational scenarios. This is a portfolio research prototype, not a safety-rated crowd management system.

### Why it matters
Attractions, concourses, queues, retail areas and public plazas must accommodate people with different destinations, arrival times and walking behaviors. Aggregate attendance does not explain *where* congestion forms or *why*. WAYFINDER connects spatial evidence to operational questions such as where guests pause, where routes intersect, and how different configurations might affect circulation.

### Core objectives and success criteria
| Objective | Demonstration / success criterion |
|---|---|
| Detect pedestrians | Compare full-frame and overlapping tiled YOLO inference using identical real frames, manual counts, and labeled-box precision/recall where annotation permits. |
| Track movement | Produce consistent temporary IDs and pixel-coordinate trajectories across samples; validate with annotated track examples and inspect ID switches and fragmentation. |
| Quantify flow | Map zones and report observed occupancy, boundary crossings, dwell time and spatial person-seconds; perform geometry calibration before reporting physical density or m/s. |
| Identify candidate congestion | Combine persistent occupancy with slower movement, longer dwell, and reduced throughput; validate against annotated scenarios. |
| Learn common routes | Cluster paths or zone sequences, interpret common movement patterns, and quantify stability on separate videos. |
| Forecast occupancy | Train on multiple time-ordered clips; compare persistence and historical-average baselines with regression or time-series models using MAE, RMSE and error by zone/horizon. |
| Simulate layout alternatives | Calibrate a pedestrian/queue simulator to observed distributions, compare alternative layouts using repeated seeds, throughput, delay and uncertainty. |
| Communicate insights | Build an interactive dashboard with clearly labeled metrics, assumptions, data-quality indicators and scenario comparisons. |

### Architecture
Authorized prerecorded video -> detection (YOLO) -> tiled coordinates + global NMS -> ByteTrack -> track observation tables -> spatial feature engineering -> clustering/forecasting -> simulation and decision-support dashboard.

### Development roadmap
| Phase | Work | Deliverables / exit criterion |
|---|---|---|
| 1: Detection & tracking (current) | Tune confidence, model size and input resolution; compare full frame and tiles; globally merge detections; track through a short clip. | Reproducible Colab notebook, comparison plot, validation table, occupancy/trajectory/heatmap visualizations, output CSV ZIP. Complete when real-video detection and tracking are manually checked. |
| 2: Spatial analytics | Define polygons and boundary lines, transform pixels to floor plane if calibrated, count entries/exits, study dwell, speeds and bottlenecks. | Zone map, time-series metrics, candidate congestion map; explicit treatment of missing tracks and censored dwell. |
| 3: Route discovery | Build trajectory descriptors and zone sequences, compare interpretable clustering approaches, inspect cluster stability. | Route clusters, summary profiles and origin-destination estimates. |
| 4: Congestion forecasting | Collect multiple clips or longer sequences, build lag and rolling-window features, evaluate on chronological split; compare to persistence baseline. | Forecast notebook, MAE/RMSE by zone and forecast horizon, uncertainty and limitations. |
| 5: Operational simulation | Develop an agent-based or queue model and fit arrival/route/speed assumptions; experiment with entrances, path width, queue placement and demand. | Scenario comparisons with repeated runs, throughput and delay indicators, sensitivity analysis. |
| 6: Dashboard & portfolio | Combine aggregate maps, trends, model comparisons and simulator controls; document reproducible setup. | Streamlit or Plotly demo, GitHub README, architecture diagram, model evaluation and short demonstration video. |

### Suggested schedule (flexible, part-time)
- Week 1: Phase 1 and quality validation; this is the immediate priority.
- Week 2: Phase 2, zone metrics and calibration assumptions.
- Week 3: Phase 3, route analysis.
- Weeks 4–5: Phase 4, additional data collection and baseline/model comparison.
- Weeks 6–7: Phase 5, operational simulation.
- Week 8: Phase 6, dashboard, technical documentation and portfolio demo.
Adjust the schedule to real detection quality, available footage and your OMSA/work commitments.

### Technical stack
- Computer vision: Python, OpenCV, pretrained YOLO11, tiled inference, global NMS, ByteTrack (Supervision).
- Analytics: pandas, NumPy, SciPy, Matplotlib/Plotly.
- Machine learning: scikit-learn, DBSCAN or route-sequence clustering, regression or time-series forecasting; optional gradient boosting.
- Simulation: Python agent-based/queue modeling, Monte Carlo and sensitivity analysis.
- Delivery: Colab, Git/GitHub, Streamlit or equivalent.

### Data quality, privacy and limitations
Use authorized normal-speed, fixed-camera footage. Aerial video is challenging for generic person detectors; a 4K image resized to 640 can make people very small. Test several representative frames before tracking. A higher detection count can be false positives. Temporary IDs may fragment or swap and do not establish identities. Pixel-level person-seconds are not physical density. Camera calibration is required for metric speed and density. One brief clip is insufficient to train or evaluate credible forecasts or calibrate realistic simulations. Use aggregated public outputs, keep raw video and individual tracks private, and avoid biometric identification. Verify dataset and model licensing before publication or deployment.

### Portfolio narrative
WAYFINDER demonstrates end-to-end data science: computer vision, data engineering, exploratory and spatial analysis, model validation, predictive analytics, simulation, and operational storytelling. Its attraction-layout application is a natural complement to LUMEN (projection mapping) and Astra-9 (ride simulation), while its pedestrian and mobility analytics also relate to transportation and automotive domains.

### Immediate next action
Open Phase 1 v2 in Colab. Set USE_SYNTHETIC=False, select your existing MP4 or upload it again, run Sections 1–4, compare detection methods on the same frame, then pick the strongest validated configuration. Set READY_TO_TRACK=True only when detection is acceptable. Process five seconds first; export results before advancing to Phase 2.
