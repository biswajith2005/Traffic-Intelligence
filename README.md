# Traffic Intelligence

**Traffic forecasting, early warnings and camera placement under limited sensor coverage**

![Python 3.12.10](docs/assets/readme/python.svg)
![PyTorch 2.11](docs/assets/readme/torch.svg)
![FastAPI](docs/assets/readme/api.svg)
![React and TypeScript](docs/assets/readme/ui.svg)

[Explore the app](#application-preview) · [See the results](#research-findings) · [Run locally](#quick-start) · [Read the guides](#documentation) · [Meet the team](#team)

**How much warning can a traffic operator get when only some roads are visible?**
Installing and maintaining a camera at every location is expensive, and even an installed camera can fail.
Traffic Intelligence lets you choose a budget, remove observations and see what changes in the next 30 minutes of predicted traffic.

![Traffic Intelligence overview showing the Los Angeles sensor map, validation replay time, network coverage, mean speed and predicted congestion](docs/assets/readme/screenshots/dashboard.png)

*Historical replay at 08:05 on 23 May 2012. The map uses genuine METR-LA locations. The video panel shows a separate recording.*

## What the application does

Researchers can compare placement strategies, reviewers can trace an alert back to a sensor, and developers can reproduce a prediction through the API.
The application brings three workflows into one local workspace.

| Start with | What you can do | What you get |
| --- | --- | --- |
| Recorded traffic footage | Select a clip and region, detect vehicles and track crossings | Annotated video, class counts, image-plane speed, occupancy and queue estimates |
| Historical speeds at 207 locations | Replay a timestamp, inspect a sensor and forecast six five-minute steps | Speeds in mph, severity, conditional recovery time, onset risk and warning decisions |
| A simulated budget and failure schedule | Compare greedy, random and spatially uniform selections under matching conditions | Cost breakdowns, coverage, forecast errors, detection rates and downloadable reports |

> [!IMPORTANT]
> This is a research prototype. Historical replay and recorded video have separate clocks and locations.
> Video motion is measured in pixels per second. The forecasting models use METR-LA speeds in miles per hour.
> Camera candidates and costs are simulated. The study has no validated video-to-sensor fusion or live CCTV connection.

## Application preview

| [Traffic Monitoring](docs/USER_GUIDE.md#traffic-monitoring) | [Traffic Forecasting](docs/USER_GUIDE.md#traffic-forecasting) |
| --- | --- |
| [![Tracked vehicles on an annotated recording](docs/assets/readme/screenshots/annotated.png)](docs/assets/readme/screenshots/annotated.png) | [![Selected sensor and six forecast steps](docs/assets/readme/screenshots/forecasting.png)](docs/assets/readme/screenshots/forecasting.png) |
| Review crossings and motion inside the selected region. | Inspect one location from five to thirty minutes ahead. |
| **[Camera Placement](docs/USER_GUIDE.md#camera-placement)** | **[Robustness Lab](docs/USER_GUIDE.md#robustness-lab)** |
| [![Budget control beside a map of selected locations](docs/assets/readme/screenshots/placement.png)](docs/assets/readme/screenshots/placement.png) | [![Validation experiment with intact and failed placements](docs/assets/readme/screenshots/robustness.png)](docs/assets/readme/screenshots/robustness.png) |
| Compare which sites each budget can cover. | Replay a failure schedule and measure the consequences. |

**Try this sequence** in the [eight-page guide](docs/USER_GUIDE.md).
Choose a location, inspect the warning decision, apply a 5,200-unit plan, then remove half of its selected inputs.
Compare the forecast and the evidence available to the model at the same time.

The Early Warning Centre distinguishes new onset from an already severe state.
Research Analytics displays saved validation comparisons.
System Information shows which local services and artifacts are ready.
Forecasts and experiments can be exported as CSV or JSON.

## Architecture

```mermaid
flowchart TD
    UI["React workspace and geographic map"] <-->|HTTP| API["FastAPI"]
    V["Registered footage"] --> CV["YOLO11n and ByteTrack worker"]
    CV -->|Video and observations| API
    API -->|Clip and region| CV
    T["Training importance and sensor catalog"] --> P["Placement and failure schedules"]
    API -->|Budget and scenario| P
    P -->|Availability| F["Frozen forecasting stack"]
    R["Validation replay"] -->|History and observations| F
    R --> API
    F -->|Speed, severity, risk, duration and warnings| API
    F --> L["Validation robustness jobs"]
    L --> API
    S["Saved validation summaries"] --> UI
    E["Separate offline evaluation"] --> H["Published held-out reports"]
```

The server loads verified forecasting models once and serializes inference.
The browser shares the selected sensor, time, horizon and simulation across pages.
A separate process runs video analysis. Only the offline research workflow produced the held-out tables below.

[Follow the data through the application](docs/ARCHITECTURE.md) · [Explore the HTTP contracts](docs/API.md)

### Technology

| Responsibility | Implementation |
| --- | --- |
| Interface | React, TypeScript, Vite, React Router, Tailwind CSS, Framer Motion, Lucide |
| Geography and plots | MapLibre GL JS, OpenFreeMap, custom SVG charts |
| Application service | Python 3.12, FastAPI, Pydantic, Uvicorn |
| Learning and inference | PyTorch, XGBoost, scikit-learn, NumPy |
| Data preparation and analysis | PyTables, pandas, SciPy, Matplotlib |
| Video | Ultralytics YOLO11n, ByteTrack, OpenCV, FFmpeg |
| Verification | pytest, browser checks, SHA-256 manifests and completion records |

## Research findings

The [completed held-out study](docs/RESULTS.md) covered **230 conditions** across **207 sites** and **six forecast horizons**.
The runner identified 151 distinct schedules, reused exactly matching predictions 79 times and recorded 270 paired comparisons.

### Sensor availability changes the ranking

Mean absolute error (MAE) is the average size of a speed prediction error. Lower is better.
High recall measures the fraction of genuinely severe targets identified. Higher is better.

| Model | Full network MAE | Hidden-site MAE at 50% loss | Hidden-site High recall at 50% loss |
| --- | ---: | ---: | ---: |
| Historical Average | 4.1913 mph | 4.27 mph | 43.9% |
| XGBoost | 3.2217 mph | 8.79 mph | 0.0% |
| GRU | 2.9512 mph | 6.27 mph | 1.5% |
| Original masked attention | **2.8582 mph** | 5.41 mph | 13.6% |
| Dropout-trained masked attention | 2.8759 mph | **3.75 mph** | **62.8%** |

The original attention model led when all sites were enabled.
Training with whole sensors hidden cost about 0.018 mph there, but reduced hidden-site error by **1.67 mph** on average across five half-network masks.

![Mean absolute speed errors across outage levels for visible sites on the left and hidden sites on the right](docs/assets/readme/results/coverage.png)

### Coverage, warnings and recovery

- **Budget.** At 5,200 simulated units, greedy placement captured 56.9% of training congestion weight.
  Uniform placement had lower network MAE (3.553 versus 3.763 mph), while greedy detected more episodes (84.0% versus 80.8%).
- **Warnings.** At full configured coverage the frozen rule detected 95.2% of evaluable episodes.
  Median advance notice was ten minutes. Window precision was only 46.1%.
  The XGBoost control detected more unique episodes (96.2%).
- **Duration.** Mean absolute error was 46.63 minutes on completed recoveries.
  For events with more than an hour remaining it rose to 68.34 minutes.

![Speed error and episode detection across simulated budgets for three placement methods](docs/assets/readme/results/budget.png)

These are results on one held-out period of the same sensor network.
They do not establish financial savings or performance in another city.

[Read the results and limitations](docs/RESULTS.md) · [Inspect the published evidence](reports/final_evaluation/) · [Review the methods](docs/METHODOLOGY.md)

## Quick start

Use Windows PowerShell. The reference environment uses 64-bit Python 3.12.10 and Node.js 22.22.3 with npm 10.9.8.

> [!IMPORTANT]
> **A clone alone cannot run forecasting.** Obtain the verified team handover or corresponding backup.
> Restore 24 files in `models/forecasting/` plus `train.npz`, `validation.npz`, `free_flow.npz` and `sequences/scaler.npz` under `data/metr_la/processed/`.
> New video jobs also require the isolated vision packages and `models/vision/yolo11n.pt`.
> Reading the reports and screenshots needs none of these files.

### 1. Get an exact checkout

From a parent directory, start a **fresh clone**. The frozen files use mixed line endings.
The next block applies repository-local rules before the first checkout.

```powershell
git clone --no-checkout --config core.autocrlf=false https://github.com/biswajith2005/Traffic-Intelligence.git
Set-Location Traffic-Intelligence
```

**Fresh, empty clone only** — skip this block for an existing working tree.

```powershell
@'
outputs/forecasting/**/*.csv text eol=crlf
outputs/forecasting/**/*.json text eol=crlf
src/camera_network.py text eol=crlf
src/camera_failure_simulation.py text eol=crlf
src/optimize_camera_placement.py text eol=crlf
reports/final_evaluation/seed_summary.csv text eol=crlf
'@ | Set-Content .git\info\attributes -Encoding ascii
git restore --source=HEAD --staged --worktree -- .
git status --short
```

### 2. Prepare the local runtime

From the project root, follow the [verified artifact restoration steps](docs/SETUP.md#restore-the-forecasting-files).
The demonstration uses processed training and validation files. No raw or held-out data is required.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-forecasting.txt -r requirements-backend.txt
.\.venv\Scripts\python.exe -m pip check
npm.cmd --prefix frontend ci --include=optional
.\.venv\Scripts\python.exe -B -m src.forecasting.verify_freeze
```

For new video processing follow [the isolated worker setup](docs/SETUP.md#enable-video-processing).
The [full installation guide](docs/SETUP.md) covers prerequisites, verification and restarting.

### 3. Start the two services

Terminal 1, from the project root

```powershell
.\.venv\Scripts\python.exe -B -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Terminal 2, from the same root

```powershell
npm.cmd --prefix frontend run dev
```

Open [the application](http://localhost:5173/), [health check](http://127.0.0.1:8000/api/health) or [interactive API](http://127.0.0.1:8000/docs).
Use **Ctrl+C** in each terminal to stop. [Troubleshoot startup](docs/TROUBLESHOOTING.md).

## Repository structure

```text
backend/                    FastAPI, service adapters and integration tests
configs/                    Model freeze, protocol and release manifests
data/                       Sensor metadata, recordings and local processed inputs
docs/                       Guides, historical notes and illustrated evidence
frontend/                   React workspace and browser verification
models/                     Locally restored predictors and video weights
outputs/                    Recorded analytics, development reports and local jobs
reports/final_evaluation/   Published held-out summaries and completion evidence
src/                        Video, placement and failure algorithms
  forecasting/              Preprocessing, model definitions and frozen inference
tests/                      Research and implementation checks
tools/                      Verification and offline evaluation utilities
```

## Documentation

| Guide | Start here to… |
| --- | --- |
| [Setup](docs/SETUP.md) | Restore the minimal application on Windows and verify dependencies |
| [User guide](docs/USER_GUIDE.md) | Walk through all eight pages, read the map and interpret an alert |
| [Demonstration](docs/DEMONSTRATION.md) | Present a 12-minute review with a fallback plan |
| [Architecture](docs/ARCHITECTURE.md) | Follow state, requests, masks, workers and exports |
| [Methodology](docs/METHODOLOGY.md) | Understand training, targets, algorithms and metrics |
| [Research results](docs/RESULTS.md) | Compare models, budgets, outages and failure cases |
| [API reference](docs/API.md) | Call the backend from PowerShell |
| [Troubleshooting](docs/TROUBLESHOOTING.md) | Diagnose startup, artifact, browser and processing problems |
| [Project journey](docs/PROJECT_JOURNEY.md) | Trace the three original contributions through integration and evaluation |

<details>
<summary>Engineering records and earlier research</summary>

These documents describe specific development stages. Use the guides above for the integrated application.

| Area | Primary records |
| --- | --- |
| Application | [Backend](backend/README.md) · [Vision worker](backend/vision.md) · [Workspace](frontend/WORKSPACE.md) · [Design system](frontend/DESIGN_SYSTEM.md) · [Network map](frontend/NETWORK_MAP.md) |
| Video and forecasting | [Video handover](docs/member1_video_processing_handover.md) · [Forecasting log](docs/forecasting.md) · [Model freeze](docs/forecasting_model_freeze.md) · [Forecasting handover](docs/member3_forecasting_handover.md) |
| Placement | [Original network](docs/member3_phase1_camera_network.md) · [Budget algorithm](docs/member3_phase2_camera_placement.md) · [Robustness](docs/member3_phase3_robustness.md) · [Integration notes](docs/member3_member2_integration.md) |
| Research history | [Earlier corridor and validation report](docs/FINAL_PROJECT_REPORT.md) · [Final protocol](docs/phase8a_evaluation_protocol.md) · [Offline runner](docs/phase8b_runner.md) · [Release record](docs/phase8b_release.md) |

</details>

## Verification and reproducibility

The project recorded ten application acceptance checks covering the integrated workflow.
The [project journey](docs/PROJECT_JOURNEY.md) distinguishes that evidence from research evaluation.
For a restored working copy, these root commands check the frozen inventory and frontend build.

```powershell
.\.venv\Scripts\python.exe -B -m tools.verify_phase8a
npm.cmd --prefix frontend run build
```

The [freeze manifest](configs/forecasting/model_freeze.json) identifies 234 files.
Use the [setup checks](docs/SETUP.md#verify-the-installation) for safe application testing.
The held-out evaluation is complete. Its [completion record](reports/final_evaluation/complete.json) and [seal](reports/final_evaluation/complete.seal) allow report inspection without repeating the run.

## Limitations and future work

- Missing measurements can obscure both onset and recovery. During a complete network outage only the historical speed reference and derived severity remain.
- Warning precision, long-duration errors and calibration at hidden sites need further study before operational use.
- Real deployments would require calibrated camera geometry, verified location and time alignment, measured costs, cross-city validation and operational safeguards.

## Team

| Contributor | Responsibility |
| --- | --- |
| Mourya Eswar · Member 1 | Original vehicle detection, tracking, video regions, crossings and recorded traffic features |
| Bathula Biswajith Yadav · Member 2 | Forecasting models, severity, duration, probability, warnings and missing-sensor improvements. Frontend and UX, backend integration of all three contributions, application verification and final evaluation |
| Venkata Darshini · Member 3 | Original camera network, budget placement, failure simulation and robustness experiments |

[Contribution history and integration milestones](docs/PROJECT_JOURNEY.md)

## Acknowledgements and license

The research uses METR-LA via [DCRNN](https://github.com/liyaguang/DCRNN), Python, OpenCV and [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO11n with ByteTrack.
Map imagery uses [OpenFreeMap](https://openfreemap.org/), [OpenMapTiles](https://openmaptiles.org/) and [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).
See the bundled [MapLibre](frontend/public/MapLibre-LICENSE.txt), [Manrope](frontend/public/Manrope-LICENSE.txt) and [IBM Plex Mono](frontend/public/IBMPlexMono-LICENSE.txt) notices.

No repository-wide license is declared. Check with the contributors before redistribution. Third-party code, recordings, models and datasets have their own terms.
