# Traffic Monitoring

Run the [unified application](README.md) and open [/monitoring](http://localhost:5173/monitoring).
Use one Uvicorn process. Playback uses browser H.264 support and HTTP range requests. The
registry lists seven usable recordings and one empty entry. It identifies video sources only.
The player opens Road_01 near frame 1170 for a short traffic example. Use the time buttons
to replay either original window or seek with the player. Selecting another window shows
its aggregate observations. No indicator in this workspace measures live traffic.

## Isolated setup

The existing Windows Python 3.12.10 environment supplies the frozen packages including
PyTorch 2.11.0+cu128. The worker adds packages from `backend/.vision` only within its
own interpreter. The API and forecasting stack do not import that overlay. TorchVision
0.26.0+cu128 matches this Torch build. Processing uses CPU with a two-thread Torch limit.
No unrequested auto-installation or runtime checkpoint download is needed.

On a fresh restoration with the original forecasting and backend requirements installed,
run these commands from the repository root. The dry run must preserve all original pins.
Use the target install only for a new empty overlay. The lock file lists additional wheels
from the tested environment and does not replace the forecasting requirements.

```powershell
.\.venv\Scripts\python.exe -B -m pip install --dry-run --only-binary=:all: -c requirements-forecasting.txt -r requirements-vision.txt
.\.venv\Scripts\python.exe -B -m pip install --target backend/.vision --no-deps --only-binary=:all: -r requirements-vision.txt
.\.venv\Scripts\python.exe -B -m pip check
New-Item -ItemType Directory -Force models/vision | Out-Null
if (!(Test-Path models/vision/yolo11n.pt)) {
  curl.exe -fLsS https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt -o models/vision/yolo11n.pt
}
Get-FileHash models/vision/yolo11n.pt -Algorithm SHA256
```

The required [Ultralytics YOLO11n asset](https://github.com/ultralytics/assets/releases/tag/v8.4.0)
has SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`.
The worker verifies the file before loading. Restore the original source scripts,
`data/videos`, `outputs/camera_registry.csv`, `outputs/final_traffic_feature_table.csv` and
`outputs/camera_motion_diagnostics.csv`. Keep video and model use within their applicable
permissions. The overlay, model weights and job directories are excluded from Git.

## API and job lifecycle

| Method | Path under /api/vision | Result |
| --- | --- | --- |
| GET | `/sources` | Registry metadata including invalid or missing sources |
| GET | `/sources/{camera_id}/video` | Registered MP4, with range support |
| GET | `/sources/{camera_id}/observations` | Saved camera.v1 windows, empty when none exist |
| POST | `/jobs` | 202 with a new job ID |
| GET | `/jobs` | Active job plus up to 12 recent final records |
| GET | `/jobs/{id}` | State, processed frames, error and completed observation |
| GET | `/jobs/{id}/files/{kind}` | `annotated` MP4, `features` per-frame CSV or `report` summary JSON |

```json
{"camera_id":"Road_01","start_frame":1170,"frame_count":150,"roi":null}
```

Frames are zero-based and contiguous. Road_01 lists 2,652 frames, but a sequential decode
of the registered file produced 2,647. This also equals the two archived frame counts.
New jobs stop at this verified limit. The other six files matched the registry. Invalid
clips receive 422. For a rectangular region use integer percentages measured from the
top left, for example `{"left":5,"top":10,"right":95,"bottom":95}`. Bounds must lie
in 0–100 and the width and height must each span at least 5%. The dashed outline previews
a new job only. Existing results always retain their original regions.

One isolated subprocess runs at a time. An overlapping submission gets 409. Each job has
a private working directory under `outputs/vision_jobs/<id>/`, an input manifest, worker
log and progress counter. Tracking updates every five frames. Reporting includes encoding
verification and aggregation. Jobs time out after 30 minutes and are capped at 3,000 frames
or the available clip length. Failed jobs expose a message and no media downloads.
Look at the local worker log for the full exception. Completed files persist across restarts.
This is a local research service without authentication, a durable task queue, automatic
storage cleanup or OS-level sandboxing. Do not expose it publicly. Interrupting the
server can leave incomplete directories. The API accepts registered IDs only, no client
file paths, video uploads or remote streams.

## Measurement semantics

The typed [CameraObservation](app/vision.py) interface is shared by archive and worker
responses. Each `camera.v1` record identifies the camera ID, filename, provenance, video
clock, window in seconds and analyzed frame count. The report includes the job ROI,
frame range, FPS, model hash and empirical classification thresholds. A job covers its
selected clip as one window. Original aggregates retain their exact source boundaries.

- Recorded mode reads Member 1's final feature table for matching IDs and filenames.
  Road_01 has two windows with 56 and 57 crossings. The other videos have no saved
  feature table rows. Missing results are never substituted with Road_01 measurements.
- The standalone detection scripts run at import and have fixed output paths. The
  isolated worker adapts their YOLO11n and persistent ByteTrack loop at confidence 0.25.
  Counts use tracked cars, motorcycles, buses and trucks whose box centres are inside
  the region. The mean and peak are vehicles per frame. Class totals sum upward and
  downward crossings, one per track, based on the box bottom crossing the horizontal
  line. The default Road_01 line is y=450. Other regions use the vertical midpoint.
  Tracker fragmentation and clip boundaries can affect counts.
- Road_01 uses the combined outer boundary of Member 1's two road polygons. Other
  sources default to the full image. Occupancy estimates the fraction of region pixels
  covered by the union of included bounding boxes. These are image proxies.
- The worker calls Member 1's speed estimator over roughly one-second bottom-centre
  displacements. Only the verified Road_01 recording uses its saved motion compensation.
  Other sources use raw displacement. Units are **pixels per second**, dependent on
  scene geometry, resolution and perspective. There is no conversion to mph or km/h.
- The original lane-aware duplicate filtering and queue estimator apply only to the
  registered Road_01 road view with usable speed records. A null queue indicates no
  applicable estimate. Zero queue observations means the heuristic detected no qualifying
  group. Lengths are in image pixels. Queue samples can repeat across seconds.
- The original classifier runs from a private copy so its hard-coded output stays local.
  It smooths occupancy over 30 frames and uses the clip's empirical terciles. A short clip
  can yield equal class counts. Ties are displayed explicitly. These retrospective
  indicators use the full clip and are unsuitable as causal features at earlier times.
  Original saved values and new jobs can differ due to tracking, clip length, region,
  rounding, decoding and software versions.

## Prerequisites for future forecasting integration

The camera contract carries **no METR-LA sensor assignment**. No camera observation is
sent to FrozenStack, placement or warning inference. Compatible fusion would require
verified physical co-location and direction or lane correspondence, aligned absolute
timestamps, timezone and latency checks, camera calibration and scene-specific speed and
queue validation. Aggregate only observations available by each five-minute origin,
retain explicit missingness, validate feature definitions and units, and obtain paired
supervised data for independent training and evaluation of an appropriate model.
The frozen speed model accepts mph histories and masks only. Similar camera names,
playback offsets or a simulated candidate location do not establish correspondence.

## Verification

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q -s -p no:cacheprovider backend/tests
npm.cmd --prefix frontend run build
Push-Location frontend
try { node verify-api.mjs --capture-replay --process-video } finally { Pop-Location }
```

The backend integration tests create separate Road_01 and Road_03 jobs when the
worker and weights are restored. The optional browser processing check runs Road_02,
checks annotated playback and downloads all three files. These leave isolated local
job records. The original member outputs remain read-only.
