[← Traffic Intelligence](../README.md)

# HTTP API reference

Use one local backend on `http://127.0.0.1:8000`. The Vite proxy forwards `/api` to that server. The application exposes **19 operations on 18 paths**. Framework pages [Swagger UI](http://127.0.0.1:8000/docs), [ReDoc](http://127.0.0.1:8000/redoc) and [OpenAPI](http://127.0.0.1:8000/openapi.json) give the complete schema when running. Keep the development service local.

[Readiness](#readiness) · [Replay](#replay) · [Forecast](#forecast) · [Placement](#placement) · [Lab](#robustness-lab) · [Video](#video)

## Conventions

GET requests have no body. POST bodies are JSON objects. Success is 200 unless marked 202. Fields shown below are selected values from validation replay, recorded observations or completed jobs. Arrays are abbreviated in prose, numbers rounded for display and job IDs assigned per request. Use the returned ID. A 202 acknowledges submission only.

- Validation timestamps use the dataset clock with no timezone conversion. Video time is elapsed seconds. Sensor IDs are strings. Index 0 is `773869`.
- `null` means unavailable or inapplicable. Preserve it. A bare `false` availability flag disables input. It never establishes zero speed.
- Invalid request fields, types, bounds or enum choices generally give 422 with `detail`. Service errors use `{"detail":"…"}`. Unknown routes give 404, unsupported methods 405. Inspect backend logs for unexpected 500 responses.
- Run examples in a second PowerShell window after [startup](SETUP.md). File exports below write to the temporary directory. The job examples perform real work.

```powershell
$base = 'http://127.0.0.1:8000/api'
function Invoke-TrafficPost($path, $payload) {
    Invoke-RestMethod -Method Post -Uri "$base/$path" -ContentType 'application/json' -Body (ConvertTo-Json -InputObject $payload -Depth 10 -Compress)
}
```

## Readiness

[Application routes](../backend/app/main.py) · [System and replay types](../backend/app/schemas.py)

| Method and path | Inputs and purpose | Success example and failure behaviour |
| --- | --- | --- |
| `GET /api/health` | None. Lightweight startup status | `{"status":"ok","sensors_ready":true,"artifacts_ready":true}`. Degraded readiness also returns 200. |
| `GET /api/system` | None. Inspect per-service readiness | `api_version="1.5.0"`, `mode="historical_replay"`, `dataset="METR-LA"`, `sensor_count=207`, `verified_files=72`, `forecasting_ready=true`, `placement_ready=true`, `issues=[]`. Can return `metadata_only` and issue path/reason pairs. Also supplies freeze commit, video feature and simulated network presence flags. |
| `GET /api/sensors` | None. Retrieve canonical coordinates | `count=207`, first `sensors` entry `{"index":0,"sensor_id":"773869","latitude":34.15497,"longitude":-118.31829}`. 503 if metadata verification fails. |

```powershell
Invoke-RestMethod "$base/health"
(Invoke-RestMethod "$base/system").issues
(Invoke-RestMethod "$base/sensors").sensors[0]
```

## Replay

| Method and path | Inputs and purpose | Success example and errors |
| --- | --- | --- |
| `GET /api/replay/metadata` | None. Discover bounds and `sensor_ids` | `split="validation"`, `clock="dataset"`, `speed_unit="mph"`, `window_count=3411`, `history_steps=12`, `interval_minutes=5`. Origins run from `2012-05-23T08:05:00` through `2012-06-04T04:15:00`. 503 when unavailable. |
| `POST /api/replay/frame` | `{"window_index":0}`. Strict integer 0–3410, optional `placement` object as below | Index 0 ends at `origin="2012-05-23T08:05:00"`. Twelve `timestamps` start at 07:10. `speeds_mph[11][0]=61.125`, `observation_mask[11][0]=true`. 422 outside bounds, 503 for unavailable replay or requested placement. |

Both matrices are 12 × 207, oldest row first. The last row is the origin. The response includes canonical `sensor_ids`. Disabled or missing readings are false with null speed. The frame route accepts placement only. The browser applies a temporal failure schedule locally to the displayed frame.

```powershell
$meta = Invoke-RestMethod "$base/replay/metadata"
$frame = Invoke-TrafficPost 'replay/frame' @{window_index=0}
$frame.speeds_mph[11][0]
```

## Forecast

[Routes and flattening](../backend/app/forecast_api.py) · [Forecast schema](../backend/app/forecast_schemas.py)

**POST** `/api/forecast` — compute a complete forecast including risk, duration and early warnings. Send `{"window_index":0}` with at most one optional field.

| Option | Value |
| --- | --- |
| `placement` | A placement specification, e.g. `{"algorithm":"greedy","budget":5200,"seed":42}` |
| `availability` | 207 Boolean values for a fixed plan or 12 rows of 207 Booleans, oldest first. Use JSON true/false. Omission enables all. |

The response has `dataset`, `split`, `window_index`, `origin`, optional `placement`, `speed_source`, `fallback`, `warning_cutoff` and 207 `sensors`. Example projection from the first sensor of the first window follows.

```json
{
  "sensor_id": "773869",
  "availability": "observed",
  "observed_mph": 61.125,
  "speeds": [
    {"horizon_minutes":5,"timestamp":"2012-05-23T08:10:00","mph":63.7166,"severity":"Low","severity_code":0,"speed_ratio":0.93017,"severity_valid":true,"clipped_for_severity":false}
  ],
  "calibrated": {"conditional_onset_probability":0.044269},
  "duration": {"congestion_status":"observed_low","conditional_minutes":null},
  "raw_warning": {"variant":"raw","warning_score":0.041856,"threshold":0.119,"warning_status":"no_warning"}
}
```

- The actual `speeds` array includes 5, 10, 15, 20, 25 and 30 minutes. Availability is `observed`, `missing` or `hidden`. A network history outage switches `gru_attention_dropout` to `historical_average`.
- `calibrated` and `raw_warning` each report state source, current state, current High probability, conditional onset and joint onset. Only the raw block drives `early_warning`, `no_warning`, `already_severe` or `insufficient_data`. The calibrated block also flags conditional validity.
- `duration` reports observed severity, congestion probability, status, state validity, conditional minutes and recovery timestamp. Each estimate includes source, uncertainty and prediction validity. There is no separate warning request.

**POST** `/api/forecast/export/{file_type}` — same body, `csv` or `json`. Returns attachment `metr-la-validation-0.csv` with 1,242 sensor–horizon rows or the full nested JSON. CSV prefixes the calibrated, duration and raw warning fields. Origin-level values repeat six times. Both routes return 422 for invalid index, conflicting masks or invalid format and 503 for unavailable services.

```powershell
$result = Invoke-TrafficPost 'forecast' @{window_index=0}
$result.sensors[0] | ConvertTo-Json -Depth 6
$off = @(1..207 | ForEach-Object { $false })
(Invoke-TrafficPost 'forecast' @{window_index=0; availability=$off}).fallback
Invoke-WebRequest -UseBasicParsing -Method Post "$base/forecast/export/csv" -ContentType 'application/json' -Body '{"window_index":0}' -OutFile "$env:TEMP\traffic-forecast.csv"
```

## Placement

[Placement routes](../backend/app/placement_api.py) · [Types](../backend/app/schemas.py)

| Method and path | Request and purpose | Response example and errors |
| --- | --- | --- |
| `GET /api/placement/candidates` | None. Retrieve one candidate per sensor | `costs="simulated_first_year_units"`, `installation=80`, `maintenance=20`. First of 207 candidates has `training_observations=22110` and `importance≈0.0697874` plus sensor metadata. 503 if inputs unavailable. |
| `POST /api/placement/optimize` | `{"algorithm":"greedy","budget":5200,"seed":42}`. Algorithm is `greedy`, `uniform` or `random`. Budget is integer 0–2147483647. Optional unsigned 32-bit seed defaults to 42. | `spec`, ordered `selected_ids`, Boolean `availability` and `comparison` for all methods. Greedy gives `count=52`, `installation=4160`, `maintenance=1040`, `total=5200`, `remaining=0`, `coverage≈0.2512` and `weighted_coverage≈0.5693`. 422 invalid spec, 503 unavailable. |

```powershell
$spec = @{algorithm='greedy'; budget=5200; seed=42}
$plan = Invoke-TrafficPost 'placement/optimize' $spec
$plan.comparison | Format-Table
Invoke-TrafficPost 'forecast' @{window_index=0; placement=$spec} | Select-Object origin, placement
```

## Robustness Lab

[Job lifecycle](../backend/app/robustness_api.py) · [Report and field definitions](../backend/app/robustness_schemas.py)

**POST** `/api/robustness/jobs` — start a bounded validation comparison. A request with two seeds and three failures produces 24 runs including intact references. HTTP 202 returns an `id` plus `state="running"`, `total=24`, `completed=0` and a pending `report`. A concurrent job gives 409, unavailable dependencies 503 and invalid parameters 422.

```json
{"budget":5200,"start":0,"windows":4,"seeds":[42,43],"scenarios":["fixed50","fixed100","intermittent"]}
```

- Budget 0–20,700, start 0–3,410 and windows 1–72. The exclusive end cannot exceed 3,411. Use 2–5 distinct unsigned 32-bit seeds.
- Choose 1–9 distinct scenarios from `single`, `multiple`, `important`, `fixed25`, `fixed50`, `fixed75`, `fixed100`, `dropout` and `intermittent`.
- Optional `multiple` defaults to 2 (2–207), `dropout_pct` to 25 and `burst_pct` to 4 (both 1–99), `burst_steps` to 8 (1–24). All numeric settings are integers.
- Three placements × seeds × (scenarios + 1) × windows must be at most 2,160. One active job and four retained jobs per process. Export before a restart.

| Method and path | Input | Success example and errors |
| --- | --- | --- |
| `GET /api/robustness/jobs/{job_id}` | Returned ID | At completion `state="completed"`, `completed=24`, `report.dataset="METR-LA validation"`. Each of 24 runs includes selected IDs, 15 online bit rows for this example, failure counts, fallback counts and scores by group. Also supports `failed`. 404 expired or unknown. |
| `GET /api/robustness/jobs/{job_id}/export/{format}` | ID and `json` or `csv` | JSON report includes the experiment, clock bounds, sensor IDs and runs. CSV flattens algorithm, scenario, seed and group with scores (72 rows here). 404 unknown, 409 no completed report, 422 wrong format. |

```powershell
$job = Invoke-TrafficPost 'robustness/jobs' @{budget=5200; start=0; windows=4; seeds=@(42,43); scenarios=@('fixed50','fixed100','intermittent')}
$url = "$base/robustness/jobs/$($job.id)"
do {
    Start-Sleep -Seconds 2
    $progress = Invoke-RestMethod $url
    $progress | Select-Object state,completed,total
} while ($progress.state -eq 'running')
if ($progress.state -eq 'completed') {
    Invoke-WebRequest -UseBasicParsing "$url/export/json" -OutFile "$env:TEMP\traffic-lab.json"
}
```

## Video

[Source and observation types](../backend/app/vision.py) · [Worker routes](../backend/app/vision_api.py)

| Method and path | Inputs and purpose | Success example and errors |
| --- | --- | --- |
| `GET /api/vision/sources` | None. List registered footage | Array with filename, ID, status, FPS, dimensions, duration and frame counts. Road_01 has `frames=2652` and `decodable_frames=2647`. Entries may be invalid or missing. 503 registry unavailable. |
| `GET /api/vision/sources/{camera_id}/video` | Registered ID, optional HTTP Range | Road_01 returns `video/mp4` (200 or 206 for a valid partial range). 404 unknown, 409 unplayable, 416 unsatisfiable range, 503 registry problem. |
| `GET /api/vision/sources/{camera_id}/observations` | ID. Read original feature windows | Array of `camera.v1` observations. Road_01 first window has `provenance="recorded"`, `clock="video_seconds"`, `frames=1799`, `total_crossings=56`. Can be empty. 404 unknown, 503 registry or recorded data failure. |
| `POST /api/vision/jobs` | Clip request below. Process registered footage only | 202 returns `id`, `request`, `state="starting"`, `processed=0` and nullable `error` and `observation`. 404 unknown, 409 unavailable or busy, 422 invalid clip or rectangle, 503 worker prerequisites or storage failure. |
| `GET /api/vision/jobs` | None. Active and up to 12 saved records | Array of job objects, e.g. completed Road_01 with `processed=150`. Empty array on clean setup. Unreadable saved entries can be skipped. |
| `GET /api/vision/jobs/{job_id}` | ID. Poll processing progress | States `starting`, `tracking`, `reporting`, `completed` or `failed`. The 150-frame Road_01 example returned a processed observation with six crossings. Inspect `error` on failure. 404 absent job. |
| `GET /api/vision/jobs/{job_id}/files/{kind}` | ID, `annotated`, `features` or `report`, optional Boolean `download=true` | MP4 annotation, classified frame CSV or JSON report. MP4 plays inline by default. 200 or 206. 404 missing, 409 incomplete, 416 invalid range, 422 invalid kind or query. |

The required fields are `camera_id` matching `Road_` and two digits, `start_frame` (0–1,000,000) and `frame_count` (1–3,000). Stay within decodable footage. Optional `roi` is a rectangle of integer percentages of the image with left/top 0–95 and right/bottom 5–100. Each span must cover at least five percentage points. An example is `{"left":5,"top":20,"right":95,"bottom":95}`.

```powershell
Invoke-RestMethod "$base/vision/sources" | Format-Table
(Invoke-RestMethod "$base/vision/sources/Road_01/observations")[0]
$clip = Invoke-TrafficPost 'vision/jobs' @{camera_id='Road_01'; start_frame=1170; frame_count=150}
$videoJob = "$base/vision/jobs/$($clip.id)"
Invoke-RestMethod $videoJob
```

Repeat the last line until completed. Then save the annotation.

```powershell
Invoke-WebRequest -UseBasicParsing "$videoJob/files/annotated?download=true" -OutFile "$env:TEMP\traffic-annotated.mp4"
```

The camera schema reports class crossings, mean and peak vehicles, estimated occupancy, motion compensation, speed samples in pixels per second, nullable queue estimates and heuristic congestion. No API field asserts a METR-LA location match. [Interpret the measurements](USER_GUIDE.md#traffic-monitoring).
