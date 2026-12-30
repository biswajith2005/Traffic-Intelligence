# Traffic Intelligence historical replay and forecasting API

Phase 6 adds [Traffic Monitoring](http://localhost:5173/monitoring) for registered recordings
and isolated computer vision jobs. See [vision setup and observation contract](vision.md).
Frozen forecasting, placement and robustness continue to use historical METR-LA data separately.

## Local setup

Use PowerShell from the repository root with the restored forecasting environment and artifacts.
The [freeze report](../docs/forecasting_model_freeze.md) describes the separate, Git-ignored models
and processed data. Keep the original examples package and frozen forecasting modules in place.
The backend requirements are separate from the frozen forecasting pins. Check the installation plan
before installing into a new environment. The prepared workspace already has these dependencies.

```powershell
.\.venv\Scripts\python.exe -B -m pip install --dry-run -r requirements-backend.txt
.\.venv\Scripts\python.exe -B -m pip install -r requirements-backend.txt
.\.venv\Scripts\python.exe -B -m pip check
```

Start the API in one terminal and the existing frontend in a second terminal.

```powershell
.\.venv\Scripts\python.exe -B -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

```powershell
npm.cmd --prefix frontend run dev
```

Open [Overview](http://localhost:5173/) and choose [Historical replay](http://localhost:5173/?mode=replay).
Use [System Information](http://localhost:5173/system) to check availability.
Open [Traffic Forecasting](http://localhost:5173/forecasting) to select a sensor and a lead time,
or [Early Warning Centre](http://localhost:5173/warnings) to filter the current decisions.
These views share the selected sensor, horizon and last delivered validation origin until refresh.
Playback pauses on navigation. The saved metrics snapshot stays independent.
The [OpenAPI documentation](http://127.0.0.1:8000/docs) lists the response schemas.
Keep `VITE_API_BASE_URL` unset for the built-in Vite development proxy. In production route
`/api` to the backend on the same origin. A static build alone does not run the API.

## Readiness

| GET route | Meaning |
| --- | --- |
| `/api/health` | HTTP 200 indicates a responding service. Inspect `status`, `sensors_ready` and `artifacts_ready` for startup readiness. |
| `/api/system` | API version, freeze baseline, verified file count and issues. The video table and simulated corridor flags check file presence only. |
| `/api/sensors` | Canonical indices, string IDs, latitude and longitude in dataset order. An unverifiable catalog returns HTTP 503. |
| `/api/replay/metadata` | Dataset clock, 207 ordered IDs, history length, five-minute interval and 3,411 available origins. |
| `/api/placement/candidates` | Canonical simulated sites, coordinates, training weights, valid training counts and first-year unit costs. |

At startup the service checks the trusted [freeze manifest](../configs/forecasting/model_freeze.json)
against the digest in the [freeze report](../docs/forecasting_model_freeze.md). It hashes 24 model files,
43 forecasting sources, three preprocessing files including the coordinates, and the training and validation archives
as bytes. Verified metadata, sequence code, fitted scaler and validation archive enable replay.
Restart after restoring files. The wider 234-file research audit is a separate check.

If a model is missing, the verified sensor catalog remains available. The Overview uses the
bundled coordinates when an API response is unavailable or differs from the saved snapshot.
The existing simulated masks and validation metrics always come from the saved snapshot.
Historical replay requires the API and never substitutes saved research results.

## Replay contract

Send a JSON object such as `{"window_index": 0}` to `POST /api/replay/frame`. The required field is a
zero-based integer from 0 to 3410. Invalid requests return HTTP 422. Both replay routes return HTTP
503 if the validation source is unavailable. The server accepts no client-selected files or splits.

The server loads `ForecastSequences("validation", scaler)` once per process. It uses the original
mph array and genuine mask from the processed validation split. Each frame contains 12 timestamps
and two aligned 12 × 207 matrices, `speeds_mph` and `observation_mask`. Columns follow `sensor_ids`.
Only genuine observations have a number. Missing cells have `null` and `false`, including any stored
forward fills. The last row is the selected origin. No target fields are read from a window.
The six reserved future steps explain why 3,428 rows give 3,411 valid origins.

The dataset clock runs from the first origin at 2012-05-23 08:05 to the last at 2012-06-04 04:15.
No time zone conversion is applied. Each browser has independent controls. The timeline displays
one-based frame numbers. Seeking pauses playback. Reset returns to the first frame at 1×.
Playback waits one second at 1× between successful responses, adjusted by the speed selector.
Network latency adds to this delay. At the end playback stops. If a frame fails the map retains
the last successful timestamp and readings with an explicit retry message.

Map dots and cluster arcs in replay represent genuine observation availability. The directory,
tooltips and inspector show the selected origin in mph, rounded to two decimals, or Unavailable.
An optional placement hides unselected inputs. Saved metrics returns to the separate simulation snapshot.

## Simulated placement

Open [Camera Placement](http://localhost:5173/placement) and preview a budget and algorithm.
**Apply & forecast** uses the current validation origin. The applied plan follows navigation
to Historical replay, Traffic Forecasting and Early Warning Centre, including frame changes
and prediction downloads. Edit placement to change or clear it. Reloading resets the browser
session. Preview changes alone never trigger predictions. The saved benchmark masks stay separate.

Each METR-LA ID is both the simulated site ID and its only covered sensor. The point adapter
supplies an identity matrix to Member 3's existing selectors without importing the corridor
configuration or assuming camera visibility, road geometry or a video link. Each site costs
80 installation units and 20 maintenance units for one year. These illustrative values give
every strategy the same number of sites and carry no currency or market pricing claim.

At startup the backend uses the verified training archive and frozen training free-flow
references. The original severity function labels genuine positive observations only.
For each sensor, importance equals (0.5 × Medium count + High count) / valid count.
The restored archive has 23,990 training rows and 4,611,750 valid readings. Site coverage
is selected count / 207. Weighted coverage is selected importance / total importance.
It measures how much historically congested activity the selected sites represent under
this weighting. It cannot establish forecast accuracy, warning reliability or deployment value.

| Algorithm | Selection order |
| --- | --- |
| `greedy` | Member 3's marginal weighted gain per cost, equivalent here to descending importance. |
| `uniform` | Nearest to centroid first, then farthest from the nearest chosen site. Uses local equirectangular kilometres centred at the mean latitude and longitude. |
| `random` | Seeded permutation, default seed 42. One realization per seed. |

All three use the original functions in `src/optimize_camera_placement.py`. With identical
costs, disjoint sensors and positive weights, each choice remains affordable until fewer
than 100 units remain. A full ordering can therefore be truncated to min(207, floor(budget / 100)).
Greedy and spatial rankings are cached. Revisit this shortcut if costs or coverage change.

Check `placement_ready` on `/api/system`. The API accepts integer simulated budgets from 0
through 2,147,483,647 and optional unsigned 32-bit seeds. The UI stops at 20,700 units.

```powershell
$plan = @{ algorithm = 'greedy'; budget = 5200; seed = 42 }
$api = 'http://127.0.0.1:8000/api'
Invoke-RestMethod -Method Post -Uri "$api/placement/optimize" -ContentType application/json -Body ($plan | ConvertTo-Json)
$frame = @{ window_index = 0; placement = $plan } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "$api/forecast" -ContentType application/json -Body $frame
```

Optimization returns all three cost and coverage summaries, canonical selected IDs and a
207-element Boolean mask. True enables a site's original observations for all 12 history
steps. False hides the entire history. The server resolves the same spec for replay,
forecast and exports. A caller cannot supply both placement and custom availability.
Replay exposes the intersection with genuine observations. Forecasting passes the genuine
mask and external mask separately to FrozenStack and retains 207 outputs at every horizon.
Zero budget or no usable network history triggers the existing outage fallback. The
forecast JSON includes the applied spec and CSV repeats its fields on every prediction.

## Frozen forecast contract

One CPU `examples.member3_forecasting.FrozenStack` is initialized per server process after the startup
checks. Run one Uvicorn worker. The existing wrapper loads its own component dependencies. A lock
serializes prediction and cache lookup so concurrent requests cannot share temporary attention hooks.
The in-memory least-recently-used cache retains at most 16 responses keyed by origin index and all
12 × 207 external availability bits. It is cleared on process restart. Check `forecasting_ready`
in `GET /api/system`. A failed model startup leaves verified replay available and returns 503 for
prediction and export requests.

All three POST routes accept the same body. For the first origin, use the following command.

```powershell
$body = '{"window_index":0}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/forecast -ContentType application/json -Body $body
```

| POST route | Result |
| --- | --- |
| `/api/forecast` | One typed forecast with 207 sensor records in the canonical order and six steps per record |
| `/api/forecast/export/json` | Download the same object as JSON |
| `/api/forecast/export/csv` | Download 1,242 rows in sensor then horizon order |

The optional `availability` field is an array of 207 strict Booleans or a time-varying array
of shape 12 × 207 in history order. True permits genuine readings and false hides them.
Omitting both availability and placement enables all sensors. The public forecast request selects
a historical window. It cannot provide speeds, labels, split names or future values. Replay without
a plan still supplies the original history. Simulated masks are independent of dataset access control.

Inputs come directly from the historical mph and genuine mask slices used in replay. The model
handles scaling, masking and generation of target timestamps. The output contract separates
the following values.

- `speeds` contains raw model mph, dataset-clock times at +5 through +30 minutes, speed ratios,
  validity, clipping flags and severity labels. High maps to Severe in the graphical indicator.
  The original speed is retained if the severity calculation floors a negative prediction.
- `calibrated` reports the probability of High now, onset given non-High now, and joint risk of
  being non-High now and entering High within 30 minutes. Values are fractions. Observed High
  makes conditional onset inapplicable.
- `raw_warning` is the original decision record. The frozen policy issues a warning at raw
  score ≥ 0.119. Observed Low or Medium uses conditional onset. Unobserved origins use joint
  risk. An estimated High state is uncertain. Only genuinely observed High gets already severe.
  Do not derive decisions from calibrated display percentages or rounded scores.
- `duration` estimates current Medium-or-High probability and a conditional median time
  to Low in minutes. The estimate can extend beyond the six steps. Missing origins receive
  a conditional estimate when possible. Observed Low makes duration inapplicable. Complete-case
  training can bias long-duration estimates.
- When no genuine measurements are visible across the entire hour, Historical Average supplies
  speed and derived severity. Risk and duration abstain and warnings report insufficient data.
  Source, validity and uncertainty fields distinguish unavailable outputs from genuine zeroes.

CSV prefixes origin-level fields with `calibrated_`, `duration_` or `raw_warning_`. Those fields
repeat on all six rows for a sensor. Count decisions once per origin and sensor. JSON nulls become
empty CSV cells. Both downloads use the displayed frame at click time and write no files on the server.
Reports describe model outputs on previously used development data, not independent performance
estimates. No hidden or future ground truth is included in the predictions.

## Robustness Lab

Open [Robustness Lab](http://localhost:5173/robustness). The editor starts with the current
replay index and applied budget, if available. An experiment compares all three algorithms.
It does not alter the applied plan. Each seed gets its own no-failure reference and each
requested failure scenario at exactly the same budget and contiguous validation origins.
The existing placement service supplies its fixed training-derived priorities. The experiment
uses only validation measurements and frozen parameters. Saved corridor reports stay separate.

### Reproduce the Phase 5 comparison

Use a single backend process. The following PowerShell example starts 90 runs and downloads
the results to new files in the temporary directory.

```powershell
$api = 'http://127.0.0.1:8000/api/robustness/jobs'
$body = @{
  budget = 5200
  start = 0
  windows = 24
  seeds = @(42,43,44)
  scenarios = @('single','multiple','important','fixed25','fixed50','fixed75','fixed100','dropout','intermittent')
} | ConvertTo-Json
$job = Invoke-RestMethod -Method Post -Uri $api -ContentType application/json -Body $body
$url = "$api/$($job.id)"
while ($job.state -eq 'running') {
  Start-Sleep -Seconds 2
  $job = Invoke-RestMethod -Uri $url
}
if ($job.state -ne 'completed') { throw 'Robustness job failed' }
foreach ($format in @('json','csv')) {
  Invoke-WebRequest -UseBasicParsing -Uri "$url/export/$format" -OutFile "$env:TEMP/validation-$($job.id).$format"
}
```

POST returns 202. GET by ID includes progress and the completed report. GET export returns
CSV with one row per method, scenario, seed and group, or JSON with the full experiment,
timestamps, ordered IDs, deployments and schedules. Each string in `online_bits` is one
five-minute step from `first_history`. Each character corresponds to the same position in
`sensor_ids` and 1 means selected and operational. The first origin is row 11.

One background worker accepts one experiment at a time (409 when busy). The latest four
jobs are kept in memory per process and lost on restart. Unknown or expired IDs return 404.
The limit is 1–72 contiguous origins within indices 0–3410, two to five distinct seeds,
and 2,160 origin evaluations including references. The worker uses batches up to eight
origins under the shared FrozenStack lock. An interactive forecast may wait for a batch.

### Failure model

The adapter reuses Member 3's failure functions with canonical deployed columns. Independent
of the random placement permutation, the failure seed is the first uint32 from NumPy
`SeedSequence([seed, 5])`. Each method uses that same draw sequence in deployed-column
order. The affected geographic IDs can differ. Scenarios start at the beginning of the
first history and generate one continuous schedule across overlapping windows.

- Single and multiple remove a seeded prefix of deployed sites. The default multiple count
  is two, capped at deployment size. Fixed outages use the same permutation with nearest
  integer counts, rounding halves up. Small deployments can round to zero failures.
- Important removes the highest leave-one-out weighted coverage contributor with the
  original tie breaking. Each point covers exactly its own sensor.
- Random dropout independently hides each deployed location with probability
  `dropout_pct / 100` per step (default 25%). Intermittent uses `burst_pct` (default 4%)
  per eligible start and `burst_steps` (default eight), with one online step between bursts.
- An empty deployment always stays offline. No visible genuine observation anywhere in
  the input hour triggers Historical Average for speed and severity. Other outputs abstain.

### Reading scores

Visible means deployed and online **at the origin**. Hidden includes unselected and failed
locations. Genuine gaps at online sites remain missing. The observed count measures this
distinction. For temporal outages a hidden site may have usable older readings. FrozenStack
combines the external schedule with original masks before encoding. Failure masks never
filter targets. Compare overall results for matched populations. Subgroup membership changes.

- Speed MAE and RMSE pool valid sensor-horizon pairs over all six leads. Macro F1 averages
  Low, Medium and High with zero for absent classes. High recall uses genuine High targets.
- Warning positives use the existing 30-minute onset rule. Known negatives include already
  High origins so false alerts at those locations count. Unknown outcomes are excluded.
  Precision uses scored alerts, recall counts missed positives during abstention, and
  coverage divides decisions by known outcomes. False alarms per 1,000 use known outcomes.
- The frozen episode evaluator excludes ambiguous boundaries and uncertain onset timing.
  A detected bounded High run counts once. Lead time uses the earliest valid alert in
  the evaluated origins. Episode group uses the last available evaluation origin before
  onset. Repeated alerts are reported separately. Edge episodes can have shorter lookback.
- Duration MAE in minutes uses completed Medium/High-to-Low durations at the origin.
  Recovery may occur later in validation beyond the six-step speed horizon. Censored and
  gap-interrupted durations are excluded, which can bias the reported error.
- Coverage denominators are genuine speed targets, known warning outcomes and completed
  durations respectively. Undefined scores are null in JSON and blank in CSV. The UI
  averages defined per-seed values and reports sample SD. Repeated deterministic placements,
  overlapping windows and previously used validation data limit generalization.

### Recorded validation example

The [CSV](../outputs/system_integration/phase5/validation.csv) contains 270 rows.
The [JSON](../outputs/system_integration/phase5/validation.json) includes all 90 schedules.
The example above evaluates 24 contiguous origins on 23 May 2012 from 08:05 through
10:00 dataset time, with final speed targets at 10:30. The same 29,268 valid speed
targets, 4,847 known warning outcomes (328 positives), 120 evaluable severe episodes
and 2,079 completed duration labels recur across runs. Each placement has 52 deployed
sites. These counts must not be multiplied by the number of runs to infer sample size.

For 26 failed sites the overall results across seeds 42, 43 and 44 were as follows.
MAE shows the mean and sample SD. Other columns show means per seed.

| Selection | Speed MAE (mph) | High recall | Episode recall | False alarms | Mean episode lead (min) | Duration MAE (min) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 9.76 ± 0.84 | 69.65% | 58.89% | 747.0 | 12.72 | 58.47 |
| Uniform | 8.00 ± 0.34 | 66.17% | 52.50% | 634.3 | 12.23 | 70.41 |
| Random | 8.52 ± 0.49 | 68.08% | 50.56% | 715.3 | 12.68 | 64.47 |

Greedy had higher detection and more false alarms. At full outage all methods used
Historical Average with 8.65 mph MAE and zero warning and duration coverage. Lower
fallback speed error than some partial deployments warrants further evaluation.
The short, previously used morning sample cannot establish a preferred deployment.

## Verification

Run from the repository root. The backend tests include a restored-workspace check and temporary
failure fixtures. Stop local servers before the connectivity test. It starts its own Uvicorn
and Vite processes on ports 8000 and 5173 and uses installed Chrome through Playwright. By default
the test exercises the coordinate-only fallback. Add `--basemap` to allow the configured public tiles
or `--capture-replay` to save temporary screenshots.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q -s -p no:cacheprovider backend/tests
npm.cmd --prefix frontend run build
Push-Location frontend
try { node verify-api.mjs } finally { Pop-Location }
```

Run the original fingerprint and registry audit without invoking the verifier's inference stage.

```powershell
.\.venv\Scripts\python.exe -B -c "import sys; from src.forecasting.verify_freeze import audit, data_guard, read_json, MANIFEST; sys.addaudithook(data_guard); audit(read_json(MANIFEST))"
```
