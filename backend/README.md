# Traffic Intelligence historical replay and forecasting API

Phase 3 adds frozen forecasts to historical METR-LA validation replay. The browser controls playback.
The application provides no live feed, video processing, optimization or training.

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

At startup the service checks the trusted [freeze manifest](../configs/forecasting/model_freeze.json)
against the digest in the [freeze report](../docs/forecasting_model_freeze.md). It hashes 24 model files,
43 forecasting sources, three preprocessing files including the coordinates, and the validation archive
as bytes. Verified metadata, sequence code, fitted scaler and validation archive enable replay.
Restart after restoring files. The wider 234-file research audit is a separate check.

If a model is missing, the verified sensor catalog remains available. The Overview uses the
bundled coordinates when an API response is unavailable or differs from the saved snapshot.
The existing simulated masks and validation metrics always come from the saved snapshot.
Historical replay requires the API and never substitutes saved research results.

## Replay contract

Send a JSON object such as `{"window_index": 0}` to `POST /api/replay/frame`. The only field is a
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
Saved metrics returns to the separate simulation snapshot.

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
Omitting the field enables all sensors. The public forecast request selects a historical window.
It cannot provide speeds, labels, split names or future values. The standalone replay endpoint
still supplies the original history. Masks simulate inference conditions and do not restrict access
to the underlying research dataset.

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
