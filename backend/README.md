# Traffic Intelligence historical replay API

Phase 2 adds read-only historical METR-LA validation frames to system information and sensor coordinates.
The browser controls playback. No forecasting, video processing or placement runs in this API.

## Local setup

Use PowerShell from the repository root with the restored forecasting environment and artifacts.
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

## Verification

Run from the repository root. The backend tests include a restored-workspace check and temporary
failure fixtures. Stop local servers before the connectivity test. It starts its own Uvicorn
and Vite processes on ports 8000 and 5173 and uses installed Chrome through Playwright. By default
the test exercises the coordinate-only fallback. Add `--basemap` to allow the configured public tiles
or `--capture-replay` to save temporary screenshots.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider backend/tests
npm.cmd --prefix frontend run build
Push-Location frontend
try { node verify-api.mjs } finally { Pop-Location }
```

Run the original fingerprint and registry audit without invoking the verifier's inference stage.

```powershell
.\.venv\Scripts\python.exe -B -c "import sys; from src.forecasting.verify_freeze import audit, data_guard, read_json, MANIFEST; sys.addaudithook(data_guard); audit(read_json(MANIFEST))"
```
