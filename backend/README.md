# Traffic Intelligence metadata API

Phase 1 provides read-only system information and METR-LA sensor coordinates. The server never runs
forecasting, playback, video processing or optimization. Locations are simulated camera candidates.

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

Open [Overview](http://localhost:5173/) or [System Information](http://localhost:5173/system).
The [OpenAPI documentation](http://127.0.0.1:8000/docs) lists the response schemas.
Keep `VITE_API_BASE_URL` unset for the built-in Vite development proxy. In production route
`/api` to the backend on the same origin. A static build alone does not run the API.

## Readiness

| GET route | Meaning |
| --- | --- |
| `/api/health` | HTTP 200 indicates a responding service. Inspect `status`, `sensors_ready` and `artifacts_ready` for startup readiness. |
| `/api/system` | API version, freeze baseline, verified file count and issues. The video table and simulated corridor flags check file presence only. |
| `/api/sensors` | Canonical indices, string IDs, latitude and longitude in dataset order. An unverifiable catalog returns HTTP 503. |

At startup the service checks the trusted [freeze manifest](../configs/forecasting/model_freeze.json)
against the digest in the [freeze report](../docs/forecasting_model_freeze.md). It hashes 24 model files,
43 forecasting sources, three preprocessing files including the coordinates, and the validation archive
as bytes. Only the coordinate CSV is parsed. Restart after restoring files. The wider 234-file research
audit is a separate check. The service does not inspect training data or import the model stack.

If a model is missing, the verified sensor catalog remains available. The Overview uses the
bundled coordinates when an API response is unavailable or differs from the saved snapshot.
The existing simulated masks and validation metrics always come from the saved snapshot.

## Verification

Run from the repository root. The backend tests include a restored-workspace check and temporary
failure fixtures. Stop local servers before the connectivity test. It starts its own Uvicorn
and Vite processes on ports 8000 and 5173 and uses installed Chrome through Playwright.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider backend/tests
npm.cmd --prefix frontend run build
Push-Location frontend
try { node verify-api.mjs } finally { Pop-Location }
```

Run the original integrity and configuration checks without invoking the verifier's inference stage.

```powershell
.\.venv\Scripts\python.exe -B -c "import sys; from src.forecasting.verify_freeze import audit, configuration, data_guard, read_json, MANIFEST; sys.addaudithook(data_guard); m = read_json(MANIFEST); audit(m); configuration(m)"
```
