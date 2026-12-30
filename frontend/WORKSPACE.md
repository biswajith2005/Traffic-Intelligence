# Traffic Intelligence workspace

With the existing environments and verified artifacts in place, start the API and UI from the repository root in separate PowerShell terminals.

```powershell
.\.venv\Scripts\python.exe -B -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

```powershell
npm.cmd --prefix frontend run dev
```

Open the local Vite URL. System Information shows the backend startup checks. The map uses OpenFreeMap and keeps a coordinate view and sensor directory when tiles are unavailable.

## Demonstrate one scenario

1. Open Overview. Pick a historical time, a sensor and a lead. Observed speed averages include only visible readings at that time. Forecast severity counts use the chosen lead. Early warnings always cover the next 30 minutes.
2. In Camera Placement, compare methods at one simulated budget. Apply a plan. In Traffic Forecasting, inspect all six horizons. Follow **Review warning decisions** to see the raw score alongside separately labelled calibrated estimates.
3. In Research Analytics, choose **Placement & failures**, then a scenario, deployment and seed. **Replay this run** applies the saved schedule. Alternatively, start a validation experiment in Robustness Lab and use the same control on its completed report.
4. Step through time, reload and inspect a failed site. The displayed speed is unavailable even when the unmasked record contains a reading. The forecast API receives the corresponding 12 rows of the schedule in canonical order. JSON and CSV exports use that same mask. Record the scenario and seed separately when sharing an export.
5. **Clear schedule** retains the deployment and restores the full timeline. **Clear plan and restore all inputs** in Camera Placement also removes the deployment. Applying a replacement plan clears the schedule.
6. Explore Traffic Monitoring separately. Recorded video has its own clock. Image-plane speed in pixels per second cannot be interpreted as METR-LA mph.

## Data and persistence

- The per-tab session stores the last loaded validation index, sensor index, lead, applied plan, active failure schedule and latest submitted job reference. Reload resumes paused. With storage blocked, navigation still works in memory. The backend can expire jobs. An applied schedule can still be replayed from the tab.
- The forecast comparison reads `src/data/validation.json`. The placement study fetches the bundled copy of `outputs/system_integration/phase5/validation.json` only on demand. These studies use different validation windows and masks. Changing study filters leaves replay unchanged.
- The production host must serve the Vite assets, support browser history routing and forward `/api` to FastAPI, or supply `VITE_API_BASE_URL` at build time.

## Regression checks

Stop the development servers first. The browser runner starts temporary services on ports 8000 and 5173 and uses locally installed Chrome.

```powershell
Set-Location frontend
npm.cmd run build
node verify-api.mjs
node verify-api.mjs --workspace-only --basemap --capture-replay
```

The default run exercises tile failure locally. The optional second run requests public map tiles and saves screenshots in the system temporary directory. The tests use validation replay and existing recorded observations. They do not require a new video processing job.
