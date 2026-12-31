[← Traffic Intelligence](../README.md)

# Troubleshooting

Start from the repository root in Windows PowerShell. Keep the existing checkout and any verified artifacts intact. [Setup](SETUP.md) gives the full commands.

## First isolate the problem

```powershell
Get-Location
Get-Item frontend/package.json, backend/app/main.py, configs/forecasting/model_freeze.json
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip check
node --version
npm.cmd --version
```

With the backend running in a different terminal, compare direct health, detailed issues and the Vite proxy.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health
$system = Invoke-RestMethod http://127.0.0.1:8000/api/system
$system | Format-List
$system.issues | Format-Table path,reason
Invoke-RestMethod http://localhost:5173/api/health
```

If the direct check fails, start with the backend terminal. If only the final request fails, inspect Vite. A 200 with degraded health means the server answered and a dependency needs attention.

## Python and packages

| Symptom | Safe next step |
| --- | --- |
| Python version differs | Run `py -0p` and check `py -3.12 --version`. Install 64-bit 3.12.10. Create a fresh environment in a separate clean checkout if the existing environment uses another version. |
| Activation blocked or npm script refused | Run `.\.venv\Scripts\python.exe` explicitly and use `npm.cmd`. Activation is optional. Leave the machine's execution policy in place. |
| Module missing in VS Code | Select the project's interpreter. Check `.\.venv\Scripts\python.exe -m pip show fastapi torch xgboost`. Install both pinned base lists together in a fresh environment following [Setup](SETUP.md#install-the-application-dependencies). |
| Resolver conflicts | Inspect dry-run output and `pip check`. Keep the original root requirements separate. A vision overlay must be installed in its own directory. Avoid force-upgrading shared packages. |
| CUDA unavailable | The app runs CPU inference. The Windows wheel pins include CUDA build tags. Preserve those versions and their extra package index. For import errors check interpreter architecture, PyTorch installation and compatible TorchVision overlay before investigating GPU drivers. |

## Integrity and startup

```powershell
Get-FileHash configs/forecasting/model_freeze.json -Algorithm SHA256
git status --short
git ls-files --eol src/camera_network.py reports/final_evaluation/seed_summary.csv
.\.venv\Scripts\python.exe -B -m tools.verify_phase8a
```

- **Missing checkpoint or processed file.** Follow [artifact restoration](SETUP.md#restore-the-forecasting-files). All 24 model files count, including controls. Missing validation or scaler can block replay. Missing training data blocks placement and Lab jobs. Raw records cannot substitute for the fitted files.
- **SHA-256 mismatch.** Compare the named file with a trusted copy. The manifest itself should hash to `5002ef4e57311f8c965d362324f53a2e818eae2419908e8dfa9d193b00383ecd`. Inspect line endings if many text files differ together. Reproduce the [fresh checkout rules](SETUP.md#clone-without-changing-frozen-bytes) in a separate empty directory. Preserve original work and expected hashes. Never resave pinned evidence or edit a digest to match a local copy.
- **Unreadable or invalid metadata.** Check file permissions and the exact [catalog](../data/metr_la/graph_sensor_locations.csv). Avoid reordering sensor IDs or resaving the CSV in a spreadsheet. Restart the API after repairs.
- **Backend exits.** Confirm you ran `.\.venv\Scripts\python.exe -B -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000` from the repository root. Wait for startup to complete. Use one process without reload. Check the first traceback and readiness issues.
- **Port already in use.** Identify the owner before acting. Stop your own older development server with Ctrl+C or ask its owner to free the port. The default proxy and connectivity checks expect the documented ports.

```powershell
Get-NetTCPConnection -LocalPort 8000,5173 -State Listen -ErrorAction SilentlyContinue |
    Select-Object LocalAddress,LocalPort,OwningProcess
```

## Map and browser

| Symptom | Action |
| --- | --- |
| Vite missing or unsupported engine | Confirm the [Node range](../frontend/package.json). Run `npm.cmd --prefix frontend ci --include=optional` in a clean checkout. Start `npm.cmd --prefix frontend run dev`. Check whether Vite chose a different port. |
| API disconnected | Compare the two health requests above. Use the Vite URL with the default `/api` proxy. Check for an unintended `VITE_API_BASE_URL` override and restart Vite. A static build needs its own API routing. |
| Blank street background | OpenFreeMap tiles need internet. Check network policy and retry later. Use ID search, tables and the [captured map](assets/readme/screenshots/replay.png) in the meantime. |
| WebGL or black map | Try current Chrome with supported graphics acceleration and updated drivers. Use the sensor dropdown when geographic rendering fails. Keep browser security features enabled. |
| Different example after refresh | Check the selected sensor, lead, replay index, plan and failure strip. Clear schedule, clear placement and reset. A new independent browser session also gives a clean starting point. |

## Video processing

Inspect the registry, weight and worker folder first.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/vision/sources | Format-Table
Get-Item backend/.vision, models/vision/yolo11n.pt
Get-FileHash models/vision/yolo11n.pt -Algorithm SHA256
Invoke-RestMethod http://127.0.0.1:8000/api/vision/jobs | Format-Table id,state,processed,error
```

1. **Playback unavailable.** Select a readable source. The original empty entry is invalid. Preserve registered MP4 names and bytes. Check browser H.264 playback. A saved feature table can exist even when playback fails.
2. **Process button disabled or 422.** Use original footage. Enter zero-based start 1170 and count 150 for Road_01. End within 2,647 decodable images. A custom ROI uses integer percentages within 0–100. Right minus left and bottom minus top must both be at least 5.
3. **503 or missing YOLO file.** Follow the [overlay and weight check](SETUP.md#enable-video-processing). Restore the exact weight. The worker does not silently fetch one. Ensure the project can create job directories.
4. **409 or failed processing.** Wait for the active job to finish. Check `error` on the returned job and inspect the terminal. Confirm free disk space and the isolated dependency set. Retry a short clip before a long one. Keep prior job files intact.
5. **No queue estimate.** Lane geometry and sufficient usable measurements are required. Null estimates cannot be interpreted as a zero-length queue.

## Predictions and experiments

| Observation | Explanation and recovery |
| --- | --- |
| No measured speed at one location | Check hidden versus genuinely missing. A plan or failure can hide valid inputs. Select a different location or clear the schedule. |
| Historical Average and no alerts | All historical readings in the network window are unavailable. Try validation index 2630 for a genuine example. Clear simulations and reset to index 0 for a comparison. The fallback supplies speed and derived severity only. |
| No duration or onset estimate | Check observed Low, already High, source and validity flags. A Low origin has no active duration. Confirmed High has no new onset probability. Missing risk is never evidence of safety. |
| Raw warning and calibrated panel disagree | The raw threshold is 0.119. An unobserved state uses joint risk. Compare the `raw_warning` fields in the JSON export before drawing conclusions. |
| Lab submission rejected | Use two distinct seeds, four windows at index 0 and one failure. The cap is 2,160 origin evaluations, 72 windows and five seeds. One active job at a time. |
| Lab job expired or export unavailable | Four jobs are retained in memory. Restarting the service drops them. Export completed jobs promptly. Recreate a lost validation experiment using the same seeds and settings. |
| Empty comparison cells | Inspect group and target counts. A small window may contain no episodes or a full outage may cause complete abstention. Choose a suitable validation interval and report its new denominator. |

If reporting an issue, include the route, replay index, plan, seed, version, issue reason and sanitized error text. Omit private paths, credentials, footage and model files. [API reference](API.md)
