[← Traffic Intelligence](../README.md)

# Set up Traffic Intelligence on Windows

The fastest working demonstration uses the tracked repository, **28 restored forecasting files** and a local Python and Node installation. New video processing adds one model and a private dependency directory. You can view the [screenshots](USER_GUIDE.md) and [completed results](RESULTS.md) without installing anything.

## What you need

- Windows 11 x64, PowerShell, Git, a recent browser with WebGL 2 and H.264 playback, and a writable local folder. VS Code is optional.
- The reference laptop had an i5-11400H, about 16 GB RAM and an RTX 3050 Laptop GPU with 4 GB VRAM. The integrated services use CPU inference. These are reference specifications, not measured minimums.
- Allow several GB of free disk for Python wheels, browser tooling, recordings and generated clips. The pinned PyTorch distribution includes CUDA libraries even on a CPU inference path.
- Internet for checkout, package downloads and geographic tiles. No cloud inference account or map key is configured.
- An authorized copy of the team's forecasting handover or equivalent verified backup. Ask the project owner for access if you lack it. There is no public model archive URL in the repository.

| Source | Contents |
| --- | --- |
| Git checkout | Application, source, dependency manifests, [model registry](../configs/forecasting/model_freeze.json), [protocol](../configs/forecasting/phase8a/), [release manifest](../configs/evaluation/phase8b_release.json), [sensor metadata](../data/metr_la/graph_sensor_locations.csv), [registered recordings](../data/videos/), [registry](../outputs/camera_registry.csv), [recorded features](../outputs/final_traffic_feature_table.csv), saved research summaries |
| Restore separately | Ignored model files and processed data listed below. These total 18,402,177 bytes in the reference inventory. |
| Optional for playback, required for processing | `backend/.vision/` and `models/vision/yolo11n.pt` |
| Created locally | `.venv/`, `frontend/node_modules/`, build directory `frontend/dist/`, job directories `outputs/vision_jobs/<id>/` and browser session state |
| Research only | Original HDF5 data, training intermediates, reserved split, offline checkpoints and full evaluation workspace. Leave them outside this demonstration. The complete backup is unnecessary. |

## Install the tools

Open PowerShell from the Windows Start menu. Use the Windows Package Manager if available. Skip tools already installed.

```powershell
winget install --id Git.Git --exact
winget install --id Microsoft.VisualStudioCode --exact
```

Alternatively use [Git for Windows](https://git-scm.com/download/win) and [VS Code](https://code.visualstudio.com/Download). Install the 64-bit Windows build of [Python 3.12.10](https://www.python.org/downloads/release/python-31210/) with the Python launcher and pip. Use the [Node.js distribution archive](https://nodejs.org/dist/) to find the x64 installer for the reference version. Include npm. Open a **new** PowerShell window to refresh PATH.

```powershell
git --version
code --version
py -3.12 --version
node --version
npm.cmd --version
```

The verified environment reported Python **3.12.10**, Node **22.22.3** and npm **10.9.8**. The [frontend manifest](../frontend/package.json) accepts Node `^20.19.0 || >=22.12.0`. Use the reference versions when investigating differences. Windows PowerShell can call `npm.cmd` directly even if script activation is restricted.

## Clone without changing frozen bytes

An existing working checkout can skip this section. Do not restore over work in progress. The frozen checks use actual bytes on disk. Git stores a mixture of normalized text and binaries, and neither blanket Windows conversion nor blanket LF works for every file.

From your home directory, create a new project folder. If the destination already exists choose a fresh parent first. Stop if cloning fails.

```powershell
Set-Location $HOME
New-Item -ItemType Directory -Force Projects | Out-Null
Set-Location Projects
git clone --no-checkout --config core.autocrlf=false https://github.com/biswajith2005/Traffic-Intelligence.git
if ($LASTEXITCODE -ne 0) { throw 'Clone failed' }
Set-Location Traffic-Intelligence
```

**Only inside this new, unpopulated clone**, specify the CRLF exceptions for the preserved Windows files. These local Git rules travel with this checkout only. The restore populates the index and working tree from the repository default HEAD.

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
if ($LASTEXITCODE -ne 0) { throw 'Checkout failed' }
git status --short
git log -1 --oneline
Get-Item README.md, requirements-backend.txt, frontend/package-lock.json
code .
```

A clean status prints no changes. The preserved evaluation commit is `4e7c92c`. Later documentation changes can move HEAD. Make sure the checkout contains the completed [report directory](../reports/final_evaluation/). Use this root for **all remaining commands**, including in VS Code's Terminal → New Terminal.

## Restore the forecasting files

1. Get `TrafficCongestion_Member3_Handover.zip` or a trusted backup containing the same frozen inventory. Verify the supplied package manifest and follow its `RESTORE.md`. See the [handover notes](member3_forecasting_handover.md).
2. Extract a handover ZIP **outside** the repository. For a larger backup, request only the files below. Avoid extracting unrelated research data. Paste paths without quotation marks at the prompts.
3. Use the directory immediately containing `models` and `data` as the source. Never replace application source or tracked reports with an older handover.

```powershell
$archive = Read-Host 'Full path to the handover ZIP'
$destination = Join-Path $HOME 'TrafficHandover'
if (Test-Path $destination) { throw 'Choose a new empty extraction path' }
Expand-Archive -LiteralPath $archive -DestinationPath $destination
Get-ChildItem -LiteralPath $destination
```

The expected structure below groups extensions in braces. Each extension represents a separate file.

```text
data/metr_la/
  graph_sensor_locations.csv               tracked
  processed/
    train.npz                              training importance for placement
    validation.npz                         application replay
    free_flow.npz                          fitted sensor references
    sequences/scaler.npz                   fitted normalization
models/forecasting/
  historical_average.npz
  xgboost.{json,ubj}
  gru.{json,pt}
  gru_attention.{json,pt}
  gru_attention_dropout.{json,pt}
  onset.{json,npz,ubj}
  onset_flow.npz
  early_warning.json
  duration.{json,ubj}
  duration_means.npz
  coverage_aware_probability.{json,npz,pt}
  coverage_aware_duration.{json,npz,pt}
  coverage_aware_early_warning.json
```

Run this from the repository root. It checks each allowed source against the tracked digest and skips identical destinations. A mismatch stops the copy. Use only trusted checkpoints.

```powershell
$source = Read-Host 'Extracted directory containing models and data'
$manifest = Get-Content configs/forecasting/model_freeze.json -Raw | ConvertFrom-Json
$items = @($manifest.artifacts.PSObject.Properties | Where-Object {
    $_.Name -match '^(models/forecasting/|data/metr_la/processed/)'
})
if ($items.Count -ne 28) { throw 'Unexpected manifest inventory' }
foreach ($entry in $items) {
    $relative = $entry.Name
    $expected = $entry.Value.sha256
    $from = Join-Path $source $relative
    if ((Get-FileHash -LiteralPath $from -Algorithm SHA256 -ErrorAction Stop).Hash -ne $expected) {
        throw "Wrong source file $relative"
    }
    if (Test-Path -LiteralPath $relative) {
        if ((Get-FileHash -LiteralPath $relative -Algorithm SHA256).Hash -ne $expected) {
            throw "Existing file differs $relative"
        }
        continue
    }
    New-Item -ItemType Directory -Force (Split-Path $relative) | Out-Null
    Copy-Item -LiteralPath $from -Destination $relative -ErrorAction Stop
}
```

These include the comparison models even when the application presents one default. The startup checks verify them together. Without the scaler or validation data the application may offer only metadata. Training data supplies placement importance. Forecasting can still initialize when that file alone is missing.

The preserved offline release also fingerprints `outputs/phase8b/runs/masks/inventory.json`. This local research inventory is absent from the tracked checkout. A complete offline release audit would require its verified backup along with the local run records. It is unnecessary for the application or the published report checks.

## Install the application dependencies

Use a fresh virtual environment, a local Python installation for this project. Leave a working verified environment intact.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install --dry-run -r requirements-forecasting.txt -r requirements-backend.txt
```

Check that the resolver accepts both files. Stop on conflicts. With a compatible plan run the install and frontend lockfile restore.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-forecasting.txt -r requirements-backend.txt
.\.venv\Scripts\python.exe -m pip check
npm.cmd --prefix frontend ci --include=optional
npm.cmd --prefix frontend ls --depth=0
```

The [forecasting pins](../requirements-forecasting.txt) include Torch 2.11.0+cu128 and XGBoost 3.4.1. The [backend pins](../requirements-backend.txt) add FastAPI and Uvicorn. The older root `requirements.txt` belongs to earlier work. Do not install it over this environment. Use [package-lock.json](../frontend/package-lock.json) to reproduce the JavaScript tree. `npm ci` replaces an existing local dependency directory.

Optional activation for this terminal is `.\.venv\Scripts\Activate.ps1`. Type `deactivate` to leave it. All guide commands work without activation. In VS Code install the Microsoft Python extension if needed, press **Ctrl+Shift+P**, choose **Python: Select Interpreter** and browse to `.venv\Scripts\python.exe`.

## Enable video processing

Recorded playback and saved features can be reviewed before this step. The [registry](../outputs/camera_registry.csv) contains seven usable recordings and an empty entry. Preserve the original `data/videos/` filenames. The worker checks the exact Road_01 bytes.

Use the [vision overlay](../requirements-vision.txt) with the existing environment. The isolated worker adds these wheels to its own process. TorchVision 0.26.0+cu128 matches the base Torch build. Run the second install only for an empty target after the resolver check succeeds.

```powershell
.\.venv\Scripts\python.exe -B -m pip install --dry-run --only-binary=:all: -c requirements-forecasting.txt -r requirements-vision.txt
if ($LASTEXITCODE -ne 0) { throw 'Resolve vision conflicts first' }
if (Test-Path backend/.vision) { throw 'Check the existing overlay first' }
.\.venv\Scripts\python.exe -B -m pip install --target backend/.vision --no-deps --only-binary=:all: -r requirements-vision.txt
.\.venv\Scripts\python.exe -B -m pip check
```

Restore the verified weight from your authorized copy or use the [worker's documented Ultralytics release](../backend/vision.md). Check the digest before launching a job.

```powershell
New-Item -ItemType Directory -Force models/vision | Out-Null
if (!(Test-Path models/vision/yolo11n.pt)) {
    curl.exe -fLsS https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt -o models/vision/yolo11n.pt
}
$hash = (Get-FileHash models/vision/yolo11n.pt -Algorithm SHA256).Hash
if ($hash -ne '0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1') { throw 'Unexpected YOLO weight' }
```

## Verify the installation

```powershell
.\.venv\Scripts\python.exe -B -m src.forecasting.verify_freeze
.\.venv\Scripts\python.exe -B -m tools.verify_phase8a
npm.cmd --prefix frontend run build
```

Expect the 234-file freeze, model loading and synthetic checks to pass. The protocol verifier checks additional locked files. The build runs TypeScript before Vite. Neither command starts the final evaluation.

Optional developer checks from the root, with both servers stopped and ports 8000 and 5173 free

```powershell
.\.venv\Scripts\python.exe -B -m pytest backend/tests -q -p no:cacheprovider -k "not real_worker_isolation_and_reports"
Push-Location frontend
try { node verify-api.mjs } finally { Pop-Location }
```

The connectivity script needs the restored runtime and Google Chrome installed for Playwright's Chrome channel. The optional video processing mode produces local job outputs. Limit discovery to the intended tests. Archived research instructions have broader data requirements.

## Start and stop

In terminal 1, run one server process and leave it open.

```powershell
.\.venv\Scripts\python.exe -B -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

After startup finishes, open terminal 2 at the project root.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health
Invoke-RestMethod http://127.0.0.1:8000/api/system
npm.cmd --prefix frontend run dev
```

Look for `ok`, 207 sensors, 72 verified runtime files, no issues and both readiness flags true. This narrower startup inventory differs from the full research verification. Check vision separately. Open [the dashboard](http://localhost:5173/), [interactive API](http://127.0.0.1:8000/docs) or [machine-readable schema](http://127.0.0.1:8000/openapi.json). Keep `VITE_API_BASE_URL` unset for the standard local proxy.

Save Lab exports and let any clips finish. Press **Ctrl+C** first in terminal 2, then in terminal 1. On subsequent days reopen the repository in VS Code and repeat just these two startup blocks. Lab history is held in server memory. Completed video outputs live on disk.

## Verification scope

The documentation review checked installed Python packages against the three pinned lists, inspected the frontend lock and installed dependencies, exercised the existing application in Chrome and checked local checkout bytes against fingerprints. The clone recipe was checked with local Git objects. A fresh Windows installation, remote clone, archive extraction on another machine, external downloads and clean dependency resolution remain independent setup checks. No credentials or held-out files are required for the local demonstration.

[Diagnose a problem](TROUBLESHOOTING.md) · [Take the tour](USER_GUIDE.md)
