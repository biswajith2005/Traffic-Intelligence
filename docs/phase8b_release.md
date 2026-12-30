# TI-8A-v1 offline evaluation release

**Prepared and sealed.** There is no permission to open the holdout in this file or in the release manifest. Keep the [Phase 8A protocol](phase8a_evaluation_protocol.md) and its two false flags unchanged. See [Phase 8B verification](phase8b_runner.md) for prior validation exposure and benchmark limitations.

## Review before any access

1. Keep a trusted independent copy of the SHA-256 of `configs/evaluation/phase8b_release.json` from the preparation report. Compare against this value, never approve by simply reading a new hash from the working tree. Preserve exact file bytes including line endings, the reviewed code revision and local release files. Archive any source diffs separately with the review. The release pins the adapter, approved protocol lock, model registry, validation evidence, runner and complete inventory. The inventory binds all 207 IDs, placement plans and each of the packed 6,848-row schedules. The guarded Phase 8B verifier runs in a separate process. Preflight regenerates all schedules from permitted inputs and compares bytes before any unsealing.
2. Complete and independently review Phase 8A section 7, A01–A10, with the validation application and independent video. Include performance and accessibility evidence. Save the checklist outside version control with the command below **once**, then edit the copy. Record the actual reviewer's name, trusted lowercase release digest, and each check's real status, environment, command or manual steps, evidence path and ticket or review reference. Only mark a check `pass` after verification. Missing or failed checks block release. A named attestation records approval locally. The software checks completeness and consistency, cannot independently authenticate a reviewer or judge the evidence, and supplies no cryptographic signature. Retain the signed review externally.
3. Use the existing Windows virtual environment on the reviewed CPU, one worker, one Torch thread, batch eight, seed 42. Reserve a powered 16-hour session with sleep disabled, 35 GiB working space and 20 GiB free beyond that, at least 2 GiB available RAM and a 6 GiB process RSS ceiling. Prior validation projects about 11.79 hours including 270 paired comparisons. Leave time for audits and backups. There is no approved reduction.
4. Only after authorization, run a single foreground campaign under `outputs/final_evaluation/TI-8A-v1/release-01/`. The path is fixed. Keep this directory private, off the frontend and out of Git. Do not delete it to repeat an evaluation. Preserve approval and access receipts separately. Do not use interim results for development.

## PowerShell

Run this setup in each console. Replace the example variables with the independently retained release hash and actual reviewer matching the checklist. The CLI has no arbitrary dataset or alternate output argument.

```powershell
Set-Location 'E:\Projects\TrafficCongestionProject'
$env:PYTHONHASHSEED = '42'
$sha = '<trusted lowercase release SHA-256>'
$reviewer = '<reviewer name>'
$py = '.\.venv\Scripts\python.exe'
$consent = 'AUTHORIZE TI-8A-v1 release-01 HELD-OUT EVALUATION'
```

Safe checks and preparation only. The copy fails if a checklist already exists.

```powershell
Get-FileHash .\configs\evaluation\phase8b_release.json -Algorithm SHA256
& $py -B -m tools.final_eval preflight --release $sha
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed' }
[System.IO.File]::Copy("$PWD\configs\evaluation\acceptance.template.json", "$PWD\outputs\final_evaluation\acceptance.json", $false)
```

The following commands are for later independent execution. Start only after all approvals. The console must remain open. No Codex, API, Vite or GPU service is required.

```powershell
& $py -B -m tools.final_eval start --release $sha --reviewer $reviewer --authorize $consent
```

Monitor from a second console. Omit `--watch` for one read. Ctrl+C in the monitor exits the monitor alone.

```powershell
& $py -B -m tools.final_eval status --watch
```

Request a cooperative stop in a separate console. Wait for `paused` and the writer to exit. Do not force-stop the process. During initial preflight there is no campaign writer.

```powershell
& $py -B -m tools.final_eval stop
```

After diagnosing a technical interruption, under identical inputs, review and renew authorization. Never use this command after a scientific defect or unresolved data mismatch.

```powershell
& $py -B -m tools.final_eval resume --release $sha --reviewer $reviewer --authorize $consent --technical-interruption-reviewed
```

After a successful exit, rerun the audit independently. Retain the printed completion digest separately. This reads sealed outputs and approved dependencies only.

```powershell
& $py -B -m tools.final_eval verify --release $sha
if ($LASTEXITCODE -ne 0) { throw 'Results are not verified' }
```

## Execution and recovery

- The named acknowledgement, dated operator record, matching checklist, trusted release hash, frozen artifacts and input schedules must all pass. A Windows byte-range lock allows only one writer. The guard normally denies the reserved file and raw HDF5. A released session permits a single read-only open of the exact approved processed path. The adapter records first access and hashes the same bytes before decoding, checks the grid, timestamps, masks, sensor order and observed values, then supplies only historical measurements to the frozen inference routines. There is no pre-release dataset fingerprint. Compare the first receipt with trusted provenance if available. Keep the original storage reference immutable. Any discrepancy requires quarantine.
- All 6,837 origins in C001–C230 run in CSV order. The adapter calls the frozen inference, score, comparison and ledger functions. Its aggregation follows the verified summary loop with a held-out tag and cooperative checks. It retains 151 distinct prediction archives, recomputes metrics for 79 exact schedule reuses and tracks 270 comparisons. Continuous histories and episode boundaries survive batching. Resume checks approval, environment, input digest, truth, chain, schedule bytes, source identity, payload and pair seals. Incomplete staging directories are never treated as completed work. A gap or damaged checkpoint blocks continuation.
- `status.json` and `sessions.jsonl` show UTC, PID, session ID, phase, completed or audited counts, current origins, bytes and approximate remaining seconds. ETA starts with validation-based weights and adjusts to throughput within each stage. Paired and cell verification time, startup and final audits can extend it. Resources and requests are checked before conditions, every 32 batches, at scoring and pair boundaries. Scoring, hashing and atomic commits may delay response. Stop requests are session-specific. A cooperative stop or time/resource limit exits 75. Investigate all nonzero exits, including a stale writer. A resumed session repeats only unfinished work and checks completed results. Unresolved first access without a receipt, broken seals, code defects or changed inputs require documented review. Do not remove or repair seals to force a resume.
- `conditions/run.json` binds input, truth, runtime and approval. Each cell holds metrics, a packed schedule and a chained seal. Unique cells retain predictions. `pairs/`, `seed_summary.csv` and `summary.json` under `conditions/` hold matched comparisons and aggregate results. `complete.json` binds the final ledger and summary. Verification rehashes referenced payloads and validates all ordered cells and pairs, including support reconciliation. It checks integrity, without recomputing predictions. Preserve the logs, external approvals and independent completion hash. The application acceptance report, publication tables, figures and scientific interpretation remain separate deliverables.
- Preparation tests use `& $py -B -m pytest tests/final_eval tests/phase8b -q -p no:cacheprovider`. Never use unrestricted test discovery for this gate.
