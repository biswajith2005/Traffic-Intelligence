# Phase 8B | Offline evaluator preparation

**Validation only.** The [Phase 8A design](phase8a_evaluation_protocol.md) and original model registry remain authoritative. These artifacts demonstrate runner readiness on development observations. They confer no permission to open the reserved file. No held-out fingerprint or held-out performance is included.

## Reproducing the checks

Use the existing Windows environment from the repository root. No package changes are required. Retain the checked-in files with their exact byte sequences. Keep the recorded runner digest separately. Each new run needs an unused ID in the commands below. The runtime and system clock can vary.

~~~powershell
$env:PYTHONHASHSEED = '42'
.\.venv\Scripts\python.exe -B -m tools.phase8b verify
.\.venv\Scripts\python.exe -B -m pytest tests/phase8b -q
.\.venv\Scripts\python.exe -B -m tools.phase8b inventory
.\.venv\Scripts\python.exe -B -m tools.phase8b benchmark --run-id timing-repeat
.\.venv\Scripts\python.exe -B -m tools.phase8b rehearse --run-id sample-repeat --count 64
.\.venv\Scripts\python.exe -B -m tools.phase8b validation --run-id matrix-repeat --count 9
~~~

Check each exit code before proceeding. The CLI installs the existing file-open guard before importing model modules, verifies the design lock and 234 fingerprints, and uses `ForecastSequences("validation", ...)`. Training inputs are accessed only for frozen provenance and the existing placement service. No model fitting API is invoked. The inventory action uses the planned number of time steps and canonical IDs to build artificial masks. It needs no observations from the reserved period. The CLI accepts no dataset, arbitrary path, model, threshold or seed overrides. This is application-level protection, not an OS sandbox.

- `verify` checks dependencies and the runner seal without forecasting. The runner seal is SHA-256 of the sorted, compact JSON mapping of relative source names to file hashes. The original design lock independently pins models, the underlying network and the app dependencies.
- `inventory` writes or checks the deterministic full-length design masks and inventory under `outputs/phase8b/runs/masks`. The packed format is row-major, 207 canonical columns, little bit order, with the last byte padded if necessary. Hashes identify the grids, not the traffic. The compact evidence records the plan digest for independent regeneration.
- `benchmark` performs parity and timing only on validation. `rehearse` runs a representative 12-cell subset. `validation` iterates all 230 design rows. Both use a contiguous validation slice specified by zero-based `--start` and `--count`. Test-sized masks in the inventory are never used as validation inputs. Short runs use the relevant slice of a continuous validation-sized schedule generated from the same specification. These schedules can differ because the random generator consumes columns over the entire requested period.
- Use `--seconds N` to set a soft computation deadline after startup. The runner checks at condition boundaries, every 32 inference batches, before and after scoring and before each comparison. A single operation can finish after the deadline. If interrupted, investigate the log and use the identical command with `--resume` and a new time allowance. No automatic scientific retry. Keep one process per run. A resource stop returns a nonzero exit code by design.

## Computation and stored evidence

1. `protocol.py` reads the frozen matrix, uses Member 3's placement service and schedule generator, and monitors RSS and Windows memory and disk counters. Run one condition at a time. Preserve the original booster thread parameters and one PyTorch CPU thread. The existing `FrozenStack` uses CPU. Resource stops enforce 6 GiB maximum process RSS, 2 GiB minimum available RAM and 20 GiB minimum free disk. Check available space against the total projection separately before a long campaign.
2. `predict.py` supplies 12 visible historical steps and the known calendar to inference in batches of eight. Tree features use the same external schedule. The last batch can be shorter. Immutable truth is built separately with the existing integrated target utilities. Every origin uses the same ordered site columns. All-absent histories use the same Historical Average neural fallback. Availability, abstentions and conditional applicability remain distinct.
3. `scoring.py` accumulates original-unit speed sums and severity confusion counts in batches. It retains compact arrays for one condition, or two proposed sides for paired reports. Exact probability ranks, duration medians and whole-window episode attribution require cross-batch information. The approach is bounded by split length and a single condition, rather than by the number of experiments. No expanded 230-condition feature tensor is created. Episodes use the full known validation partition for boundaries, with only requested origins eligible to alert.
4. `run.py` binds run identity to code, environment, data, truth, model manifest, selection and exact schedule shape and bits. Each committed directory contains `schedule.bits`, `metrics.json`, `done.json` and `seal`. The first occurrence of a prediction key stores lossless `predictions.npz`. Later occurrences refer to that source. Control outputs are kept only on the comparison arm. Reuse rechecks the source hash and exact mask bytes. Costs, placement, failure counts, subgroups and scores are recomputed for each logical row. NPZ keys use task and model separated by a colon. Read them with NumPy and `allow_pickle=False`.
5. Cell staging directories are renamed only after writing data and checksums. The seal chain starts at `run.json`. Resume verifies the identity and completed prefix in order, including every output digest. Missing intermediate checkpoints, changed inputs and damaged files fail closed. Uncommitted staging directories are ignored. Keep them for diagnosis. Resume recomputes only the interrupted condition and later missing work. Pair files have their own seals. Checksums detect drift, not malicious replacement of an entire archive.
6. `reports.py` emits `summary.json`, `seed_summary.csv`, matched `pairs/*.json` and individual pair seals. The ledger in `progress.jsonl` records execution, stops and reuse. All these files live in `outputs/phase8b/runs/validation/<run-id>`. The existing repository ignore rule for `runs/` applies. Archive that directory separately if required. Compact verification evidence lives in `outputs/phase8b/` outside the ignored directory.

### Reading the output

Keep cell IDs attached to all values. `speed_severity` contains a pooled row and six individual horizons. The matrix order is Low, Medium, High. Conditional onset, joint onset and current state have separate records. In model comparisons, `issued` uses a model's own predictions, `paired:<control>` uses the shared issued rows with that control and `all_common` means all methods within that task. A zero denominator is null. Check counts and class support before interpreting any metric. Undefined discrimination metrics include a reason. `system` adds missed abstaining positives and silent negatives to the decision counts. Episode leads represent earliest alerts per episode. Coverage is always reported alongside efficacy. A zero-alert method has undefined precision.

The seed summary keeps the original seed-42 panel separate, stores the number of unique schedules and reports contributing count, mean and sample SD. The signed primary MAE contrasts are in the summary. Pair reports compare deployment methods within intact budgets, consecutive budgets within method, and each failure against the intact deployment at the same budget and seed. For joint visible and joint hidden subgroups both sides must have that external status. Interpretation of simulated placement and all scientific limitations in Phase 8A still apply.

## Verification record | 30 December 2026

[Runner seal](../outputs/phase8b/runner.json) · [Machine-readable measurements](../outputs/phase8b/verification.json)

| Evidence | Result |
|---|---|
| Runner mapping SHA-256 | `dad4b225353e867c40449ea163e12d25acd03ad04c0bd7561d2ebc64ebebf13d` |
| Verification JSON SHA-256 | `0d21a512254dea86bc9882ce6bb350024cf6caf1659cbb86dad9b8d104c28141` |
| Design schedule inventory SHA-256 | `adb8eb39c9b287abf4d77129ef39f99de1d29e066ef644a661dd9cb778f185ab` |
| Design, model and environment checks | 24 design dependencies, 234 original fingerprints, 29 registry entries and ten pinned packages passed |
| Synthetic checks | 12 passed, including corrupted archive rejection, schedule continuity, eligibility, classification, duration, ranking, lead and episode fixtures |
| `grid-9` | All 230 conditions, validation origins 0–8, batches 8 and 1, 151 distinct prediction sources, 79 reuses, 270 paired comparisons |
| Interruption | A deliberate seven-second limit stopped C009 with a nonzero status. Eight sealed cells were verified in a new process and C009 was recomputed. The resumed run exited successfully. |
| Independent reconciliation | All per-file digests, cell order, seals, comparison digests, common target hashes and visible plus hidden speed counts passed. Reused proposed speed, state, risk and duration rows matched their respective sources. |
| `verified-paired` | 12 representative conditions, first 64 validation origins, three reuses, eight pair timings |
| `verified-benchmark` | 12 batched versus single-origin parity checks and nine uncached timing trials |

The parity checks used validation indices 0, 2630 and 3410 with C001 full, C003 half hidden, C005 complete outage and C103 random dropout. Index 2630 exercised an actual missing-history fallback. Exact decisions, fallback flags and proposed severity labels agreed. Numeric comparisons passed the frozen combined criterion |difference| ≤ 1e−5 + 1e−6 × |reference|. Maximum absolute difference over all numeric comparisons was 0.000030517578125. It occurred in C003 at index 0. This is tolerance parity, not bitwise identity. Perturbing unavailable speeds left the direct stack's speed array and three prediction tables unchanged. The panel controls were also compared to single-origin calls. Validation benchmark speed metrics and confusion counts were checked against the original direct functions.

### CPU and storage plan

Measurements use the existing Windows environment on an i5-11400H with approximately 15.73 GiB usable system RAM. The 4 GiB RTX 3050 was unused. After eight warm-up origins per scenario, three trials covered all 64 consecutive origins without cross-repeat prediction reuse. Seconds below exclude model startup and the separate schedule inventory build.

| Validation input | Stack median | Stack slowest | Incremental controls median | Panel scoring median |
|---|---:|---:|---:|---:|
| Full | 1.500 | 1.532 | 0.841 | 0.405 |
| Half hidden | 1.483 | 1.484 | 0.824 | 0.475 |
| All unavailable | 1.521 | 1.540 | 0.799 | 0.179 |

- Peak measured RSS in the benchmark and paired rehearsal was 0.88 GiB. Minimum free RAM in the benchmark was 4.70 GiB. Full-length arrays, sorting and pair processing will require more memory. These short runs do not establish full-length peak usage.
- The frozen slowest-rate formula gives 12.78 hours for inference, cell scoring and estimated I/O before reuse. Removing the repeated stack calls for 79 identical grids reduces this to approximately 9.17 hours. The slowest of eight 64-origin pair measurements was 0.327 seconds. Scaling it by 270 comparisons and 6,837 / 64 adds 2.62 hours. Approximate total is **11.79 hours with reuse** or 15.40 hours without. These are projections. Nonlinear ranking time, repeated integrity reads, disk contention, Windows scheduling, thermal throttling and interruptions can change them.
- Uncompressed arrays plus metric rows project to 24.54 GiB. Allow 35 GiB of working storage for arrays, paired reports, schedules, headers, checksums and staging, plus the 20 GiB free-space floor. Approximately 138 GiB was free during preparation. Backups need separate capacity.
- Retain all 230 rows. Plan a 16-hour powered session with resumable checkpoints and recheck free resources before release. There is no evidence requiring a smaller scientific design. If operational constraints arise, split wall-clock sessions at verified boundaries, keeping every condition and every origin. Any actual reduction would require a separately approved design amendment while the holdout remains sealed.

### Release boundary

No held-out scores, deployment rankings or research conclusions are supplied. The executable deliberately has a validation-only data adapter and validation-size checks. The underlying batching and metric code is reusable, but a future authorized split adapter, review of the launch manifest and separate release authorization are still required. The application acceptance suite, final plots and publication tables are separate from this runner rehearsal. The dry runs do not change frozen models, the baseline 0.120 decision, the raw 0.119 decision or the approved design.
