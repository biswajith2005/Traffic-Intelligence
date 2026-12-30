# Traffic Intelligence | Final evaluation protocol

**TI-8A-v1 · 30 December 2026 · Design frozen, execution closed**

The decision record is [protocol.json](../configs/forecasting/phase8a/protocol.json), the exhaustive [cell list](../configs/forecasting/phase8a/cells.csv), this document and [SHA256SUMS](../configs/forecasting/phase8a/SHA256SUMS). Treat all four together. Any discrepancy blocks execution. This is a local integrity snapshot. Retain the digest of SHA256SUMS independently with the supervisor. No file permissions or existing freeze records are changed.

The design uses integration revision `1e573c17ba1b3c65f74cdf3ef86165e37ad1f3e9` and the [original model freeze](forecasting_model_freeze.md). The new placement design records the integrated 207-site protocol separately from the earlier pending-placement note. Archive both histories. Synthetic corridor results remain separate. The protocols use simulated camera locations and costs. No assumption of physical fields of view, synchronized video or validated multimodal fusion is allowed.

## 1. Decisions before unsealing

1. **Phase 8A only.** Check specifications and hashes. Never open, stat, hash, enumerate or preview the held-out file in this phase. No raw HDF5 access. No experiments, fitting, threshold searches, new calibration, feature changes or inference runs in this phase.
2. **Later engineering gate, still sealed.** On separate authorization, implement a standalone offline runner and scorer in a new location. Review against this protocol on synthetic fixtures and validation only. Pin their source, runtime environment, deterministic placement IDs and complete schedules in a separate signed-off run manifest before accessing test. Keep both access flags in this design false permanently. An implementation hash or changed flag alone cannot grant permission.
3. **Release gate.** Require explicit authorization to evaluate the holdout, a trusted copy of the design digest, matching model and dependency hashes, passing acceptance checks, a documented resource budget and a new empty output directory. Record reviewer, UTC timestamp and scope. A deviation requires a versioned amendment and renewed approval before unsealing. No post-access revision of the primary questions.
4. **One evaluation campaign.** After release only, fingerprint the approved processed file before loading it. Record size and SHA-256, compare with trusted provenance if available, and retain a read-only copy or storage reference. There is no Phase 8A test fingerprint. Do not regenerate missing data. Quarantine mismatches and stop. No returning scores to model development, selecting favorable seeds or revisions, or running unplanned variants.

Earlier preprocessing and target construction documented split dimensions, missingness and aggregate target distributions, including test summaries, in [forecasting.md](forecasting.md). The holdout is reserved for model scoring. Describe this prior descriptive exposure. Training informed references, imputation, scaling, historical priors and placement weights. Validation informed checkpoint selection, calibration, dropout experiments, warning policy and thresholds, and application demonstrations. Those results cannot substitute for final performance.

### Primary questions

Use signed differences in pooled MAE (mph), left minus right. Negative favors the left method. Publish every result regardless of direction.

| Question | Prespecified contrast |
|---|---|
| Full-network trade-off | Dropout attention minus original attention, C001, overall |
| Inference without local inputs | Same difference on hidden locations under archived 50% masks, mean paired delta across seeds 101–105 |
| Deployment at 5,200 units | Greedy minus random and greedy minus uniform, intact overall, paired by seed |
| Cost of losing half the installed sites | Fixed 50% minus intact, within each algorithm at 5,200 units, overall, paired by seed |

Other outcomes, including all six individual leads, are prespecified secondary results. Report warning utility alongside speed and cost. No post hoc composite score, winner selection, optimization, significance test or claim of causal benefit. There is no minimum research accuracy needed to pass software verification.

## 2. Population and causal inputs

These are design expectations from the existing chronology, to be checked only after release. Use the processed METR-LA test partition alone for prediction and truth. Use the already frozen ordered sensor metadata, scaler and positive training-only 95th-percentile free flows. Obtain deployment weights before unsealing using training data only.

| Quantity | Expected value |
|---|---|
| Rows in dataset clock | 6,854 × 207 from 2012-06-04 04:50 to 2012-06-27 23:55 inclusive |
| Forecast origins | 6,837 from 2012-06-04 05:45 to 2012-06-27 23:25 inclusive |
| First and last targets | 2012-06-04 05:50 and 2012-06-27 23:55 |
| Sampling | Five-minute grid, chronological stride one, no timezone conversion |
| Input and output | (B,12,207) mph and Boolean masks, (B,6,207) mph at +5, +10, +15, +20, +25, +30 minutes |
| Per condition before exclusions | 1,415,259 sensor-origins and 8,491,554 sensor-origin-lead cells |

Use `ForecastSequences` and `TargetSequences` semantics. For zero-based origin index i in 0…6836 the last input row is t = i + 11. Read inputs i…t and score t+1…t+6. No overlap across splits. Reject duplicates, gaps, ID permutations, extra or missing rows, misaligned timestamps or nonbinary masks. Do not trim gaps, resample or substitute validation history. Input values at imputed positions, including prior-split carry-ins, remain masked.

Keep truth immutable in a scoring process or equivalent isolated stage. Build ground truth once from the unhidden original mask and finite positive speeds. Hash ordered keys, eligibility and targets by task. Require identical pre-subgroup truth hashes across conditions. Inference receives historical values, genuine historical masks, known clocks, canonical IDs and the external schedule only. Controls requiring a sequence object must use causal methods only. Check by perturbing future and hidden values on fixtures before release. Never use imputed targets, hidden current state, real recovery times or future observations as features.

Let A be deployed AND online. Visible group membership is A[t,s], hidden is its complement, including both undeployed and failed sites. Effective observation is A AND original observation AND finite positive mph at each historical step. Count visible-but-missing, unselected and failed separately. Pass the full 12-step mask before feature extraction. Temporal recovery may make prior readings visible even when the latest one is hidden. A completely missing origin row alone does not trigger network fallback. Require zero usable observations anywhere in the full 12 × 207 history.

## 3. Frozen experiment matrix

Every logical cell uses every origin. The CSV order is authoritative. A logical cell may have multiple methods. It is not an independent data sample.

| Cells | Design | Scope |
|---|---|---|
| C001–C020 | Five seed-42 reference masks and 15 additional partial masks | Proposed models and controls |
| C021–C095 | Five budgets × three placement methods × five seeds, intact | Proposed FrozenStack |
| C096–C230 | One budget × three methods × five seeds × nine faults | Proposed FrozenStack |

**Network masks.** Read exactly the registered `gru_attention_dropout/availability.csv` columns named in the CSV. Require canonical IDs and equality with Task 8 for seed 42. Hidden counts are 0, 52, 104, 155 and 207 for nominal 0/25/50/75/100%. Additional seeds 101–105 cover 25/50/75% only. These are fixed external masks across time. Report seed 42 separately from the five-seed summaries. They are independent of the budget experiment.

**Budget design.** Use `backend.app.placement.PlacementService` with Member 3's existing greedy cost-benefit, seeded random and uniform spatial ordering. One camera candidate per canonical sensor coordinate. Costs are 80 installation plus 20 first-year maintenance in simulated units. Coverage is identity only. Weight = (Medium count + 2 × High count) / (2 × genuine training count) per sensor. Use existing spatial projection, ranking, ordering and tie behavior. Take the first floor(budget / 100) sites and restore canonical order. Use seeds 42, 43, 44, 45 and 46 for all methods. Keep matched seeds across budgets.

| Budget | Sites | Installation | Maintenance |
|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 |
| 5,200 | 52 | 4,160 | 1,040 |
| 10,400 | 104 | 8,320 | 2,080 |
| 15,500 | 155 | 12,400 | 3,100 |
| 20,700 | 207 | 16,560 | 4,140 |

Record ordered IDs, achieved count, spend, remainder, count coverage, selected weight / total weight, mean online fraction of the network and effective readings. Faults do not refund money. Weight is a design proxy. Plot achieved errors, detection, false alarms and abstention versus budget separately. Compare cost-matched methods on overall network outcomes. The visible and hidden populations change with placement, so subgroup differences across methods are descriptive. Also give pairwise results restricted to jointly visible or jointly hidden keys. Zero budget and complete outage must agree on proposed predictions. Full budget must reproduce C001.

**Failures.** At 5,200 units pair each run with its intact deployment. Use `backend.app.robustness.schedule` and Member 3's failure functions with a separate offline configuration carrying 6,837 windows. Keep API validation caps unchanged. Construct one continuous 6,848 × 207 Boolean time grid from the first history row through the final origin. Use rows i…i+11 per window. Never reseed per batch or concatenate independent short runs. Generate the seed with the exact NumPy expression in protocol.json. Pair by canonical deployed column position across methods. The physical identities can differ.

| Scenario | Locked operation |
|---|---|
| single / multiple | Disable the first 1 / 2 selected IDs in the seeded permutation for the entire interval |
| important | Disable the existing training-weight leave-one-out priority choice throughout |
| fixed25 / fixed50 / fixed75 / fixed100 | Disable 13 / 26 / 39 / 52 of the 52 deployed sites throughout, using the same permutation prefixes |
| dropout | Existing random dropout with independent 25% failure probability per deployed site-step |
| intermittent | Existing burst generator, 4% start probability per eligible step, eight five-minute steps, truncate at end, at least one online step between bursts |

Report actual failed site-steps, fractional realized outages, mean and range of online counts and fallback windows. Store bit-packed masks with shape, byte order, bit order and identifiers. Compare hashes across repeated generation before unsealing. Do not extend the partial-budget failure findings to other budget levels.

## 4. Methods, denominators and metrics

Use the frozen loaders and pure inference/scoring functions. Never run training, calibration, policy-selection or validation-report entry points on the holdout. Report overall, visible and hidden results for every applicable outcome. Report per-cell, per-method candidate count, genuine eligible count, exclusions by reason, valid predictions, fallback count, abstentions, coverage and event support. Use exactly the same keys within comparisons.

For methods that legitimately abstain, show each method on its own issued population plus paired scores of the proposed method versus each comparator on the intersection of valid predictions for the same known targets. Also report the all-method intersection where nonempty. Never hide poor coverage through these intersections. For budget and failure contrasts use the same rule across paired conditions. Identify structurally inapplicable endpoints separately. An empty group, zero denominator or undefined metric is null with a reason, never an invented zero. Require finite outputs wherever the contract promises them. Errors in alignment, probabilities outside [0,1], unexpected missing predictions or failed model calls block that cell. Do not drop failures.

### 4.1 Speed and severity

Compare Historical Average, `XGBoostForecast`, ordinary GRU, original GRU with masked attention and dropout-trained GRU with masked attention. Explicitly select the dropout checkpoint. Historical Average uses only calendar and training statistics. Keep XGBoost's native missing-feature handling, including the all-missing diagnostic. Wrap ordinary GRU in the same Historical Average outage path as both attention models per Task 8. Label fallback predictions separately. The integrated system always uses Historical Average speed and derived severity on a network outage.

Use original mph, float64 reductions and `masked_metrics`. Pool all genuine sensor-origin-lead observations and report each lead separately. Each valid timestamp can contribute at different leads. Never average batch RMSEs. For error e = prediction − truth, MAE = mean |e|, RMSE = sqrt(mean e²), MAPE = 100 mean |e/truth| on positive targets. Report MAPE count, near-zero sensitivity and negative predictions. Keep unrounded mph for scoring.

Apply `predict_severity` to each method. Floor finite negative predictions at zero for severity only. Divide by frozen per-sensor free flow. Low = 0 for ratio ≥ 0.75, Medium = 1 for 0.50 ≤ ratio < 0.75, High = 2 below 0.50. Unknown = −1 is excluded from genuine truth. These are project definitions. Output 3 × 3 confusion counts with truth rows and prediction columns in 0,1,2 order, accuracy, balanced accuracy (mean recall for supported classes), per-class precision/recall/F1 and support, macro F1, support-weighted F1 and High recall across all valid High targets. For fixed three-class macro F1 use 2TP/(true support + predicted support), contribution zero for absent-both classes as in the lab, explicitly flag them. No evaluable rows gives null. Report Medium ↔ High errors separately.

### 4.2 Remaining duration

Use `remaining_duration` once across the entire split. A genuine Medium or High origin is active. Measure minutes to first observed Low after uninterrupted active readings, including beyond 30 minutes. A gap before recovery makes the duration unknown. An uninterrupted active suffix at split end is right-censored. Report each count separately, including unknown origins and inapplicable Low. Never impute recovery or score censored/unknown minutes as zero.

Compare Task 10 historical means and XGBoost via `DurationModel.load`, first predicted Low from dropout attention, and `CoverageDuration`. Controls require genuinely visible active states. Apply the trajectory conditional on activity where the network has history and the visible state is not Low. No Low in six valid active predictions gives a beyond-horizon flag, no exact minutes. Do not use hidden truth to decide whether estimates are issued.

On completed, truly active origins report exact-minute coverage, MAE, RMSE, median absolute error and mean signed error for all, Medium, High and durations (0,30], (30,60], (60,∞). Include paired exact-duration counts. Use unrounded conditional minutes even when estimated inactive. Do not multiply by the probability of activity. For recovery by 30 minutes, positive means confirmed recovery within six steps, negative means all six remain observed active. Exclude ambiguous paths. Compare estimates ≤30 against longer or explicitly beyond-horizon outcomes. Report confusion, precision, recall, F1, accuracy and coverage.

Separately score the Medium-or-High state probability on genuine known origins with the probability metrics below and classification at ≥0.5. Break out inferred state versus directly observed state, and true active cases flagged active / all active cases. Report delivered duration coverage requiring a positive activity decision and a finite estimate among completed true active cases. State uncertainty, complete-case selection and long-duration errors limit interpretation.

### 4.3 Onset risk and calibration

Use `warning_labels`. At a genuine Low or Medium origin, any confirmed High in the next six steps is positive even with intervening gaps. Negative requires six known non-High observations. Otherwise the event is unknown. For a genuine High origin, new onset is ineligible and the joint event is zero. An unknown origin or unresolved eligible future is excluded from binary truth.

| Prediction | Scoring population |
|---|---|
| q, High now | All known origin states, with estimated-only results separated |
| c, onset conditional on current non-High | Eligible origins with resolved outcomes |
| j = (1 − q)c, non-High now and onset | Resolved eligible outcomes plus already-High origins |

Observed High fixes q = 1 and j = 0 with c undefined. Observed Low/Medium fixes q = 0. Hidden/absent measurements require inferred state. Report the frozen calibrated coverage-aware probabilities as primary. Compare raw coverage-aware heads without recalibration. For c and j compare `OnsetModel` global frequency, smoothed historical frequency and calibrated XGBoost under their original observable-state restrictions. Set j to zero only for an observed High control, never an unknown state. No control q is inferred from onset. Do not score deterministic warnings as probabilities.

Use `evaluate_probability.scores` with exact probability ranks. Report population and issued prevalence, mean prediction, non-interpolated average precision (primary discrimination metric), ROC-AUC, Brier mean squared probability error, natural-log binary log loss using pinned scikit-learn float64 behavior, and expected calibration error. ECE uses ten equal-width bins [0,.1) through [.9,1] and the count-weighted mean absolute difference of mean prediction and event rate. Include reliability counts, empirical rates, mean probabilities, PR and ROC curves. AP and ROC-AUC require both classes. Show rare-positive support and calibration by availability. These are origin-level outputs, scored once per 30-minute window.

### 4.4 Early warnings and episodes

Use `CoverageWarning.load` and its stored stateless raw threshold. At observed Low/Medium alert if raw c ≥ 0.119. At unobserved origins alert if raw j ≥ 0.119. Keep estimated existing High risk separate from an observed High status. Observed High gives already severe and a valid no-new-alert decision. No usable network history means speed fallback and abstention for risk, duration and warning. No cooldown, confirmation or duplicate suppression. Never compare calibrated proposed probabilities to 0.119.

Use the Improvement 5 reference semantics. Silent baseline issues no alert with usable history. Historical frequency uses ≥0.160 and calibrated XGBoost ≥0.120 at visible eligible states, with observed High excluded from new alerts and missing states abstaining. Original and dropout trajectory references alert on any predicted High unless currently observed High. Silent and trajectory references abstain on network outage.

Primary system population is the known joint outcome. Also report known eligible-only results and matched issued subsets. Report TP, FP, TN, FN among decisions, abstentions split by positive/negative truth, warnings with unknown truth, total alerts, false onset alerts on actually High origins including hidden sites, and coverage. Precision = TP/(TP+FP). Report issued-only recall and system recall = TP/all known positives including abstained positives. For system binary rates count no issued alert as no detection, adding abstained positives to FN and abstained negatives to TN. Keep the original abstention counts. Give F1 and F2 using (1+β²)TP / ((1+β²)TP + β² FN + FP), FPR, FNR, and 1,000 FP / all known outcomes. Report each corresponding issued-only rate with its own denominator. No alerts implies undefined precision.

Use `first_high` and `episodes` from `evaluate_early_warning` on complete ordered sensor series. Window lead is minutes to the first genuine future High. A gap before that High makes timing uncertain. Count confirmed positives but exclude uncertain times from exact lead summaries. A unique episode is a maximal contiguous High run for one sensor, bounded on both sides by known non-High states. Unknown boundaries or split-edge runs are ambiguous. Report them separately. Require at least one gap-free eligible evaluated origin 5–30 minutes before onset whose first High is that start. Report bounded runs without such an origin. Never merge across gaps or reset at batch or midnight boundaries.

Count each evaluable episode exactly once. Assign its group by external availability at min(start − 1, last evaluated origin), consistent with the integrated lab. Count detection if any qualifying origin alerted. Use the earliest qualifying alert (maximum lead). Report evaluable, detected, missed, recall, repeated episodes, extra alerts beyond the first, and episodes with no issued opportunity. Report window and episode leads separately with count, mean, median, minimum, maximum, histogram and fraction of detected episodes warned at least 5/10/15/20/25/30 minutes ahead. Also give detections ≥15 minutes / all evaluable episodes. Pair lead differences only for jointly detected episodes and publish each method's missed count.

## 5. Reporting and uncertainty

Store integer numerators and denominators before rounding. Pool within a single condition, then compute arithmetic means and sample SD (ddof 1) across its five designated seeds, equally weighted. Report each seed and number contributing. Compute paired differences before summarizing and use only defined pairs. Never substitute an unpaired score, pool seed 42 panel results with seeds 101–105, or pool repeated outcomes as independent evidence. Report deployment-seed summaries separately from archived masks. For a repeated identical schedule, disclose the unique schedule count. A deterministic result repeated five times provides one configuration. Fewer than two defined values gives null SD.

Report count reconciliation (visible + hidden = overall for additive counts), null reasons, paired overlap fractions and signed changes. Display two decimals for speeds and minutes, four decimals for probability scores and one decimal for percentages. Preserve full precision in machine-readable tables. All contrasts are descriptive on this time block. Overlapping histories/targets, spatial dependence, few seeds, deterministic rankings and repeated deployments preclude treating individual rows as independent replicates. Avoid generalization beyond this network, period and simulated design.

## 6. Resource and execution plan

Hardware inventory at preparation was an Intel Core i5-11400H with 12 logical processors, 15.73 GiB usable RAM, an RTX 3050 Laptop with 4,096 MiB VRAM and driver 621.01, and about 138 GiB free on E. Available RAM was approximately 5.8 GiB at inspection and will vary. Use the existing Python 3.12.10 forecasting environment and pinned packages. No GPU is required. `examples.member3_forecasting.FrozenStack` explicitly loads CPU models. Keep CPU as the reference device, including controls, with evaluation mode and gradients disabled. Keep stored model parameters, one torch thread, one worker process, zero loader workers, batch eight with a final partial batch. Set Python, NumPy and Torch seeds to 42 and fix PYTHONHASHSEED=42 before launching. Record actual native library thread settings, OS and package versions. Do not switch precision, hardware or batch size after release.

- At most 1,572,510 logical stack origins across 230 cells before exact reuse, plus panel controls. There are 1,953,057,420 logical speed cells for one prediction series alone. One condition's float32 speed tensor is approximately 32.4 MiB. Never concatenate all runs or expand the entire tree feature matrix. Use XGBoost's batch generator and slice matching histories. Keep compact per-condition probability vectors for exact ranking and duration errors for medians. Spill only within the protected run directory. Use whole-series episode accounting after batches.
- Before release, benchmark validation only, using the first eight origins as warm-up, then three runs of 64 origins starting at zero for full coverage, seed-42 50% and complete outage. Measure stack, incremental control cost, schedule setup, scoring and I/O separately with no cross-repeat cache. Record median and slowest elapsed seconds, peak working set, CPU use and disk. Conservative planning seconds = 1,572,510 × slowest stack-plus-scoring seconds/origin + 136,740 × slowest incremental panel seconds/origin + measured setup and I/O scaled to 230 cells. At hypothetical 10/25/50 stack origins per second the stack alone would take 43.7/17.5/8.7 hours. These are illustrations, not measured throughput or final results.
- Before each condition and every 32 batches check process RSS ≤6 GiB, available system memory ≥2 GiB and free disk ≥20 GiB. Stop safely if exceeded or if preflight projects insufficient disk. Reserve the benchmarked time. No truncation, ad hoc subsampling, reduced seeds or partial comparisons. Deduplicate only predictions having identical ordered schedule bytes, input and model digests, origins and runtime. Never carry a cached deployment label, subgroup assignment or cost into another cell. Preserve every logical record and its reuse source.
- **After release only**, run C001–C020, then C021–C095, then C096–C230 in order. Reuse existing loaders, `PlacementService`, schedule logic and scoring helpers through the future offline adapter. The FastAPI replay and Lab endpoints stay validation-only. The lab caps windows at 72 and evaluations at 2,160. Never repoint them at test or bypass their validation. Do not use the validation-only evaluation entry points, write into their report directories or change the frozen data guard.
- Persist each cell atomically after key, shape, count and finite-value checks. Log IDs, hashes, timing, peak memory, exit status and any failure. Resume a technical interruption only from the first incomplete cell under identical signed inputs, after verifying completed hashes. A nonzero process exit or partial report requires investigation. Never overwrite, silently rerun for better scores or release interim rankings. A scientific or code defect after access stops the campaign. Preserve the record, disclose exposure and require a documented decision before any rerun. Label any subsequent analysis with its actual exposure history.

## 7. Application acceptance gate

This is a future verification checklist, separate from research scoring. Use synthetic edge fixtures and the existing **validation-only** app with registered recorded footage. Never serve final-test examples, metrics or exports in the demonstration UI. Record pass/fail/blocked, command, environment, evidence path and ticket for each case. Any missing essential asset or unresolved functional failure blocks acceptance. No model-performance target is inferred from a UI check.

| ID | Workflow | Required observations |
|---|---|---|
| A01 | Freeze and startup | Locked hashes, all 234 existing fingerprints, 29 registry entries, ten pinned versions, 207 ordered IDs and coordinates. API health and readiness must agree with System Information. Exercise missing-service errors and retry without changing artifacts. |
| A02 | Overview and replay | Check first, last and index 2630 of 3,411 validation origins against the API. Verify timestamps, 12-step history, genuine masks, mean speed denominator, warning counts, play/pause/seek/reset, bounds, stale-response cancellation, map selection, bookmarks and tile-failure fallback. |
| A03 | Traffic Monitoring | Registry, playback, recorded feature agreement, unavailable source, invalid ROI rejection. In isolated job directories process the existing supported Road_02 45-frame fixture with the browser script's ROI. Verify progress, annotated video decoding, CSV and JSON, error isolation, input/output hashes and unchanged original records. Label image-plane speed in px/s and occupancy/queue estimates. Never feed the clip to METR-LA. |
| A04 | Traffic Forecasting | Compare direct frozen outputs with API and exported CSV/JSON for all six leads, 207 sensors and timestamps under full, partial and zero history. Verify severity boundaries, duration status, calibrated fields, availability and fallback. Require exact keys, classes, masks and missingness. Numeric absolute tolerance 1e−5 plus 1e−6 relative before UI rounding. |
| A05 | Early Warning Centre | Verify raw conditional/joint score choice, inclusive threshold, observed High, hidden High false alerts, abstention, filter counts, sensor drill-down, duration applicability, warning exports and episode deduplication fixtures. Perturb hidden and future readings in synthetic copies. Predictions must remain unchanged. |
| A06 | Camera Placement | Check all three algorithms, reproducibility, ID order, selected map markers, weights, spend and remainder at every budget plus a nonmultiple of 100. Reject negative and excessive requests. Apply, navigate, refresh and clear without altering genuine targets. |
| A07 | Robustness Lab | Test each failure type in bounded validation jobs, reproduce schedules, align overlapping 12-step histories, enforce job limits, verify progress, failed/expired states, exports and exact schedule restoration. Full outage must match Historical Average and show abstentions. Check errors and coverage against a small direct calculation. |
| A08 | Research Analytics | Verify saved model metrics, original mask counts, placement report hash, seed and subgroup filters, no-evaluable rows and study provenance. Study browsing must leave active replay untouched until a run is applied. |
| A09 | Complete workflow | Select sensor, time and horizon, apply placement, inspect forecasts and warnings, replay a failure, refresh and export, then clear it. Check the same IDs, time, horizon and mask throughout. Switching to independent video or saved research must not imply a shared clock. |
| A10 | Accessibility and performance | Chrome at 360, 768, 1280 and 1440 px. Test all eight routes, labelled controls, keyboard-only workflow, focus return, skip link, dialog Escape, reduced motion, readable provenance and no page overflow. Allow intentional inner table scrolling. Check API loss, empty states and recovery. No uncaught browser errors. Production build and type checks must exit zero. |

On validation record startup time, first forecast, 30 sequential distinct warm forecast requests for origins 1–30 after warming origin 0, then 30 repeats of the last request. Record median, nearest-rank p95, maximum, errors and cache state for each series. Measure the replay request chain against the existing ten-second UI timeout. No timed-out request or stale frame is acceptable in this controlled run. Separately record lab completion and vision processing times without promising real-time operation.

### Commands and evidence

Only the first command is for Phase 8A. Run from the repository root in PowerShell.

~~~powershell
.\.venv\Scripts\python.exe -B -m tools.verify_phase8a
~~~

The following are for the later sealed engineering gate. Stop pre-existing services on the test ports through their owners. Verify the validation-only fixtures and paths before running. Use the documented separate vision environment for its worker. No unrestricted project-wide pytest discovery. Add synthetic checks for the new runner and cover manual checklist items beyond the existing scripts.

~~~powershell
.\.venv\Scripts\python.exe -B -m pytest backend/tests -q
npm.cmd --prefix frontend run build
Push-Location frontend
try {
    node verify-api.mjs --process-video
    node verify-api.mjs --workspace-only --basemap --capture-replay
} finally {
    Pop-Location
}
~~~

Record each exit code and stop at first failure. The browser runner uses temporary services and installed Chrome. Public tiles require connectivity. Verify the offline fallback separately. The offline final evaluator is intentionally outside Phase 8A. Its exact CLI and implementation digest must be recorded at the sealed engineering gate before any request to open test.

## 8. Publication and archive

Create an isolated `outputs/final_evaluation/TI-8A-v1/<run_id>/` only during an authorized campaign. Keep it out of version control and the frontend. Require the following deliverables.

- `run.json`, environment lock, signed authorization, code revision and diffs, model and protocol locks, dataset provenance and first-access log, command transcript, library/device details, random streams, schedule hashes, resource log, cell ledger and checksum inventory. Record deduplication and failed attempts explicitly.
- Machine-readable CSV tables for deployments and failures, speed by lead and pooled, severity and confusion matrices, duration and recovery, state and onset probabilities, calibration bins, warnings, episode counts, lead histograms, coverage, paired differences and seed summaries. Keys include protocol/run/cell, model variant, seed, method, budget, scenario, group, task, horizon or range, population, support and null reason. Keep any necessary keyed predictions or audit records restricted and aligned by origin, ID and target time.
- Figures for errors by lead, severity confusions, duration tails, PR and reliability, warning trade-offs at the frozen policies, episode leads, budget versus quality and outage degradation. Show denominators and seed variability. No retrospective threshold sweeps.
- Separate application verification report with route checklist, logs, screenshots, export checks, accessibility findings and unresolved issues. Final research report must distinguish training, reused validation, held-out estimates and independent video evidence. Include all negative findings, calibration limitations, false alarms at hidden sites, unavailable groups, episode ambiguity, censoring, genuine missingness, simulated costs, topology assumptions, prior exposure and generalization limits. Reconcile all 230 ledger rows and independently review the report against machine tables and hashes before release.
