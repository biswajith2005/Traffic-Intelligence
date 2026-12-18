# Member 3 | METR-LA forecasting handover

Member 2 prepared chronological data, defined targets, trained and compared speed models, and built severity, onset risk, remaining duration and warning interfaces. The frozen stack accepts a proposed availability mask. Member 3 supplies candidate costs, budgets, selections and robustness scenarios. No placement is fixed. METR-LA sensors are simulated camera candidates. Their coordinates do not establish physical camera installations, views or correspondence to UA-DETRAC footage.

## Start here

Follow RESTORE.md at the ZIP root for extraction and SHA-256 verification. The extracted directory works independently of Git. The development checkout at handover was 661d7d8. A checkout alone lacks ignored weights and processed data. Preserve the archived source, reports and exact bytes for verification. The [freeze report](forecasting_model_freeze.md) explains the 234 dependencies in [model_freeze.json](../configs/forecasting/model_freeze.json). The [research log](forecasting.md) records development experiments. Legacy aggregate reports are included for integrity. Only training and validation partitions are supplied.

Use Windows x64 Python 3.12.10 and the ten pins in [requirements-forecasting.txt](../requirements-forecasting.txt), including torch 2.11.0+cu128, NumPy, pandas, PyTables, Matplotlib, Pillow, SciPy, scikit-learn, XGBoost and pytest. Python, packages, drivers, cost data and camera plans are external. The example uses CPU. No raw data or reserved partition is needed. Run from the restored root with the matching interpreter.

```powershell
.\.venv\Scripts\python.exe -B -X faulthandler -m src.forecasting.verify_freeze
.\.venv\Scripts\python.exe -B -m examples.member3_forecasting
```

[The example](../examples/member3_forecasting.py) prints one JSON summary per scenario. For structured results in Python use

```python
from examples.member3_forecasting import demonstrate, FrozenStack
cases = demonstrate(2500)
partial = cases["partial"]
print(partial["warning"].head())
print(partial["mph"][0, :, 0], partial["severity"].names[0, :, 0])
```

Window 2500 ends on 2012-06-01 at 00:25. Expect 207, 103 and 0 enabled sites, the same 1,230 observed targets and only the last scenario using historical fallback. This is an integration check. A single quiet window cannot rank placements.

## Connecting a placement

1. Read data/metr_la/graph_sensor_locations.csv with sensor_id as string. Keep index order 0 through 206. Latitude and longitude are in degrees. Assert exact equality with ForecastSequences.sensor_ids before mapping costs or predictions. Reject missing, duplicate or unfamiliar IDs. Never sort by ID or drop disabled columns.
2. Build a fixed Boolean vector in that order. For example, after validating selected_ids use `enabled = np.isin(data.sensor_ids, list(selected_ids))`. **True enables a location. False hides all 12 readings.** The demo hides the first 104 indices of a NumPy default_rng(42) permutation. For outages use (12,207) or (B,12,207) masks aligned to actual timestamps, consistent across overlapping histories.
3. Load FrozenStack once. Call `stack.predict(history_mph, observed, ids, origins, enabled)` in sequential batches around 32. Supply oldest-first (B,12,207) mph and matching original binary masks, ordered (207,) IDs and (B,) datetime64 origins on the stored five-minute clock without timezone shifts. Origin is the final input time. Read data.mph for speeds. Window.inputs is already standardized and would be scaled twice. Genuine positive finite observations have mask 1. Leave imputed cells masked out. The models combine genuine and external availability before encoding. Never pass future labels or adjust target masks for placement.
4. Keep sensor_id and origin as join keys. The output dictionary includes times (B,6) at +5 through +30 minutes, sensor_ids, mph (B,6,207), fallback (B,), aligned severity labels, names, ratios, validity and clipping flags, and three B times 207 row tables named probability, duration and warning. Preserve validity, uncertainty and source columns. NaN or NaT means unavailable.

## Reading the frozen outputs

- Dropout-trained GRU with Masked Attention uses location identity and visible histories to estimate all sites. The explicit dropout checkpoint matters because the default attention loader selects the original control. Attention weights cannot establish road links. With no genuine network history, speed uses Historical Average and derived severity is historical. The three downstream tables abstain.
- Severity divides nonnegative predicted mph by each sensor's valid training 95th percentile. Low 0 starts at 0.75, Medium 1 at 0.50, High 2 below 0.50 and unknown is -1. These are research thresholds.
- Standalone calibrated risk reports current High probability q, onset within six steps conditional on currently non-High c, and joint risk (1-q)c. Check conditional_valid. Warnings use **raw** head outputs, c for observed Low or Medium and joint risk for unobserved origins. Score >= 0.119 triggers a stateless warning. Observed High is already severe. Estimated High remains uncertain. Never threshold the calibrated reporting column.
- Duration reports probability of Medium or High now and conditional minutes to Low, potentially beyond 30 minutes. Observed Low has no applicable duration. A hidden site's conditional duration can be hypothetical even when estimated inactive. Keep it separate from the probability of being active.
- Controls include Historical Average, persistence, speed XGBoost, ordinary GRU, original attention, majority severity, historical and trajectory duration references, duration XGBoost, historical and XGBoost onset, silent and deterministic warnings, historical 0.160 and XGBoost 0.120 warnings. Preserve each control's input eligibility and outage rules.

## Validation-only comparison protocol

Use `ForecastSequences("validation", SensorScaler.load())` as in the example. There are 3,428 rows and 3,411 overlapping windows. One reproducible development protocol uses zero-based starts 1152 through 2286 for candidate comparison and 2304 through 3410 for a later locked comparison. Each 18-row window stays inside its block. Freeze candidates and budgets before the later block. Bound episodes and recovery labels to each block. Previous model selection, calibration and warning development used validation observations. These comparisons cannot establish independent generalization.

- Keep the same origins, horizons, genuine target masks and sensor ordering for every candidate. Pool absolute errors and squared errors with SpeedMetrics before taking MAE and RMSE in mph. Report each lead and all leads. Break out enabled, hidden and overall performance. Include full and outage references and repeat matched disruptions with recorded seeds. Save new reports separately.
- Build true severity only at observed targets with the frozen ratio rule. Report mean F1 across Low, Medium and High, High recall, confusion counts and class support. Ordinary free-flow traffic can dominate average speed error while a placement misses short severe episodes.
- For genuinely non-High origins, any observed High in six steps confirms onset. Require six valid non-High observations for a negative. Exclude unknown labels. Compare conditional risk here using average precision and Brier score. Include known already-High origins as negatives when assessing joint onset and count new alerts there as false alarms. Report precision, recall, F2, warnings and false alarms per 1,000 known outcomes.
- Count consecutive High runs bounded by observed non-High states. Separate ambiguous boundaries and runs without a usable origin. Credit only the first upcoming High within 30 minutes along a gap-free path. Count each detected episode once, retain earliest lead and report duplicates. Divide detected episodes by all evaluable episodes, including missed episodes during abstention. Also report valid decisions divided by known opportunities and performance on matched valid decisions. Separate historical fallback from live coverage.
- Sum agreed site costs for enabled IDs in consistent units and time period. Check total against budget and report remaining budget. Compare feasible candidates at matched cost alongside hidden-site errors, episode recall, false alarms, lead time and coverage. Equal camera counts can have different costs. Record mask, costs, outages, seeds, period and freeze digest with each result. Algorithm and trade-off choices remain with Member 3.

Hidden locations can trigger false alerts during existing High states. Calibration gains varied across masks. Long durations have large errors and the median head excludes censored and interrupted outcomes, which can bias estimates toward shorter episodes. Extra numeric predictions alone do not establish accuracy. Never infer safety from an outage abstention.
