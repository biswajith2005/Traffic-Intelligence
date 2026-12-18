# Forecasting | Task 1 — METR-LA

## Download from DCRNN

The [original DCRNN README](https://github.com/liyaguang/DCRNN#data-preparation) links to the traffic files and Los Angeles sensor locations. Use the project root in PowerShell. Run these commands for a fresh download only.

```powershell
New-Item -ItemType Directory -Force data/metr_la
curl.exe -fLsS --retry 2 'https://drive.usercontent.google.com/download?id=1pAGRfzMx6K9WWsfDcD1NMbIif0T0saFC&export=download&confirm=t' -o data/metr_la/metr-la.h5
curl.exe -fLsS --retry 2 'https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph/graph_sensor_locations.csv' -o data/metr_la/graph_sensor_locations.csv
```

If a download fails or returns HTML, open the [DCRNN Drive folder](https://drive.google.com/drive/folders/10FOTa6HXPqX8Pf5WRoRwcFnW9BrNZEIX), right-click only `metr-la.h5`, choose Download and save it in `data/metr_la/`. Open the [raw sensor CSV](https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph/graph_sensor_locations.csv) and press Ctrl+S to save it there as `graph_sensor_locations.csv`. Check that the browser did not append .txt. No archive extraction is needed.

## Read-only verification

In this environment pandas 3.1.2 lists the single key `/df` but raises `TypeError: a bytes-like object is required, not 'str'` when reading it. The legacy pandas_type attribute is stored as bytes (`b'frame'`). PyTables 3.11.1 reads the underlying arrays directly. The following check decodes the sensor labels and timestamps in memory and leaves the files unchanged.

```powershell
@'
import pandas as pd
import tables

with tables.open_file('data/metr_la/metr-la.h5', mode='r') as f:
    print(f)
    g = f.root.df
    ids = pd.Index(g.axis0.read().astype(str))
    assert (g.axis0.read() == g.block0_items.read()).all()
    times = pd.to_datetime(g.axis1.read(), unit='ns')
    speeds = g.block0_values.read()

meta = pd.read_csv('data/metr_la/graph_sensor_locations.csv', dtype={'sensor_id': str})
sensors = pd.Index(meta.sensor_id)
print(speeds.shape, times.min(), times.max(), times.is_unique)
print(times.to_series().diff().value_counts())
print(meta.shape, ids.is_unique, sensors.is_unique, ids.equals(sensors))
print(ids.difference(sensors), sensors.difference(ids))
assert speeds.shape == (len(times), len(ids)) == (34272, 207)
assert ids.is_unique and sensors.is_unique and set(ids) == set(sensors)
assert meta.latitude.between(-90, 90).all() and meta.longitude.between(-180, 180).all()
assert (times[1:] - times[:-1] == pd.Timedelta(minutes=5)).all()
'@ | .\.venv\Scripts\python.exe -B -
Get-FileHash data/metr_la/* -Algorithm SHA256
git check-ignore -v data/metr_la/metr-la.h5 data/metr_la/example.zip data/metr_la/example.tar.gz
```

## Verified local files

- The speed matrix has 34,272 timestamps and 207 sensors. Times run from 2012-03-01 00:00 to 2012-06-27 23:55 inclusive, as stored. All 34,271 gaps are five minutes.
- Speed is in miles per hour (mph) according to the [METR-LA dataset description in this study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13851803/). This unit comes from the literature.
- All 207 unique sensor IDs match the CSV in order. The CSV columns are index, sensor_id, latitude and longitude. All coordinates pass numeric range checks.
- Git ignores the HDF5 file and common archives directly under this directory. The small metadata CSV remains visible to Git.

Local SHA-256 fingerprints for comparison after downloading again. These were computed locally and are not publisher checksums.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| metr-la.h5 | 57038056 | 64784B76D6FB8EC9BFF4B6DECAFB354DA2BB37840468FDCCEE5044E511277C05 |
| graph_sensor_locations.csv | 6341 | EB8EA96E07358B45D0E4BA3B89C2673FA20C54AF50150249E627389E749ADE6F |

## Task 2 — Explore and clean METR-LA

Run from the repository root in PowerShell. The temporary Matplotlib cache avoids a permission warning on restricted Windows accounts.

```powershell
$env:MPLCONFIGDIR = Join-Path $env:TEMP "metr-la-mpl"
.\.venv\Scripts\python.exe -m src.forecasting.explore_data
.\.venv\Scripts\python.exe -m src.forecasting.preprocess
.\.venv\Scripts\python.exe -m pytest tests/forecasting -q
```

### Quality and interpretation

The PyTables loader validates the original shape, both sensor axes, metadata order and coordinates, and the exact five-minute timestamp grid. The 34,272 × 207 float64 matrix uses string sensor IDs and datetime64[ns] timestamps. Duplicate timestamps and irregular intervals both number zero.

[DCRNN's supervisor](https://github.com/liyaguang/DCRNN/blob/master/model/dcrnn_supervisor.py#L70-L71) sets the loss null value to zero and [uses zero during evaluation](https://github.com/liyaguang/DCRNN/blob/master/model/dcrnn_supervisor.py#L252-L254). Its [metrics](https://github.com/liyaguang/DCRNN/blob/master/lib/metrics.py#L58-L65) exclude labels equal to that value. We adopt this benchmark convention for missing observations. A real stopped vehicle can have zero speed, so this convention cannot prove the cause of each zero. It may underrepresent severe congestion.

Of 7,094,304 cells, 575,302 were zero (8.109351%) and 6,519,002 were observed. NaN, negative and infinite counts were all zero.

| Speeds in mph | Minimum | Maximum | Mean | Median | Population SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw finite | 0 | 70 | 53.719021 | 62.444444 | 20.261431 |
| Observed before filling | 0.333333 | 70 | 58.459725 | 63.222222 | 13.023602 |

Sensor missing rates ranged from 6.2675% to 20.1039% (median 6.9736%). Highest were 718076 (20.1039%), 716939 (18.8609%), 760987 (16.1415%), 716955 (15.6804%) and 769418 (15.6075%).

Each observed sensor reading has equal weight. Weekdays averaged 57.2040 mph and weekends 61.6802 mph. Weekday speeds dipped to 49.8188 mph at 08:00 and 46.3086 mph at 17:00. Across all days the lowest hourly mean was 49.8538 mph at 17:00 and the highest was 62.9556 mph at 22:00. Hours follow the recorded clock without timezone conversion. These full-period summaries are descriptive only. They do not feed preprocessing, fitting or threshold selection.

### Chronological split and imputation

Round 70% and 20% of timestamp rows to the nearest integer and assign the remainder to validation. Boundaries are inclusive in 2012.

| File | Shape | Start | End | Masked cells | Missing |
| --- | --- | --- | --- | ---: | ---: |
| train.npz | 23,990 × 207 | Mar 01 00:00 | May 23 07:05 | 354,180 | 7.1322% |
| validation.npz | 3,428 × 207 | May 23 07:10 | Jun 04 04:45 | 49,390 | 6.9603% |
| test.npz | 6,854 × 207 | Jun 04 04:50 | Jun 27 23:55 | 171,732 | 12.1042% |

Each compressed file under `data/metr_la/processed/` contains `inputs` (mph), `mask` (uint8), `timestamps` and `sensor_ids`. Use `inputs, mask = load_split("train")` from `src.forecasting.preprocess`. Both frames have identical axes.

- Set mask to 1 for finite positive raw speeds and 0 otherwise, before filling. Keep all positive extremes. Future losses and metrics must use the mask at the target timestamp to exclude filled labels.
- Carry the last valid reading forward independently per sensor, including across consecutive split boundaries. This assumes a continuous stream with earlier observations available. Long outages can leave stale inputs. Test missingness was higher than training missingness.
- For the 66 training cells before their sensor's first observation, use a fixed zero placeholder with mask 0. No later split needed this fallback. No learned statistics, backward fill, future interpolation or scaling are involved. Even a full-training mean would use later values for early training rows.

### Outputs and verification

Under `outputs/forecasting/eda/`, quality.csv, statistics.csv, sensors.csv, hourly.csv and day_type.csv contain the full numeric reports. The six plots are distribution.png, hourly.png, week.png, missing.png, heatmap.png and traces.png. The last two use the first complete Monday–Sunday week (5–11 March). Traces show lowest, median and highest coverage sensors. Gaps remain visible.

Pytest reported **13 passed in 3.92s**. Tests include consecutive gaps, split boundaries, future perturbations, preservation of observed speeds and a full temporary file round trip. Separately, all three production archives matched the raw positive-speed masks and a continuous forward-fill reference exactly after reloading. All inputs were finite. All six PNGs passed integrity checks, all five CSVs reloaded and both source hashes matched Task 1.

## Task 3 — Forecasting sequences

From the project root, use the existing Task 2 archives. If missing, first run the Task 2 preprocessing command.

```powershell
.\.venv\Scripts\python.exe -m src.forecasting.sequences
.\.venv\Scripts\python.exe -m pytest tests/forecasting -q
```

### Windows and timestamps

`WindowConfig` in `src/forecasting/config.py` defaults to history 12, horizon 6, interval 5 minutes and stride 1. The interval validates the grid and does not resample it. The random seed 42 is reserved for future use. This pipeline is deterministic.

For start row i, take rows i through i+11 as history. The forecast origin is the last input timestamp. Targets are rows i+12 through i+17, five to thirty minutes after the origin. The first training window uses 00:00–00:55 on March 1 and predicts 01:00–01:25. Advance one row and repeat. Each split starts fresh. For N rows, the count is max(0, 1 + floor((N − history − horizon) / stride)). A short split yields zero windows.

| Split | Logical inputs and input masks | Logical targets and target masks | First to last target (2012) |
| --- | --- | --- | --- |
| Training | 23,973 × 12 × 207 | 23,973 × 6 × 207 | Mar 01 01:00 – May 23 07:05 |
| Validation | 3,411 × 12 × 207 | 3,411 × 6 × 207 | May 23 08:10 – Jun 04 04:45 |
| Testing | 6,837 × 12 × 207 | 6,837 × 6 × 207 | Jun 04 05:50 – Jun 27 23:55 |

Adjacent windows share timestamps within a split. Each split's first 12 rows provide history only. No window crosses into another split. Task 2's causal fills can still carry earlier observations across boundaries.

### Standardization and access

`SensorScaler.fit_training()` reads only train.npz. Each sensor's mean and population standard deviation use its original mask-1 cells once, before windowing. The 4,611,750 valid training readings exclude all forward fills and cold starts. Apply (mph − mean) / scale to every split. Constant sensors use scale 1. A sensor with no observed training data raises an error. The smallest measured scale was 2.0326 mph.

The command saves and reloads `data/metr_la/processed/sequences/scaler.npz` (9,036 bytes, Git ignored) with sensor_ids, mean and scale. Regenerate it after changing the training data. To access one sample in Python:

```python
from src.forecasting.sequences import ForecastSequences
from src.forecasting.scaler import SensorScaler

scaler = SensorScaler.load()
windows = ForecastSequences("validation", scaler)
sample = windows[0]
valid = sample.target_mask.astype(bool)
observed_mph = sample.targets_mph[valid]
restored_mph = scaler.inverse_transform(sample.targets)[valid]
```

Each window includes inputs, input_mask, input_times, origin, targets, target_mask, target_times, targets_mph and sensor_ids. Both masks are unchanged uint8 arrays. **Select only target_mask == 1 for supervised losses and evaluation.** Both target arrays include imputed values at masked positions. A normalized zero can represent the sensor mean. Never infer validity from speed. Skip scoring when no target cells are valid.

### Memory and verification

The split is loaded into RAM once per dataset instance. Integer indexing returns read-only NumPy views over shared float32 normalized speeds, float64 mph speeds, masks and timestamps. Only the scaler is persisted. Avoid collecting all overlapping windows into a dense tensor. The training arrays total 61.75 MiB, excluding temporary arrays and Python overhead. This is not peak process memory. Transformations require the original sensor order on the last axis.

All 18 forecasting tests passed in 8.30 seconds. Tests cover exact synthetic windows, stride, short splits, masks, constant sensors, held-out data changes, timestamps and split boundaries. A separate production check verified all 34,221 windows against split arrays, confirmed the scaler against observed training data and measured maximum float32 round-trip error below 0.0000035 mph. Use targets_mph for original precision. Both raw file hashes matched Task 1.

## Task 4 — METR-LA prediction targets

### Research definitions

These are provisional research choices requiring team confirmation. They have no claim to validation as traffic standards. The thresholds were fixed before reporting held-out results. A sensor-specific upper percentile approximates relatively unconstrained travel while reducing sensitivity to isolated maxima. Speed ratios express slowdown relative to local conditions. The two cutoffs describe a loss of more than one quarter or more than half of reference speed.

Use Task 3's 12 history steps, 6 future steps, 5-minute sampling and stride 1. In config.py, TargetConfig controls the quantile and ratio cutoffs. For each sensor s, F_s = Q₀.₉₅({v_ts | training row t, mask_ts = 1, v_ts finite and positive}), using linear interpolation in mph. Fit once before windowing. A missing or nonpositive estimate fails validation. All splits use the saved sensor order, F and settings.

For valid observations let r_ts = v_ts / F_s. Define S_ts = 0 (Low) for r ≥ 0.75, 1 (Medium) for 0.50 ≤ r < 0.75, and 2 (High) for r < 0.50. Missing, imputed or invalid readings receive −1 and false severity_valid. For each origin t, return S at t+1 through t+6. The original speed target_mask stays intact.

### Remaining time and warning outcomes

For each sensor already active (S_t in {1,2}), let k be the first positive offset to observed Low with every intervening observation active. Remaining duration D_t = 5k minutes. Medium and High transitions do not reset the episode. An uninterrupted run to the last split timestamp is right-censored. A gap before observed recovery makes duration unknown, even if Low is seen later. No inference is made inside a gap. Low origins are inapplicable and missing origins have unknown state.

Only completed durations have duration_valid true. Others have NaN minutes. Only uninterrupted boundary cases have duration_censored true. Use origin_severity to distinguish an active gap case from a Low or missing origin. Duration concerns the episode active now. A new episode starting after a Low origin has no duration label at that origin. Recovery can take longer than the six-step speed horizon. The backward scan uses future observations solely to construct labels within each split. Never include these labels as predictors or use the scan across a new evaluation boundary.

An eligible warning origin has observed S_t in {0,1}. For such origins Y_t = 1 if any of S_(t+1)…S_(t+6) is High, including windows with gaps. Y_t = 0 only if all six are observed and none is High. Otherwise Y_t = −1 and warning_valid is false. Already High and missing origins are ineligible and also receive −1. Use warning_eligible to separate these from unresolved eligible cases. These are event labels, not estimated probabilities. Exact onset time between observations is unknown.

### Measured results

The same 207 training references apply to every split. Minimum, Q1, median, Q3 and maximum were 38.11, 66.06, 67.75, 69.11 and 70.00 mph. Mean was 66.77 mph and sample SD was 4.01 mph.

Severity counts include every window × horizon step × sensor, so overlapping forecasts repeat timestamps. Percentages below include unknowns. summary.csv also reports valid-only percentages.

| Split | Low | Medium | High | Unknown |
| --- | ---: | ---: | ---: | ---: |
| Train | 23,976,415 (80.53%) | 1,667,064 (5.60%) | 2,008,558 (6.75%) | 2,122,429 (7.13%) |
| Validation | 3,435,216 (81.09%) | 209,142 (4.94%) | 296,057 (6.99%) | 296,047 (6.99%) |
| Test | 6,310,246 (74.31%) | 480,025 (5.65%) | 671,083 (7.90%) | 1,030,200 (12.13%) |

Duration and warning units are sensor–origin pairs, not distinct episodes. Long episodes contribute multiple origins. Duration summaries exclude unknown and censored cases. The CSV includes quartiles and extremes.

| Split | Active | Completed | Censored | Gap unknown | Mean / median / P95 minutes | Completed >30 min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 612,513 | 580,322 | 129 | 32,062 | 104.74 / 60 / 360 | 364,668 |
| Validation | 84,522 | 82,584 | 0 | 1,938 | 109.09 / 65 / 350 | 54,263 |
| Test | 191,852 | 176,376 | 0 | 15,476 | 107.33 / 65 / 350 | 115,051 |

Positive share = positives / (positives + negatives). Missingness can bias the observed share because confirming a negative needs a complete window. Rare positives make accuracy alone misleading.

| Split | Eligible | Ineligible | Eligible unknown | Positive | Negative | Positive share | Negatives per positive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 4,273,974 | 688,437 | 80,834 | 181,222 | 4,011,918 | 4.32% | 22.14 |
| Validation | 607,103 | 98,974 | 12,169 | 23,840 | 571,094 | 4.01% | 23.96 |
| Test | 1,131,731 | 283,528 | 28,331 | 55,950 | 1,047,450 | 5.07% | 18.72 |

### Reproduction and integration

With Tasks 2 and 3 artifacts present, run from the project root.

```powershell
$env:MPLCONFIGDIR = Join-Path $env:TEMP "metr-la-mpl"
.\.venv\Scripts\python.exe -m src.forecasting.analyze_targets
.\.venv\Scripts\python.exe -m pytest tests/forecasting -q
```

The analysis regenerates data/metr_la/processed/free_flow.npz and outputs/forecasting/targets/{free_flow.csv, reference_mph.csv, summary.csv, duration_minutes.csv, overview.png}. Rerun after changing training data or settings.

```python
from src.forecasting.scaler import SensorScaler
from src.forecasting.targets import FreeFlow, TargetSequences

data = TargetSequences("validation", SensorScaler.load(), FreeFlow.load())
sample = data[0]
observed_classes = sample.severity[sample.severity_valid]
known_events = sample.warning[sample.warning_valid]
completed_minutes = sample.duration_minutes[sample.duration_valid]
```

TargetSequences extends ForecastSequences. It keeps one severity, duration and censoring grid per split and slices windows lazily. All original Window fields remain available. Future severity and validity have shape (6, 207). Origin-specific fields have shape (207,). Member 3 should apply placement masks to separate copies of historical model inputs and their availability indicators. Keep original observation masks and scoring eligibility fixed across budgets. Hidden origin states and eligibility are evaluation information and must not reveal unavailable sensors to a model. METR-LA provides forecasting ground truth. UA-DETRAC independently validates computer vision. There is no assumed shared road, timestamp or event.

All 27 forecasting tests passed in 12.32 seconds. Independent checks recomputed the training percentile, severity and event counts, every duration and censor flag, and verified the PNG and original raw hashes.

## Task 5 — Historical Average and persistence

### Reproduction

With the Task 2 archives and Task 3 scaler in place, run from the project root.

```powershell
$env:MPLCONFIGDIR = Join-Path $env:TEMP "metr-la-mpl"
.\.venv\Scripts\python.exe -m src.forecasting.evaluate_historical_average
.\.venv\Scripts\python.exe -m pytest tests/forecasting -q
```

The evaluation fits only train.npz, saves and reloads models/forecasting/historical_average.npz (Git ignored), then scores validation.npz. The test split remains reserved for Task 13. Earlier pipeline tests check split integrity without evaluating models on test.

### Forecasts

For target time u, let d(u) be weekday (Monday = 0) and q(u) = 12 × hour + floor(minute/5). For sensor s define G(s,u) as the training timestamps with matching d and q, mask 1 and finite positive mph. Predict ŷ(s,u) = Σ[t in G] v(t,s) / |G|. Each original observation contributes once. Lookup uses the target calendar time, including across midnight. There are 7 × 288 weekly slots. No normalization, live inputs or future speeds enter this forecast.

HistoricalAverage(min_count=1) uses the first sufficiently populated group in order: sensor + weekday + slot, sensor + slot across all seven days, sensor overall. The final fallback is the observation-weighted global training mean if any valid training cells exist. Empty training data raises an error. The saved table includes source levels 0–3, sensor order, training fallbacks and minimum count. Refit if the threshold or training archive changes.

```python
from src.forecasting.historical_average import HistoricalAverage, persistence
from src.forecasting.scaler import SensorScaler
from src.forecasting.sequences import ForecastSequences

data = ForecastSequences("validation", SensorScaler.load())
model = HistoricalAverage.load()
window = data[0]
forecast = model.predict(window.target_times, window.sensor_ids)
reference = persistence(data, model)
```

A single forecast is (6, 207) mph. Batched timestamps (B, 6) yield (B, 6, 207). Evaluation processes one horizon at a time. Persistence broadcasts a single origin estimate over the six horizons. It uses the most recent visible, originally valid speed in the 12 historical rows including the origin, falling back to the sensor then global training mean. Earlier validation measurements may inform later origins without changing the fitted parameters.

For Member 3, Historical Average supplies a coverage-independent reference assuming the same training history. Pass availability explicitly to persistence as a sensor vector or a full split timestamp-by-sensor array, with 1 meaning visible. This intersects the original observation mask before finding the latest available speed. Imputed copies cannot restore a hidden reading. Keep scoring masks unchanged.

### Metrics and validation results

For observed targets y in mph and e = prediction − y, MAE = Σ|e|/N, RMSE = √(Σe²/N), MAPE = 100 × mean(|e|/y) over positive denominators. Each origin, horizon and sensor contributes one cell when valid. Masked, negative and nonfinite targets are excluded. METR-LA zeros already have mask 0. A mask-valid zero in generic data contributes to MAE/RMSE only. Empty denominators return NaN and zero count. Nonfinite predictions on valid targets raise an error. Pooled results use error totals across horizons.

| Minutes | Valid N | HA MAE | Persistence MAE | HA RMSE | Persistence RMSE | HA MAPE % | Persistence MAPE % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 656,728 | 4.322 | 2.630 | 8.081 | 4.365 | 12.630 | 5.896 |
| 10 | 656,731 | 4.320 | 2.970 | 8.078 | 5.317 | 12.617 | 6.954 |
| 15 | 656,734 | 4.318 | 3.217 | 8.075 | 5.994 | 12.605 | 7.761 |
| 20 | 656,737 | 4.316 | 3.435 | 8.072 | 6.556 | 12.592 | 8.479 |
| 25 | 656,741 | 4.315 | 3.632 | 8.070 | 7.043 | 12.580 | 9.130 |
| 30 | 656,744 | 4.313 | 3.814 | 8.066 | 7.483 | 12.565 | 9.725 |
| Pooled | 3,940,415 | 4.317 | 3.283 | 8.074 | 6.216 | 12.598 | 7.991 |

Across 3,411 validation windows, all 4,236,462 Historical Average predictions used the full weekday group. All three fallback counts were zero. Persistence used the last visible speed for 4,016,406 cells (3,925,206 scored) and sensor means for 220,056 (15,209 scored). Global uses were zero. The same 296,047 missing targets were excluded for each method.

Persistence had lower errors at every horizon. Recent speed can capture current departures from the weekly pattern, but its advantage narrowed with lead time. HA gives the same answer for a target timestamp regardless of origin, with slight metric variation from shifting target ranges. Calendar means smooth unusual conditions and can be unreliable for sparse groups. Persistence can lag abrupt changes. Near-zero speeds amplify MAPE. Overlapping windows repeat timestamps. This single validation period does not establish final test or reduced-coverage performance.

### Reports and checks

Under outputs/forecasting/historical_average/, validation_metrics.csv contains pooled scores, horizon_comparison.csv contains each lead time and fallback_usage.csv separates issued and scored forecasts. mae.png and rmse.png compare errors. speed_traces.png shows the first 288 validation target times at 30 minutes ahead for the first, middle and last lexicographically sorted sensor IDs (716328, 762329, 774204). This selection uses no errors and does not guarantee representative traffic conditions. Gaps indicate unavailable ground truth.

All 33 forecasting tests passed in 8.65 seconds. A separate calculation using calendar string groups and an 11-step limited forward fill of observed validation speeds reproduced each horizon and pooled metric. All three PNGs passed integrity checks. Both raw hashes matched Task 1.

## Task 6 — Shared XGBoost speed baseline

### Reproduction

From the project root, with Task 2 splits, Task 3 scaler and Task 5 reports available, run the following in PowerShell. Training overwrites the two XGBoost model files. Evaluation alone reloads the saved model.

```powershell
$env:MPLCONFIGDIR = Join-Path $env:TEMP "metr-la-mpl"
.\.venv\Scripts\python.exe -m src.forecasting.xgboost_model
.\.venv\Scripts\python.exe -m src.forecasting.evaluate_xgboost
.\.venv\Scripts\python.exe -m pytest tests/forecasting -q
```

### Method and data contract

A single XGBRegressor estimates mph directly for (origin t, sensor s, lead h). Each row predicts y[t+h,s] with h in 1…6. It never feeds predictions back into later steps. One model shares information across all sensors and horizons. Training uses the train archive only. ForecastSequences checks timestamps and sensor order with the existing scaler. Features and responses use the original mph arrays.

The ordered schema in features.py has 47 float32 columns.

| Columns | Definition |
| --- | --- |
| 12 speeds | Same sensor at t, t−1, …, t−11. Lag 0 is the origin. |
| 12 availability flags | Corresponding original observation mask intersected with external availability. |
| 3 availability summaries | Latest visible speed, visible count and minutes since latest visible reading within history. |
| 12 statistics | Mean, minimum, maximum and population SD of visible readings in the last 3, 6 and 12 steps, including t. |
| 2 changes | Speed at t minus speed at t−1 and t−3, only when both endpoints are visible. |
| 1 sensor feature | Zero-based position in the fixed metadata order, 0 through 206. This numerical ordering carries no physical distance meaning. |
| 4 calendar features | Sine and cosine of 2π times target minute-of-day / 1440 and target weekday / 7, Monday zero. Calendar fields are known in advance. |
| 1 lead | Forecast horizon in minutes, 5 through 30. |

Missing speeds become NaN before computing any summary or change. No visible history yields count zero and NaN speed statistics, changes, latest speed and age. XGBoost learns missing-value routing. No future measurements or congestion labels enter features. Current training does not simulate camera outages.

```python
from src.forecasting.scaler import SensorScaler
from src.forecasting.sequences import ForecastSequences
from src.forecasting.xgboost_model import XGBoostForecast

data = ForecastSequences("validation", SensorScaler.load())
model = XGBoostForecast.load()
for first, mph in model.predict_batches(data, batch_size=32):
    print(first, mph.shape)
```

Batches have shape (windows, 6, 207) in data.sensor_ids order. Row j corresponds to data[first+j].target_times. predict returns the complete prediction tensor when needed. For Member 3, pass availability as a sensor vector or full split timestamp-by-sensor binary matrix. A zero hides the corresponding reading at acquisition time. Earlier visible measurements remain usable. Filled copies stay hidden through the original mask. Only input availability changes. Keep genuine target masks fixed across budgets. METR-LA and UA-DETRAC remain independent. No placement strategy was evaluated.

### Sampling, memory and runtime

Eligible examples are observed sensor–origin–horizon targets, including repeated target timestamps at different leads. The training grid contains 29,774,466 cells, of which 27,652,037 are eligible. Seed 42 selects up to 512 valid origins uniformly without replacement in each sensor × horizon group. All 1,242 groups supplied 512, for 635,904 rows across 207 sensors and 84 calendar dates. The sample contained 41,106 target speeds below 30 mph, 55,790 from 30 to below 50 and 539,008 at least 50. These descriptive bins were not labels or selection criteria. Sampling balances sensors and horizons, with no guarantee of equal coverage of rare conditions.

A dense full feature matrix alone would use 29,774,466 × 47 × 4 bytes = 5.21 GiB. The sampled matrix used 114.01 MiB, filled in blocks of at most 32,768 rows. The Windows training process peaked at 668.34 MiB working set through fitting, including interpreter and libraries. This is resident memory, not total system memory. Training took 14.24 seconds including preparation, of which estimator fitting took 13.23 seconds. Loading the saved model and plotting are outside the 12.93-second validation scoring time. Timings vary by machine.

XGBoost 3.4.1 used reg:squarederror, CPU hist, 4 threads, seed 42, 120 trees, depth 8, learning rate 0.08, min_child_weight 10, max_bin 128, subsample 0.9, colsample_bytree 1, reg_lambda 1 and reg_alpha 0. This fixed first configuration used no early stopping or hyperparameter search. models/forecasting/xgboost.ubj stores the model and xgboost.json stores the feature schema, sensor IDs, parameters and resolved booster configuration. Both are Git ignored.

### Validation results

All 3,411 validation windows were processed in batches of 32. Of 4,236,462 predictions, the original masks excluded 296,047. Task 5 metrics and denominators are reused, with baseline numbers read from its two CSVs. No test forecasts were produced.

| Lead | Valid count | XGBoost MAE mph | RMSE mph | MAPE % |
| --- | ---: | ---: | ---: | ---: |
| 5 min | 656,728 | 2.3095 | 3.9135 | 5.6386 |
| 10 min | 656,731 | 2.6229 | 4.7546 | 6.7156 |
| 15 min | 656,734 | 2.8797 | 5.3312 | 7.6453 |
| 20 min | 656,737 | 3.0921 | 5.7873 | 8.4485 |
| 25 min | 656,741 | 3.2993 | 6.1581 | 9.2432 |
| 30 min | 656,744 | 3.4624 | 6.4825 | 9.8405 |
| Pooled | 3,940,415 | 2.9443 | 5.4739 | 7.9220 |

Historical Average scored 4.3172 MAE, 8.0737 RMSE and 12.5983% MAPE. Persistence scored 3.2830, 6.2160 and 7.9909%. XGBoost reduced pooled MAE by 10.32% relative to persistence and had lower MAE and RMSE at every lead. Persistence had lower MAPE at 25 and 30 minutes. Percentage errors give more weight to low actual speeds. Latest visible speed accounted for 84.77% of normalized average split gain. Correlated features can share or concentrate gain, so this does not measure causal influence or camera value. No reduced-coverage or final test performance is established. Repeated windows are correlated and the sampled model can miss unusual events.

### Outputs and checks

outputs/forecasting/xgboost/ contains validation_metrics.csv, horizon_comparison.csv, training_report.json, feature_importance.csv, feature_importance.png, speed_traces.png, mae.png and rmse.png. Traces use the same three sorted IDs and first 288 validation targets at 30 minutes as Task 5.

All 37 forecasting tests passed in 11.22 seconds. Synthetic checks include changed hidden and future speeds, visibility, row ordering, sampling, model reload and mask handling. An independent validation pass used batches of 48 and recomputed every horizon and pooled error directly from the Task 2 validation arrays. All results matched. All four plots passed PNG integrity checks and both raw file hashes matched Task 1.

## Task 7 — Shared sensor-wise GRU

### Environment and reproduction

The Windows system reported an i5-11400H (6 cores, 12 logical processors), 16,889,200,640 bytes of usable physical memory, Intel UHD graphics and an NVIDIA RTX 3050 Laptop GPU (4,096 MiB, driver 621.01, capability 8.6). The existing 64-bit Python 3.12.10 virtual environment now has PyTorch 2.11.0+cu128. CUDA 12.8 was available and used. The scripts select CPU if CUDA is unavailable. The separate requirements-forecasting.txt pins the installed forecasting dependencies for this build.

The exact installation command used the [official PyTorch CUDA wheel index](https://pytorch.org/get-started/previous-versions/). On this machine installation is already complete.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128 --progress-bar off --disable-pip-version-check
.\.venv\Scripts\python.exe -m pip check
```

Use the existing processed train/validation archives, scaler and Task 6 comparison CSVs. Run from the project root. Training replaces the GRU checkpoint. Evaluation alone uses the saved best checkpoint and history.

```powershell
$env:MPLCONFIGDIR = Join-Path $env:TEMP "metr-la-mpl"
.\.venv\Scripts\python.exe -m src.forecasting.train_gru --smoke
.\.venv\Scripts\python.exe -u -m src.forecasting.train_gru --epochs 12
.\.venv\Scripts\python.exe -m src.forecasting.evaluate_gru
.\.venv\Scripts\python.exe -m pytest tests/forecasting -q
```

### Architecture and information boundaries

A gated recurrent unit (GRU) reads the twelve measurements in time order. Its gates learn how much earlier information to retain and how much to update with each reading. The same weights process all sensors independently.

| Stage | Shape | Meaning |
| --- | --- | --- |
| History | B × 12 × 207 × 2 | Standardized speed and binary visibility |
| Shared temporal encoder | (B × 207) × 12 × 2 | Two GRU layers, hidden size 64, interlayer dropout 0.1 |
| Final states | B × 207 × 64 | SensorGRU.encode exposes one vector per sensor |
| Context | B × 207 × 96 | 64 state values, 8 learned sensor embedding values, 24 calendar values |
| Head | B × 207 × 6 | Linear 96→64, ReLU, linear 64→6 |
| Forecast | B × 6 × 207 | Direct standardized changes plus the visible origin speed channel, then inverse scaling to mph |

The 46,270 trainable parameters include embeddings indexed by the original sensor order. The calendar features are sine and cosine pairs for time of day and weekday at each known future timestamp. Each lead is predicted directly with no recursion. The residual connection starts from zero standardized speed when the origin is hidden. Earlier visible observations can still inform the recurrent state. The encoder and head are separate so a later experiment can operate on the sensor states. There is no attention or inter-sensor information exchange here.

SensorScaler uses Task 3 training statistics. The input mask combines genuine visibility, finite speeds and optional external visibility. Unavailable inputs become exactly (0, 0), including previously filled values. A genuine reading at the training mean is (0, 1). The zero placeholder corresponds to the sensor mean after inverse scaling. With no visible history, only fixed placeholders, sensor identity and calendar information remain. Finite outputs do not establish accuracy under outages.

### Batching and inference

WindowDataset reuses ForecastSequences, stores each chronological array once and gathers a batch of window indices at a time. The Windows DataLoader uses zero workers. All sensors and all leads are included for each window. Training origins are shuffled within the training split. The validation pass follows chronological order.

```python
import numpy as np
from src.forecasting.gru_model import GRUForecast
from src.forecasting.sequences import ForecastSequences

forecast = GRUForecast.load(device="cpu")
data = ForecastSequences("validation", forecast.scaler)
past = np.arange(4)[:, None] + np.arange(12)
future_times = data.times[past[:, -1:]] + np.arange(1, 7) * np.timedelta64(5, "m")
mph = forecast.predict(data.mph[past], data.mask[past], data.sensor_ids, future_times)
```

The public interface accepts raw mph history, original masks, ordered sensor IDs and six consecutive forecast timestamps. Supply the first timestamp five minutes after the last input. No future target speeds are needed. Optional availability accepts a fixed sensor vector, a common 12 × sensor mask or a batch × 12 × sensor mask. For Member 3, keep the genuine future target masks fixed for evaluation. WindowDataset separately accepts split-wide availability before gathering histories. No artificial dropout of cameras, placement experiments or UA-DETRAC alignment are included.

### Training protocol

A smoke test with 12 training and 3 validation batches covered 384 and 96 windows respectively. It took 3.21 seconds including setup, with 805 MiB peak PyTorch GPU allocation, 1,140 MiB reserved and 1,233 MiB peak process working set. This supported keeping the proposed architecture and batch size 32 for a 12-epoch budget. The full run started with fresh weights.

Adam uses learning rate 0.001. Gradients are clipped to global norm 1. Python, NumPy and PyTorch use seed 42. cuDNN benchmarking is disabled and deterministic cuDNN mode enabled. Hardware and library changes may still change results. Loss is the sum of absolute standardized prediction errors over mask-1 targets divided by their count. Empty batches skip optimizer updates. The best checkpoint minimizes full validation standardized MAE with patience four. This criterion weights sensors differently from pooled mph MAE. Train loss includes dropout, validation loss uses evaluation mode.

### Measured training and validation results

All 12 epochs completed before patience was exhausted. Each used 23,973 training windows, 207 sensors and 27,652,037 valid training targets, with no sampling. Each validation pass used all 3,411 windows and 3,940,415 valid targets. Overlapping windows repeat timestamps. Epoch 12 was best, with training loss 0.313015 and validation loss 0.305939. The training passes took 202.91 seconds in total, or 219.68 seconds including setup, monitoring and saving. Peak process working set was 1,232.76 MiB. PyTorch GPU memory peaked at 804.99 MiB allocated and 1,140 MiB reserved. GPU figures exclude allocations outside PyTorch's allocator.

The training command returned exit code 1 after reporting epoch 12 and the summary. No cause was established. All 12 history rows, coverage counts and both configuration copies were checked. Separate evaluation and verification processes exited successfully. The saved checkpoint reproduced the best loss and all reported scores using 16-window verification batches instead of 32. The test split was not evaluated.

| Lead | Valid N | MAE mph | RMSE mph | MAPE % |
| --- | ---: | ---: | ---: | ---: |
| 5 min | 656,728 | 2.1865 | 3.8846 | 5.2799 |
| 10 min | 656,731 | 2.4761 | 4.7416 | 6.3041 |
| 15 min | 656,734 | 2.6758 | 5.3226 | 7.0722 |
| 20 min | 656,737 | 2.8452 | 5.7748 | 7.7180 |
| 25 min | 656,741 | 2.9904 | 6.1537 | 8.3123 |
| 30 min | 656,744 | 3.1347 | 6.4761 | 8.8478 |
| Pooled | 3,940,415 | 2.7181 | 5.4629 | 7.2557 |

The Task 6 CSVs supply prior pooled MAE / RMSE / MAPE. Historical Average scored 4.3172 / 8.0737 / 12.5983%, persistence 3.2830 / 6.2160 / 7.9909%, and XGBoost 2.9443 / 5.4739 / 7.9220%. GRU MAE fell by 7.68% relative to XGBoost. The RMSE difference was only 0.0110 mph. Training coverage differed between XGBoost and GRU, so the comparison does not isolate architecture. Validation informed checkpoint selection and cannot establish independent test performance. Longer horizons show larger errors. No claims about camera robustness follow from these scores.

### Artifacts and tests

models/forecasting/gru.pt contains weights, sensor IDs, training means, scales, architecture and best epoch. gru.json stores the run configuration. Both are Git ignored. Under outputs/forecasting/gru/, smoke.json and training_report.json contain timing and memory readings, training_history.csv and loss.png track losses, validation_metrics.csv and horizon_comparison.csv compare all four methods, mae.png and rmse.png show errors by lead, and speed_traces.png uses the first 288 validation targets at 30 minutes for 716328, 762329 and 774204.

All 41 forecasting tests passed in 19.10 seconds. Synthetic checks cover masked loss, gradients, input and target alignment, hidden-value perturbations, absent histories, checkpoint reload and batching. All four PNGs passed integrity checks. Raw hashes matched Task 1.

## Task 8 — GRU with cross-sensor masked attention

### Reproduction and shutdown investigation

Use the Task 7 environment, processed archives, fitted scaler, Historical Average, ordinary GRU checkpoint and Task 7 comparison CSVs. Run in PowerShell at the repository root. The first command routes the baseline diagnostic to a separate directory. The attention training command replaces only the attention checkpoint. Evaluation can run independently.

```powershell
$env:MPLCONFIGDIR = Join-Path $env:TEMP "metr-la-mpl"
.\.venv\Scripts\python.exe -X faulthandler -u -c "from src.forecasting import train_gru as t; t.OUTPUT=t.OUTPUT.parent/'gru_attention'/'baseline_check'; t.main()" --smoke
.\.venv\Scripts\python.exe -X faulthandler -u -m src.forecasting.train_gru_attention --smoke
.\.venv\Scripts\python.exe -X faulthandler -u -m src.forecasting.train_gru_attention --epochs 12
Write-Output "Training exit $LASTEXITCODE"
.\.venv\Scripts\python.exe -X faulthandler -m src.forecasting.evaluate_gru_attention
.\.venv\Scripts\python.exe -m pytest tests/forecasting -q
```

Task 7's original exit code 1 remains unexplained. Inspection found a normal main return after the summary, no explicit failure exit or suppressed exception, and a complete training report. The isolated ordinary GRU smoke test reproduced losses 0.395543 and 0.448165 and returned 0. Attention smoke tests sometimes reported Windows status −1073740791 (0xC0000409) after the final summary. Other repeats exited 0. Neither explicit GPU synchronization and cache cleanup nor changes to CPU threads and attention backend established a cause. No matching Python crash entry surfaced in the queried Application log. These observations do not establish a shared cause with Task 7. The training entry point leaves exit statuses visible.

### Architecture and masking

The model starts from fresh seed-42 weights. It inherits SensorGRU.encode, the eight-dimensional learned ID embedding and the direct six-output head. There are 63,614 trainable parameters. The original GRU remains separate.

1. Combine genuine historical observation flags with finite speed checks and external availability. Replace every unavailable standardized input with zero before either the recurrent encoder or the origin residual. Preserve the original future mask separately for loss and evaluation.
2. The shared two-layer GRU reads (B, 12, 207, 2) and emits (B, 207, 64). Add a learned 8→64 projection of sensor identity. This gives hidden locations distinct queries even with identical empty histories.
3. Let O be the sensors with at least one visible observation in that sample's 12 steps. All 207 tokens issue queries. Only O supplies keys and values. Each of four 16-dimensional heads uses softmax(QKᵀ / √16 + M)V with M = 0 on O and −∞ elsewhere. Attention dropout is 0.1 during training. Concatenate heads, project to 64, add the query token and apply LayerNorm. This models statistical associations, with no physical road connectivity interpretation.
4. When O is empty, expose one zero memory slot internally to avoid an undefined softmax, then discard its update. The neural training loss still uses the finite network output and genuine target mask, just as for the ordinary GRU. At inference replace the entire empty sample with the Task 5 Historical Average using target timestamps. Partial outages keep every neural query. A location hidden only at the origin can still supply earlier visible observations.
5. Concatenate the 64 context features, 8 ID features and 24 known future clock features. The 96→64→6 ReLU head predicts direct changes. Add only the masked standardized origin channel and invert training scaling to mph. No future speed, camera-derived value or outcome is needed.

### Member 3 inference

```python
from src.forecasting.gru_attention_model import AttentionForecast

forecast = AttentionForecast.load(device="cpu")
mph, used = forecast.predict(history_mph, mask, sensor_ids, forecast_times,
                             availability=None, batch_size=32, return_fallback=True)
```

The full signature is `predict(history_mph, mask, sensor_ids, forecast_times, availability=None, batch_size=32, *, return_fallback=False)`. Supply (B,12,207) raw mph and genuine flags, (207,) ordered string IDs and (B,6) five-minute timestamps beginning five minutes after the last history row. External availability accepts (207,), (12,207) shared across the batch or (B,12,207). Align time-dependent masks with history before calling. One means available. The default result is (B,6,207) mph, including hidden locations. The optional Boolean vector (B,) marks Historical Average fallbacks. The fallback requires the saved Task 5 model or an explicit fallback passed to load. Keep hidden sensor ground truth for evaluation only.

### Training protocol

The RTX 3050 smoke run used 12 training and three validation batches (384 and 96 windows). At batch size 32 the last smoke report recorded 804.45 MiB peak CUDA allocation, 1,140 MiB reserved and 1,400.36 MiB peak Windows process working set. This supported full training without accumulation. The attention run uses the math attention backend, one PyTorch CPU thread, zero loader workers, Adam at 0.001, gradient norm clipping at 1, GRU and attention dropout 0.1, patience four and a 12-epoch cap. No artificial sensor dropout or pretrained initialization. Each epoch uses 23,973 training windows (27,652,037 valid cells) and 3,411 validation windows (3,940,415 valid cells). The best checkpoint minimizes masked standardized validation MAE before inference fallback. Validation monitoring makes these development results. No test evaluation was performed.

### Results and verification

All 12 epochs completed in 275.67 seconds. Epoch 12 was best (training loss 0.305087, validation loss 0.297473). Peak working set was 1,401.27 MiB. PyTorch peaked at 804.45 MiB allocated and 1,144 MiB reserved on the GPU. These figures exclude GPU memory outside PyTorch's allocator. Windows returned −1073740791 after printing the final report. Separate evaluation and verification returned 0. The saved weights reproduced the recorded best loss and all six attention horizon scores with batch size 16 instead of 32. All 45 tests passed in 18.58 seconds. Prior model, raw input and Task 7 report hashes were unchanged.

Baseline metrics came from Task 7 CSVs. Both recurrent models were rescored with the same inference fallback. Even with all locations enabled, 135 histories contained no genuine readings, affecting 12,643 scored target cells. This changes the ordinary GRU MAE from 2.7181 in Task 7 to 2.7125 here. All methods use 3,940,415 valid targets. Model selection used validation, so the results do not establish independent generalization.

| Method | MAE mph | RMSE mph | MAPE % |
| --- | ---: | ---: | ---: |
| Historical Average | 4.3172 | 8.0737 | 12.5983 |
| Persistence | 3.2830 | 6.2160 | 7.9909 |
| XGBoost | 2.9443 | 5.4739 | 7.9220 |
| GRU with fallback | 2.7125 | 5.4514 | 7.2416 |
| Attention with fallback | 2.6165 | 5.2470 | 6.8794 |

| Minutes | Valid cells | Attention MAE | RMSE | MAPE % |
| --- | ---: | ---: | ---: | ---: |
| 5 | 656,728 | 2.1432 | 3.8015 | 5.0293 |
| 10 | 656,731 | 2.4019 | 4.6038 | 5.9691 |
| 15 | 656,734 | 2.5824 | 5.1315 | 6.6984 |
| 20 | 656,737 | 2.7313 | 5.5370 | 7.3265 |
| 25 | 656,741 | 2.8599 | 5.8733 | 7.8770 |
| 30 | 656,744 | 2.9804 | 6.1685 | 8.3761 |

### Preliminary availability check

NumPy default_rng(42) permuted the 207 locations in metadata order once. Hide the first round(207 × fraction) positions for each nested mask. Classify locations by this external mask even if a naturally missing reading occurs. All five settings retain identical genuine targets. Each pair below gives ordinary GRU / attention MAE in mph.

| Visible | Hidden | All | Visible only | Hidden only |
| ---: | ---: | --- | --- | --- |
| 207 | 0 | 2.7125 / 2.6165 | 2.7125 / 2.6165 | — |
| 155 | 52 | 3.3674 / 3.1565 | 2.7840 / 2.6933 | 5.1000 / 4.5322 |
| 103 | 104 | 4.1024 / 3.7524 | 2.8333 / 2.7549 | 5.3788 / 4.7557 |
| 52 | 155 | 4.8900 / 4.4069 | 2.8677 / 2.8166 | 5.5721 / 4.9432 |
| 0 | 207 | 4.3172 / 4.3172 | — | 4.3172 / 4.3172 |

Fallback counts stayed at 135 windows through 155 hidden locations. With all 207 hidden, both models used Historical Average for all 3,411 windows. This policy switch explains the lower MAE at 100% hidden compared with 155 hidden. One nested mask per level cannot establish statistical robustness, optimal placement or the effect of a particular camera. Attention weights are not physical road connections. The experiment used no camera dropout training or camera optimization.

### Files

models/forecasting/gru_attention.pt and gru_attention.json hold the best weights and configuration. In outputs/forecasting/gru_attention/, training_history.csv, loss.png, training_report.json, smoke.json and baseline_check/smoke.json record training and checks. validation_metrics.csv and horizon_comparison.csv cover all five methods. missing_sensors.csv gives MAE, RMSE, MAPE and counts by group. Fallback columns refer to the whole scenario and are repeated across groups. availability.csv records every sensor selection. missing_sensors.png, mae.png, rmse.png and speed_traces.png show coverage effects, lead errors and 30-minute forecasts for 716328, 762329 and 774204.

## Task 9 — Severity from speed forecasts

### Definition and use

Use the Task 4 training-only free_flow.npz in its original sensor order. Each predicted speed in mph is divided by that sensor's reference after flooring finite negative forecasts to zero for severity only. The shared classify_ratios function uses the saved cutoffs. Low (0) means ratio ≥ 0.75, Medium (1) means 0.50 ≤ ratio < 0.75 and High (2) means ratio < 0.50. These remain provisional team research choices. No thresholds were tuned. No separate classifier was trained.

An observed METR-LA zero is a missing sentinel. A forecast of zero represents stopped traffic. Nonfinite forecasts have NaN ratios, false validity and Unknown (−1). Invalid forecasts on known truth count as misses in the Invalid column. Only unknown ground truth is excluded. No nonfinite forecasts occurred. Of 4,236,462 issued forecasts per model at full coverage, GRU produced 19 negatives (0.00045%) and attention 39 (0.00092%), of which 19 and 38 respectively had known truth. The other methods had none. At 52, 104, 155 and 207 hidden locations the negative counts were 15/6, 8/3, 8/1 and 0/0 for GRU/attention. No saved speed forecast or ground truth was changed.

```python
from src.forecasting.congestion_severity import predict_severity
from src.forecasting.gru_attention_model import AttentionForecast
from src.forecasting.targets import FreeFlow

flow = FreeFlow.load()
result = predict_severity(predicted_mph, sensor_ids, flow, forecast_times)
forecast = AttentionForecast.load()
result = forecast.predict_severity(history_mph, mask, sensor_ids, forecast_times,
                                   flow, availability=None, batch_size=32)
```

Use (B,6,207) predicted mph or the Task 8 history interface. Output fields labels, ratios, names, valid and clipped follow the speed shape. The last flag identifies physically clipped forecasts. sensor_ids and optional forecast_times (B,6) preserve alignment. The neural interface needs only historical values, original flags, sensor IDs, known times and the saved references. Input visibility never changes scoring eligibility.

### Validation

The Task 4 training summary selects Low as the constant majority reference. Of 4,236,462 validation cells (3,411 windows × six leads × 207 sensors), 296,047 were unknown. Scoring uses the same 3,940,415 cells per method, with 3,435,216 Low, 209,142 Medium and 296,057 High. Counts include overlapping windows. Balanced accuracy averages supported class recalls. Macro F1 weights the three classes equally. Weighted F1 weights by actual support. Undefined per-class divisions contribute zero. Empty evaluations yield undefined overall scores. All values below are fractions.

| Model | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 | High recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority Low | .8718 | .3333 | .3105 | .8121 | .0000 |
| Historical Average | .8912 | .6397 | .6375 | .8961 | .4757 |
| Persistence | .9300 | .7351 | .7347 | .9300 | .7816 |
| XGBoost | .9337 | .7333 | .7446 | .9341 | .7027 |
| GRU | .9382 | .7353 | .7515 | .9365 | .7596 |
| GRU + Masked Attention | .9407 | .7472 | .7607 | .9392 | .7848 |

The majority reference misses every Medium and High case despite 87.18% accuracy. Attention had the highest pooled macro F1. XGBoost had the highest High precision (.8570) and Medium recall (.5183). Attention classified 42,710 High cells as Medium and 21,005 as Low, and 35,219 Medium cells as High. Medium recall was only .4743. These are state classifications at each lead, not severe onset events.

| Minutes | Attention macro F1 | Attention High recall | Persistence High recall |
| --- | ---: | ---: | ---: |
| 5 | .8110 | .8790 | .8578 |
| 10 | .7812 | .8323 | .8172 |
| 15 | .7625 | .7966 | .7888 |
| 20 | .7478 | .7631 | .7646 |
| 25 | .7353 | .7321 | .7416 |
| 30 | .7254 | .7046 | .7188 |

### Preliminary missing-sensor check

Read Task 8's availability.csv directly (seed 42). Each pair is GRU / attention. Visible and hidden groups refer to selected locations, independent of natural observation gaps. Every scenario retains all genuine targets across the two groups.

| Visible / hidden | Overall macro F1 | Visible macro F1 | Hidden macro F1 | Visible High recall | Hidden High recall |
| --- | --- | --- | --- | --- | --- |
| 207 / 0 | .7515 / .7607 | .7515 / .7607 | — | .7596 / .7848 | — |
| 155 / 52 | .6890 / .7081 | .7488 / .7570 | .3639 / .4659 | .7650 / .7916 | .0199 / .1094 |
| 103 / 104 | .6157 / .6525 | .7474 / .7538 | .3645 / .4778 | .7659 / .7916 | .0201 / .1301 |
| 52 / 155 | .5118 / .5774 | .7479 / .7520 | .3689 / .4807 | .7474 / .7804 | .0170 / .1311 |
| 0 / 207 | .6375 / .6375 | — | .6375 / .6375 | — | .4757 / .4757 |

Both GRUs use Historical Average when the whole history is unavailable (135 windows at each partial or full visibility level and 3,411 when all hidden). The jump at complete hiding is a policy change. Attention missed most High cases at hidden locations even though it exceeded GRU recall. One nested mask per level cannot establish general robustness, an optimal budget or a placement strategy. Validation informed earlier checkpoint selection. No test evaluation was performed.

### Reproduce and inspect

Run from the project root with existing model artifacts, processed validation data, Task 4 summary and Task 8 availability CSV.

```powershell
$env:MPLCONFIGDIR = Join-Path $env:TEMP "metr-la-mpl"
.\.venv\Scripts\python.exe -X faulthandler -u -m src.forecasting.evaluate_severity
.\.venv\Scripts\python.exe -m pytest tests/forecasting -q
```

Under outputs/forecasting/severity/, overall_metrics.csv and horizon_metrics.csv cover the six methods including the constant reference. per_class.csv and confusion_matrices.csv include each horizon at full coverage and pooled results by coverage group. Filter minutes=0 for pooled results, requested_pct=0 for full availability and group=all for the entire network. Matrix rows are actual states and columns are predicted states. missing_sensors.csv and prediction_audit.csv contain group scores and forecast validity counts. Figures include macro_f1.png, high_recall.png, confusion_matrices.png, missing_sensors.png and timelines.png. The timelines use the first 288 validation targets at 30 minutes for the first, middle and last sorted IDs (716328, 762329, 774204).

All 49 forecasting tests passed in 16.67 seconds. Independent checks reproduced the classification metrics for all 68 report rows using scikit-learn on confusion counts, verified denominators against original validation masks, checked five PNGs and confirmed unchanged model, reference, availability and raw file hashes.

## Task 10 — Remaining congestion duration

At each observed Medium or High origin, count five-minute steps to the first observed Low and multiply by five. Task 4's saved training sensor p95 and ratio boundaries remain unchanged (High below 0.50, Medium from 0.50 to below 0.75, Low from 0.75). A gap before recovery makes timing unknown. Continuous congestion through the split boundary is right-censored. Missing origins are unknown and Low origins are inapplicable. None receives a zero target. Each sensor and origin counts once, so long episodes contribute repeatedly.

### Methods and training

Across 23,973 training windows and 207 sensors, both fitted estimators used all 580,322 completed origins of 612,513 active ones. We excluded 129 censored and 32,062 interrupted cases, plus 3,996,158 Low and 353,740 unknown origins. Complete-case regression estimates the mean among observable completions. Exclusions can favor shorter or better monitored episodes. This approach does not model censoring as survival analysis would.

- Historical uses the arithmetic mean for sensor and current severity, falling back to pooled severity then all completed training cases.
- The frozen GRU with Masked Attention supplies six forecast speeds. Task 9's first predicted Low gives a point from 5 through 30 minutes. Six active predictions mean only “beyond 30 minutes”. An invalid step before recovery makes timing unknown. The forecast cannot tell when a longer episode ends.
- XGBoost predicts raw minutes with squared error to target the arithmetic mean directly. Simply reversing a log transformation could underestimate that mean. Finite predictions are floored at five minutes with no horizon cap. The 52 features include 12 newest-first speeds and visibility flags, latest speed, count and age, mean/min/max/standard deviation over 3/6/12 readings, 5/15-minute changes, sensor index, cyclical origin time and weekday, observed severity, current and 15-minute lag ratios, consecutive active steps capped at 12, and active and High counts. No recovery or future measurements enter the features.

XGBoost 3.4.1 used CPU hist, four threads, seed 42, 160 trees, depth 8, learning rate 0.08, minimum child weight 10, max_bin 128 and subsample 0.9. Feature blocks of 32,768 rows built a 115.1 MiB float32 matrix. Fitting took 10.911 s and preparation plus fitting took 12.217 s.

### Validation

The 3,411 origins gave 706,077 sensor records, including 572,204 Low, 49,351 unknown and 84,522 active. Of those active, 82,584 completed, 1,938 had gaps and none were censored. Point coverage uses completed cases as denominator. All errors are in minutes.

| Method and subset | Points | Coverage | MAE | RMSE | Median absolute error |
|---|---:|---:|---:|---:|---:|
| Historical | 82,584 | 100% | 74.68 | 106.77 | 52.05 |
| XGBoost | 82,584 | 100% | 54.94 | 88.04 | 32.33 |
| Six-step reference (also common subset) | 14,842 | 17.97% | 11.09 | 29.55 | 5.00 |
| Historical on common subset | 14,842 | 17.97% | 40.06 | 59.76 | 25.97 |
| XGBoost on common subset | 14,842 | 17.97% | 18.56 | 33.13 | 9.70 |

The reference had the smallest common-subset error. Its own predictions select this subset, which includes 13,143 actual recoveries within 30 minutes. The other 67,742 completed cases had only a beyond-horizon indication. Comparing 11.09 directly with full-coverage errors would be misleading.

| Origin or actual duration | Completed | Historical MAE | XGBoost MAE | Reference MAE | Reference points |
|---|---:|---:|---:|---:|---:|
| Medium | 34,335 | 62.72 | 49.61 | 10.36 | 12,595 |
| High | 48,249 | 83.19 | 58.74 | 15.21 | 2,247 |
| Up to 30 min | 28,321 | 54.62 | 39.00 | 5.41 | 13,143 |
| Over 30 through 60 min | 11,611 | 57.75 | 42.57 | 24.26 | 1,048 |
| Over 60 min | 42,652 | 92.61 | 68.90 | 104.66 | 651 |

Recovery within 30 minutes is separately knowable for 83,901 active cases, including 28,321 recoveries and 55,580 continuously active through six steps even if a later gap occurs. We excluded 621 unknown outcomes. A point at or below 30 counts as yes and beyond counts as no. Accuracy / recall / F1 were 74.36% / 30.57% / 44.59% for historical, 78.96% / 44.41% / 58.76% for XGBoost and 79.84% / 46.41% / 60.85% for the reference.

### Preliminary availability checks and inference

Task 8 fixed masks (seed 42) leave the genuine targets intact. Both fitted methods covered every visible completed case. Visible unknown rates were zero for all methods, with beyond-only outcomes counted separately.

| Hidden sensors | Visible completed | Hidden completed | Visible XGBoost MAE | Visible reference point coverage |
|---:|---:|---:|---:|---:|
| 0 | 82,584 | 0 | 54.94 | 17.97% |
| 52 | 64,105 | 18,479 | 57.31 | 17.84% |
| 104 | 45,387 | 37,197 | 58.70 | 17.84% |
| 155 | 22,964 | 59,620 | 58.52 | 16.44% |
| 207 | 0 | 82,584 | undefined | undefined |

All methods abstained on every hidden origin (100% unknown, 0% point coverage, undefined error). Visible populations vary, and one mask per level cannot establish robustness. The observed state is required even when neighboring sensors are available.

Use `DurationModel.load().predict(history_mph, mask, sensor_ids, origins, availability=None, forecast=None)` from `src.forecasting.congestion_duration`. Pass chronological speeds and original masks (B,12,207), ordered IDs and B final history timestamps. Optional binary visibility accepts (207,), (12,207) or (B,12,207). It intersects genuine observations before deriving features or passing sanitized histories to the speed model. Supply a loaded `AttentionForecast` as forecast to include the six-step method. No future truth is needed.

The returned DataFrame identifies model, sensor_id, origin, current_state, state_source (observed or unknown, never inferred here), availability, status, minutes and recovery (nearest second). Check point_valid before using minutes. prediction_valid also accepts a beyond-only answer with NaN minutes and NaT recovery. beyond_horizon also flags fitted points over 30 minutes.

### Reproduction

```powershell
.\.venv\Scripts\python.exe -m src.forecasting.congestion_duration
.\.venv\Scripts\python.exe -m src.forecasting.evaluate_duration
.\.venv\Scripts\python.exe -m pytest tests/forecasting -q
```

Separate artifacts under `models/forecasting/` are duration.ubj, duration_means.npz and duration.json. Under `outputs/forecasting/duration/`, see training_report.json, validation_counts.json, overall_metrics.csv, duration_ranges.csv, severity_metrics.csv, recovery_30.csv, coverage.csv, missing_sensors.csv, actual_vs_predicted.png, errors.png and comparison.png.

All 56 tests passed in 15.77 s. Independent validation checks reproduced the grouped errors and recovery counts and verified the three plots. All 73 previously recorded file hashes matched. The test split remained reserved.

## Task 11 — Probability of entering High within 30 minutes

Task 9 predicts severity at individual timestamps. Here the outcome is at least one High in the next six five-minute observations given an observed Low or Medium now. Task 4 warning_labels uses the saved training p95 references and unchanged ratio thresholds. A confirmed High establishes a positive even across gaps. Six observed non-High states establish a negative. Other futures are unresolved. Missing origins and already High origins are ineligible, with separate statuses.

### Chronological protocol

Inclusive METR-LA timestamps in 2012. Each block starts fresh with 12 readings and reserves six future readings. First origin is start plus 55 minutes and last origin is end minus 30 minutes. Neither histories nor targets straddle boundaries. The fixed free-flow definitions use the original full training split, including selection, as required. Calibration and assessment are entirely later.

| Block | Start | End | Windows | Known | Positive | Negative | Unresolved eligible |
|---|---|---|---:|---:|---:|---:|---:|
| Fit | Mar 01 00:00 | May 15 07:05 | 21,669 | 3,778,390 | 161,322 | 3,617,068 | 76,215 |
| Selection | May 15 07:10 | May 23 07:05 | 2,287 | 411,979 | 19,445 | 392,534 | 4,586 |
| Calibration | May 23 07:10 | May 27 07:05 | 1,135 | 207,148 | 10,275 | 196,873 | 2,372 |
| Assessment | May 27 07:10 | Jun 04 04:45 | 2,259 | 384,376 | 13,565 | 370,811 | 9,791 |

- Global frequency was 4.2696% across all known fitting cases. Historical uses sensor, observed state and origin hour. Each estimate is (events + 50 × parent rate) / (count + 50). Parents successively pool over hours, sensors and states, falling back to global. Empty groups inherit the parent.
- XGBoost 3.4.1 binary logistic used a simple uniform draw without replacement (seed 42), 36,367 positive and 813,633 negative cases (4.2785%), no class weighting or rebalancing. Task 10's 52 history features include visible speeds and masks, changes, rolling statistics, ratios, current state, persistence, sensor index and origin calendar. Only labels use future observations. Float32 features built in 32,768-row blocks used 168.61 MiB for the sampled matrix, excluding library overhead.
- CPU histogram trees used four threads, depth 7, learning rate 0.08, minimum child weight 10, max_bin 128 and log-loss early stopping with patience 15. Selection favored the full 200 trees. Fit took 61.33 seconds and the full training pipeline took 67.92 seconds.
- Sigmoid calibration fits logistic regression on the frozen classifier margin z using only the calibration block. The mapping is sigmoid(1.017606 z + 0.099369). Calibration prevalence was 4.96%, versus 3.53% on assessment. The positive slope preserves rank.

### Assessment on the later validation block

All methods covered the same 384,376 known eligible outcomes (3.5291% positive). There were also 27,738 already High and 45,708 unknown origins. AP is average precision on the precision-recall curve. ECE is the count-weighted absolute gap between mean prediction and observed frequency in ten equal-width probability bins. Lower Brier, log loss and ECE are better.

| Method | AP | ROC-AUC | Brier | Log loss | ECE |
|---|---:|---:|---:|---:|---:|
| Global | .03529 | .50000 | .034100 | .153390 | .007405 |
| Historical | .51157 | .92861 | .022978 | .089107 | .004792 |
| XGBoost | .61587 | .94771 | .019996 | .076158 | .002791 |
| Sigmoid | .61587 | .94771 | .019973 | .076112 | .002718 |

Calibration improved the three aggregate errors slightly. Raw mean risk (3.496%) was closer to prevalence than calibrated mean risk (3.634%). The lowest bin contains 357,680 observations, so small ECE can obscure errors elsewhere. For example the highest bin predicted 92.82% and observed 97.24% across 653 cases.

The frozen attention model predicted any High in six steps in 3,438 cases. Of these, 3,059 were correct (88.98% precision, 22.55% recall, .3598 F1). Ranking the same number by calibrated probability found 2,947 (85.72%, 21.73%, .3466). Stable ties follow time then sensor order. This retrospective equal-count check favors attention at that volume. The deterministic reference supplies no probability. No operational cutoff was selected. The earlier attention checkpoint used validation during its own model selection, so this reference has prior exposure to the validation period. Overlapping windows within blocks also mean these are correlated observations.

### Availability and integration

Fixed Task 8 masks (seed 42) were applied only to input visibility. The known target population stayed constant. Visible coverage was 100% wherever applicable, hidden coverage 0%. No error is defined where all predictions abstain.

| Hidden locations | Visible known | Hidden known | Visible sigmoid AP | Visible Brier |
|---:|---:|---:|---:|---:|
| 0 | 384,376 | 0 | .61587 | .01997 |
| 52 | 286,686 | 97,690 | .62374 | .02076 |
| 104 | 192,074 | 192,302 | .65575 | .02050 |
| 155 | 96,360 | 288,016 | .66944 | .02104 |
| 207 | 0 | 384,376 | undefined | undefined |

These preliminary checks compare changing visible populations. Higher visible AP does not establish robustness. The classifier operates independently per sensor and cannot establish eligibility at a hidden origin. Known outcomes may overrepresent well-observed locations and positives confirmed despite gaps.

Use `OnsetModel.load().predict(history_mph, mask, sensor_ids, origins, availability=None)` from `src.forecasting.severe_probability`. Supply chronological mph histories and genuine masks (B,12,207), ordered IDs and B final timestamps. Optional visibility accepts (207,), (12,207) or (B,12,207). Hidden and forward-filled readings are excluded before feature computation. Output rows contain sensor_id, origin, current_state, probability (sigmoid), horizon_minutes, prediction_valid, availability and eligibility. Unknown and already_severe return NaN. The estimate method provides all four probability arrays. Neither interface needs future truth.

### Reproduction

```powershell
.\.venv\Scripts\python.exe -m src.forecasting.severe_probability
.\.venv\Scripts\python.exe -m src.forecasting.evaluate_probability
.\.venv\Scripts\python.exe -m pytest tests/forecasting/test_probability.py -q
```

Models under models/forecasting/ are onset.ubj, onset.npz, onset_flow.npz and onset.json. The probability directory under outputs/forecasting/ contains training_report.json, class_distribution.csv, metrics.csv, calibration.csv, attention_events.csv, matched_events.csv, coverage.csv, missing_sensors.csv and precision_recall, roc, distribution and reliability PNGs.

All 63 tests passed in 31.21 seconds with the isolation fixture below. Two older integration modules normally construct a temporary test split from the full raw series. To avoid accessing held-out data, this run replaced the raw loader in memory with reconstructed development observations and a synthetic tail. It checks split mechanics but does not verify raw file loading or real held-out values. No test files or datasets were changed by this substitution. An independent calculation reproduced the sigmoid coefficients, Brier score and matched true positives.

```powershell
$env:MPLCONFIGDIR = Join-Path $env:TEMP "metr-la-mpl"
@'
import pytest, pandas as pd
from src.forecasting import data_loader, preprocess
def development_fixture():
    frames = [preprocess.load_split(k) for k in ("train","validation")]
    data = pd.concat([x.where(m==1,0.) for x,m in frames])
    tail = pd.DataFrame(50.,index=pd.date_range(data.index[-1]+pd.Timedelta(minutes=5), periods=6854, freq="5min",name="timestamp"),columns=data.columns)
    return pd.concat([data,tail])
data_loader.load_metr_la = development_fixture
raise SystemExit(pytest.main(["tests/forecasting","-q","--tb=short"]))
'@ | .\.venv\Scripts\python.exe -
```

## Task 12 — Early warnings for severe onset

At an observed Low or Medium origin, warn when Task 11's frozen sigmoid probability of High in the next six five-minute steps is **at least 0.120**. Task 4 severity thresholds and training free-flow references are unchanged. A High confirms an event even across gaps. A negative requires six observed non-High steps. Unknown outcomes stay unscored.

### Threshold selection

Both blocks previously contributed to Task 11 assessment and earlier validation studies including attention checkpoint selection. Neither fitted the probability classifier or sigmoid. No retraining or recalibration occurred. These are reused development results.

| Validation block (2012, inclusive) | First and last origin | Windows | Known | Positive |
|---|---|---:|---:|---:|
| Selection May 27 07:10 through May 31 07:05 | May 27 08:05 through May 31 06:35 | 1135 | 214001 | 6726 |
| Assessment May 31 07:10 through June 4 04:45 | May 31 08:05 through June 4 04:15 | 1107 | 167543 | 6439 |

Each block constructs its own 12-step histories and six-step futures, dropping 17 cross-boundary windows. The first four days after calibration select thresholds from 0 through 1 in steps of .001. F2 = 5TP / (5TP + 4FN + FP) emphasizes missed events. F1 = 2TP / (2TP + FN + FP). Ties favor higher thresholds. The precision alternative maximizes recall at selection precision of at least 80% (otherwise highest precision). This is a provisional research goal. Undefined ratios are blank.

| Objective | Sigmoid cutoff | Selection precision | Recall | F1 | F2 | Historical cutoff |
|---|---:|---:|---:|---:|---:|---:|
| F2 | .120 | .4150 | .7481 | .5338 | .6446 | .160 |
| F1 | .275 | .5869 | .5965 | .5917 | .5945 | .281 |
| Higher precision | .629 | .8001 | .3213 | .4585 | .3650 | .655 |

### Later validation assessment

There were 175,288 eligible origins, 14,588 already High and 39,273 missing. All methods covered every eligible origin under normal availability. Of 11,058 proposed warnings, 252 had unresolved outcomes among 7,745 unresolved eligible labels. False alarms per 1,000 use known eligible outcomes. Attention checks for any predicted High. All thresholds were locked before assessment.

| Method | Scored warnings | TP | FP | TN | FN | Precision | Recall | F1 | F2 | False per 1,000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| No warning | 0 | 0 | 0 | 161104 | 6439 | undefined | 0 | 0 | 0 | 0 |
| Attention | 1368 | 1245 | 123 | 160981 | 5194 | .9101 | .1934 | .3189 | .2295 | .73 |
| Historical .160 | 10253 | 4014 | 6239 | 154865 | 2425 | .3915 | .6234 | .4809 | .5574 | 37.24 |
| Sigmoid .120 | 10806 | 4798 | 6008 | 155096 | 1641 | .4440 | .7451 | .5565 | .6561 | 35.86 |
| Sigmoid .275 | 6919 | 3980 | 2939 | 158165 | 2459 | .5752 | .6181 | .5959 | .6090 | 17.54 |
| Sigmoid .629 | 3120 | 2381 | 739 | 160365 | 4058 | .7631 | .3698 | .4982 | .4123 | 4.41 |

F2 selection produced 3.73% false positives among negatives and missed 25.49% of positive windows. Compared with .275 it gained 818 positive windows at the cost of 3,069 more false positives. The .629 option fell short of 80% precision on later dates.

### Timing and unique episodes

Of 4,798 true positives, 46 had a gap before first observed High that could conceal onset. Mean lead to first observed High was 12.62 minutes including these cases. The 4,752 uninterrupted detections averaged 12.54 minutes. Both had median 10 and range 5–30 minutes. Timing resolution is five minutes.

Each sensor's maximal consecutive High run is one severe episode. Either Medium or Low ends it, even though Task 10 duration continues through Medium. Gaps separate observed runs without confirming recovery. Of 2,155 runs, 155 touched missing data or block edges at either boundary and 70 more lacked a usable origin. Each remaining episode had an eligible origin whose first High was the run start without an intervening gap. Only that first High receives credit. Earliest warning means largest qualifying lead. No cooldown suppresses repeats.

| Method | Detected | Missed | Episode recall | Detected with repeats |
|---|---:|---:|---:|---:|
| No warning | 0 | 1930 | 0% | 0 |
| Attention | 839 | 1091 | 43.47% | 237 |
| Historical | 1756 | 174 | 90.98% | 872 |
| Sigmoid .120 | 1853 | 77 | 96.01% | 1013 |

Earliest episode warnings averaged 13.26 minutes, median 10, range 5–30. There were 2,846 extra warnings across the 54.67% of detected episodes with repeats. A single late hit can credit a whole episode.

| Lead minutes | Uninterrupted windows | Windows at least this early | Episodes | Episodes at least this early |
|---|---:|---:|---:|---:|
| 5 | 1850 | 100% | 828 | 100% |
| 10 | 983 | 61.07% | 314 | 55.32% |
| 15 | 660 | 40.38% | 159 | 38.37% |
| 20 | 509 | 26.49% | 115 | 29.79% |
| 25 | 411 | 15.78% | 100 | 23.58% |
| 30 | 339 | 7.13% | 337 | 18.19% |

### Preliminary Task 8 fixed masks

Seed 42 masks preserve all labels. Coverage includes all 175,288 eligible origins. Conditional metrics use known outcomes with predictions. System recall counts unavailable positives as misses. Lost hits isolate unavailable positives that received warnings at full coverage. Visible coverage was 100% and hidden coverage 0% where applicable.

| Hidden | Coverage | Abstentions | Visible recall | Unavailable positives | Lost hits | System recall | System episode recall |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 100% | 0 | 74.51% | 0 | 0 | 74.51% | 96.01% |
| 52 | 74.48% | 44739 | 74.68% | 1364 | 1008 | 58.86% | 75.28% |
| 104 | 49.30% | 88864 | 76.76% | 2928 | 2103 | 41.85% | 55.96% |
| 155 | 24.75% | 131911 | 76.29% | 4566 | 3369 | 22.19% | 30.36% |
| 207 | 0% | 175288 | undefined | 6439 | 4798 | 0% | 0% |

Fixed masks were checked against full-visibility decisions before counting visible episode hits. Visible populations change. One mask per level, correlated windows, uncertain onset and short validation periods limit conclusions. F2 does not encode actual costs of false alarms or repeated notifications.

### Interface and reproduction

Use `EarlyWarning.load().predict(history_mph, mask, sensor_ids, origins, availability=None)` from `src.forecasting.early_warning`. Supply chronological mph and genuine masks (B,12,207), ordered IDs and B last timestamps. Optional visibility accepts (207,), (12,207) or (B,12,207). Task 11 masks inputs before feature construction. No future truth is needed. The DataFrame provides sensor_id, origin, current_state, probability, horizon_minutes, threshold, warning_status, prediction_valid, eligibility, availability and abstention_reason. States are early_warning, no_warning, already_severe and insufficient_data. Hidden sensors, missing origins or unavailable probabilities abstain. NaN means unavailable. Infinite or out-of-range probabilities raise errors.

```powershell
$env:MPLCONFIGDIR = Join-Path $env:TEMP "metr-la-mpl"
.\.venv\Scripts\python.exe -m src.forecasting.evaluate_early_warning
.\.venv\Scripts\python.exe -m pytest tests/forecasting/test_early_warning.py -q
```

Configuration is stored in models/forecasting/early_warning.json and outputs/forecasting/early_warning/thresholds.json. Reports include thresholds.csv, overall.csv, baselines.csv, detected_windows.csv, lead_time.csv, episodes.csv, episode_metrics.csv, coverage.csv and missing_sensors.csv. Figures show precision/recall, F1/F2, false-alarm trade-off, lead times and a timeline for the sensor with the most observed High assessment origins (first in sensor order on ties).

Run the Task 11 isolated suite command above for all tests. All 71 passed in 16.62 seconds. Seven new tests use synthetic inputs or stubs. One uses saved artifacts and real validation histories and skips if the threshold file is absent. Legacy split checks used the synthetic tail described above. A separate validation pass through public inference reproduced the confusion matrix and verified warning counts and earliest leads for all 1,930 evaluable episodes. All five PNGs verified.

## Model Improvement 1 — Training with artificial sensor outages

This development experiment compares the original Task 8 attention checkpoint with a fresh instance of the same architecture. Only the new model learns with artificial outages. The encoder, four-head attention, time and ID inputs, head, residual, true masks, scaler and severity thresholds are unchanged. Both checkpoints support the original interface.

### Protocol

A dedicated NumPy generator (seed 42) independently selects 0%, 25%, 50% or 75% hiding with equal probability per training window on each pass. A fresh random permutation hides exactly 0, 52, 104 or 155 of 207 locations for all 12 historical timestamps. Visibility is the intersection with genuine observation flags. Both speed and flag channels are zeroed where unavailable before entering the encoder. Train-only pointwise standardization is independent of other readings. No hidden value contributes to features, residuals or attention memory. Hidden queries can still use learned identity and attend to observed neighbors. All genuine future targets remain in the loss, including hidden locations.

Training uses 23,973 chronological training windows shuffled per epoch, 27,652,037 valid forecast cells, seed 42, Adam at .001, batch 32, clipping at norm 1, patience four and a 12-epoch cap. Each epoch scores all 3,411 validation windows and 3,940,415 genuine cells four times. The objective is the arithmetic mean of pooled masked standardized MAE before fallback over Task 8 masks hiding 0%, 25%, 50% and 75%. The first minimum wins. Task 8 selected solely on normal visibility. This difference in selection means the comparison measures both changes together.

Evaluation uses original mph and Task 9 severity on identical genuine targets. For samples with no visible history anywhere, both neural models use the frozen Historical Average (HA). The 100% outage therefore measures fallback. Visible and hidden refer to external availability irrespective of natural gaps. Empty groups have undefined scores. High precision follows Task 9's zero convention when no High predictions exist in a nonempty group.

Task 8 masks come directly from its availability.csv (seed 42). Additional permutations use seeds 101–105, nested across partial levels within each seed. Summary means and sample standard deviations (denominator four) cover only these five new masks. They describe sensitivity to location selection on the same validation series. They do not measure training-seed uncertainty. Windows overlap and validation informed checkpoint selection. No test data, placement optimization or downstream retraining was used.

### Execution and checkpoint selection

The RTX 3050 initially appeared disconnected (CM_PROB_PHANTOM). CPU smoke testing succeeded. When CUDA became available the CPU training attempt was stopped before checkpointing. The first GPU smoke process wrote its report then exited 1 without traceback. Its cause remains unresolved. Repeating with faulthandler yielded identical losses and exit 0. Smoke testing used 384 training and 96 validation windows per validation mask. A separate fresh CUDA process trained for 342.34 seconds (PyTorch 2.11.0+cu128, RTX 3050 Laptop GPU, one CPU thread, zero workers, math attention, deterministic cuDNN). Peak allocation was 805.06 MiB, reservation 1,144 MiB and peak Windows process working set 1,462.43 MiB. The full run and final evaluation exited normally.

Over 12 epochs the four training scenarios occurred 72,319 / 72,106 / 71,876 / 71,375 times. Epoch 12 minimized the objective at 0.327224. A new process loaded the saved weights and reproduced all four losses exactly (0.300288 / 0.316572 / 0.334651 / 0.357385 rounded). The control and dropout models used fallback on 135 validation windows at every non-total outage level and on all 3,411 at complete outage.

### Task 8 masks (seed 42)

Hidden percentages are nominal. Partial masks hide 52, 104 and 155 sensors. Historical denotes HA. Accuracy, macro F1, High precision and High recall are fractions. Speed errors use mph and MAPE uses percent.

| Hidden % | Group | Model | MAE | RMSE | MAPE | Accuracy | Macro F1 | High precision | High recall |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | all | Control | 2.6165 | 5.2470 | 6.879 | 0.9407 | 0.7607 | 0.8301 | 0.7848 |
| 0 | all | Dropout | 2.6473 | 5.2862 | 7.075 | 0.9399 | 0.7551 | 0.8369 | 0.7666 |
| 0 | all | Historical | 4.3172 | 8.0737 | 12.598 | 0.8912 | 0.6375 | 0.7664 | 0.4757 |
| 25 | all | Control | 3.1565 | 6.3495 | 9.250 | 0.9277 | 0.7081 | 0.8290 | 0.6451 |
| 25 | all | Dropout | 2.8205 | 5.7550 | 7.827 | 0.9354 | 0.7376 | 0.8257 | 0.7355 |
| 25 | all | Historical | 4.3172 | 8.0737 | 12.598 | 0.8912 | 0.6375 | 0.7664 | 0.4757 |
| 25 | hidden | Control | 4.5322 | 8.5841 | 15.655 | 0.8948 | 0.4659 | 0.8849 | 0.1094 |
| 25 | hidden | Dropout | 3.1169 | 6.6581 | 9.460 | 0.9275 | 0.6825 | 0.7805 | 0.5993 |
| 25 | hidden | Historical | 3.8767 | 7.5479 | 10.991 | 0.9003 | 0.6417 | 0.7461 | 0.4441 |
| 25 | visible | Control | 2.6933 | 5.3925 | 7.093 | 0.9387 | 0.7570 | 0.8271 | 0.7916 |
| 25 | visible | Dropout | 2.7206 | 5.4170 | 7.278 | 0.9380 | 0.7528 | 0.8360 | 0.7728 |
| 25 | visible | Historical | 4.4656 | 8.2432 | 13.140 | 0.8881 | 0.6356 | 0.7717 | 0.4843 |
| 50 | all | Control | 3.7524 | 7.4497 | 12.018 | 0.9147 | 0.6525 | 0.8276 | 0.4948 |
| 50 | all | Dropout | 3.0221 | 6.2714 | 8.742 | 0.9301 | 0.7213 | 0.8120 | 0.7008 |
| 50 | all | Historical | 4.3172 | 8.0737 | 12.598 | 0.8912 | 0.6375 | 0.7664 | 0.4757 |
| 50 | hidden | Control | 4.7557 | 9.0697 | 16.845 | 0.8942 | 0.4778 | 0.8798 | 0.1301 |
| 50 | hidden | Dropout | 3.2697 | 7.0403 | 10.129 | 0.9257 | 0.6839 | 0.7890 | 0.6091 |
| 50 | hidden | Historical | 4.1023 | 7.9230 | 12.047 | 0.8989 | 0.6378 | 0.7616 | 0.4613 |
| 50 | visible | Control | 2.7549 | 5.3752 | 7.218 | 0.9351 | 0.7538 | 0.8211 | 0.7916 |
| 50 | visible | Dropout | 2.7759 | 5.3994 | 7.363 | 0.9346 | 0.7511 | 0.8274 | 0.7755 |
| 50 | visible | Historical | 4.5309 | 8.2208 | 13.146 | 0.8835 | 0.6369 | 0.7702 | 0.4874 |
| 75 | all | Control | 4.4069 | 8.3650 | 14.454 | 0.8995 | 0.5774 | 0.8248 | 0.3130 |
| 75 | all | Dropout | 3.2586 | 6.7268 | 9.596 | 0.9232 | 0.6976 | 0.7952 | 0.6504 |
| 75 | all | Historical | 4.3172 | 8.0737 | 12.598 | 0.8912 | 0.6375 | 0.7664 | 0.4757 |
| 75 | hidden | Control | 4.9432 | 9.1034 | 16.753 | 0.8880 | 0.4807 | 0.8594 | 0.1311 |
| 75 | hidden | Dropout | 3.4035 | 7.0616 | 10.198 | 0.9196 | 0.6760 | 0.7830 | 0.6066 |
| 75 | hidden | Historical | 4.2228 | 7.9370 | 12.113 | 0.8940 | 0.6360 | 0.7685 | 0.4725 |
| 75 | visible | Control | 2.8166 | 5.6333 | 7.637 | 0.9337 | 0.7520 | 0.8107 | 0.7804 |
| 75 | visible | Dropout | 2.8290 | 5.6181 | 7.810 | 0.9336 | 0.7523 | 0.8213 | 0.7628 |
| 75 | visible | Historical | 4.5972 | 8.4661 | 14.037 | 0.8828 | 0.6413 | 0.7613 | 0.4838 |
| 100 | all | Control | 4.3172 | 8.0737 | 12.598 | 0.8912 | 0.6375 | 0.7664 | 0.4757 |
| 100 | all | Dropout | 4.3172 | 8.0737 | 12.598 | 0.8912 | 0.6375 | 0.7664 | 0.4757 |
| 100 | all | Historical | 4.3172 | 8.0737 | 12.598 | 0.8912 | 0.6375 | 0.7664 | 0.4757 |

Full coverage MAE increased by 0.03082 mph (1.18%), RMSE by 0.03925 mph and MAPE by 0.1953 percentage points. High precision improved by 0.68 percentage points while recall dropped by 1.82 points. At 104 hidden locations the new model cut hidden MAE from 4.7557 to 3.2697 mph and raised hidden recall from .1301 to .6091, with lower High precision (.8798 to .7890). The visible-location MAE rose by .0210 mph. The control remains useful at full coverage.

### Additional masks (mean ± sample SD)

| Hidden % | Group | Model | MAE mph | High recall |
|---:|---|---|---:|---:|
| 25 | all | Control | 3.270 ± 0.019 | 0.6135 ± 0.0182 |
| 25 | all | Dropout | 2.848 ± 0.020 | 0.7292 ± 0.0085 |
| 25 | all | Historical | 4.317 ± 0.000 | 0.4757 ± 0.0000 |
| 25 | hidden | Control | 5.281 ± 0.126 | 0.1550 ± 0.0410 |
| 25 | hidden | Dropout | 3.526 ± 0.117 | 0.6355 ± 0.0391 |
| 25 | hidden | Historical | 4.543 ± 0.133 | 0.4821 ± 0.0447 |
| 25 | visible | Control | 2.592 ± 0.016 | 0.7821 ± 0.0156 |
| 25 | visible | Dropout | 2.619 ± 0.017 | 0.7631 ± 0.0147 |
| 25 | visible | Historical | 4.241 ± 0.045 | 0.4727 ± 0.0157 |
| 50 | all | Control | 3.869 ± 0.048 | 0.4570 ± 0.0359 |
| 50 | all | Dropout | 3.051 ± 0.019 | 0.6916 ± 0.0072 |
| 50 | all | Historical | 4.317 ± 0.000 | 0.4757 ± 0.0000 |
| 50 | hidden | Control | 5.118 ± 0.134 | 0.1300 ± 0.0196 |
| 50 | hidden | Dropout | 3.469 ± 0.072 | 0.6119 ± 0.0321 |
| 50 | hidden | Historical | 4.387 ± 0.098 | 0.4650 ± 0.0338 |
| 50 | visible | Control | 2.610 ± 0.053 | 0.7847 ± 0.0287 |
| 50 | visible | Dropout | 2.630 ± 0.049 | 0.7690 ± 0.0267 |
| 50 | visible | Historical | 4.247 ± 0.098 | 0.4833 ± 0.0318 |
| 75 | all | Control | 4.507 ± 0.085 | 0.2974 ± 0.0230 |
| 75 | all | Dropout | 3.312 ± 0.064 | 0.6398 ± 0.0191 |
| 75 | all | Historical | 4.317 ± 0.000 | 0.4757 ± 0.0000 |
| 75 | hidden | Control | 5.112 ± 0.130 | 0.1238 ± 0.0094 |
| 75 | hidden | Dropout | 3.517 ± 0.100 | 0.5943 ± 0.0125 |
| 75 | hidden | Historical | 4.314 ± 0.065 | 0.4703 ± 0.0118 |
| 75 | visible | Control | 2.702 ± 0.083 | 0.7797 ± 0.0246 |
| 75 | visible | Dropout | 2.700 ± 0.083 | 0.7663 ± 0.0294 |
| 75 | visible | Historical | 4.326 ± 0.192 | 0.4879 ± 0.0308 |

Across all 15 additional partial configurations, dropout reduced hidden MAE by 1.50–1.81 mph and improved hidden High recall by 43.85–51.88 percentage points relative to control. Visible High recall decreased in all 15. These results concern speed and derived severity only. The duration and probability models still need observable origin states. Neither their performance nor the existing warning policy can be inferred from these improvements.

### Member 3 interface and reproduction

```python
from src.forecasting.gru_attention_model import AttentionForecast
from src.forecasting.train_gru_attention_dropout import CHECKPOINT

control = AttentionForecast.load(device="cpu")
dropout = AttentionForecast.load(path=CHECKPOINT, device="cpu")
for forecast in (control, dropout):
    mph, fallback = forecast.predict(
        history_mph, observation_mask, sensor_ids, forecast_times,
        availability=availability, return_fallback=True,
    )
```

Supply original mph and genuine masks (B,12,207), ordered IDs and six known future times per origin (B,6). Use binary availability (207,), (12,207) or (B,12,207). Both models return (B,6,207) mph and a per-window fallback indicator. Feed identical windows, masks and times into each and retain genuine target validity across every location. Loading the new checkpoint requires no training. Omit the path to load the unchanged control.

```powershell
$env:MPLCONFIGDIR = Join-Path $env:TEMP "metr-la-mpl"
.\.venv\Scripts\python.exe -X faulthandler -u -m src.forecasting.train_gru_attention_dropout --smoke
.\.venv\Scripts\python.exe -X faulthandler -u -m src.forecasting.train_gru_attention_dropout
.\.venv\Scripts\python.exe -X faulthandler -u -m src.forecasting.evaluate_gru_attention_dropout
.\.venv\Scripts\python.exe -m pytest tests/forecasting/test_attention_dropout.py -q
```

The evaluator also supports --stage references then --stage dropout for separate runs as used here. Run references first on the same data to avoid stale CSVs. Training writes only the new gru_attention_dropout.pt and .json under models/forecasting plus experiment reports. Under outputs/forecasting/gru_attention_dropout, training_history.csv lists all selection scores. training_report.json records the winner. availability.csv identifies every mask. overall.csv and horizons.csv include speed and severity by group. task8_comparison.csv isolates original masks. robustness.csv gives all seven means and SDs including each horizon. paired_differences.csv subtracts control from dropout. In pooled rows minutes=0 denotes all six leads. Four PNGs show losses, MAE, High recall and horizon comparisons.

The Task 11 isolated suite command passed all 76 tests in 19.36 seconds. Three new synthetic tests cover dropout, supervision, perturbations and serialization. Two parameterized cases use real validation histories and freshly loaded CPU checkpoints, including HA fallback. Legacy split tests use a synthetic tail. The recomputed control matched all 13 nonempty Task 8 groups within floating-point rounding. All 116 pre-existing model and output files checked by SHA-256 were unchanged.

## Model Improvement 3 — Coverage-aware probability of severe onset

### What the probabilities mean

Let X be the visible history, calendar and sensor identity, H the event that the current state is High and F any High in the next six five-minute steps. Using Task 4's unchanged p95 references and severity thresholds, the system returns three quantities.

- q = P(H | X). When current speed is observed, this is exactly zero or one. Otherwise it is a learned probability, and current_state stays Unknown.
- c = P(F | non-High now, X). It answers a conditional question even for a hidden origin. It is undefined at an observed High origin.
- j = P(non-High now and F | X) = (1 − q)c. This marginalizes current-state uncertainty. An observed High origin has j = 0 because a new onset is ineligible, even if congestion persists. This is not the probability of any future High regardless of current state.

For example, with q = .75 and c = .40 the joint risk is .10. The reported probabilities describe different populations. A high c alone at a hidden sensor cannot establish eligibility. No hard state assignment, alert threshold or warning is generated.

### Architecture and training

The Improvement 1 dropout checkpoint runs in evaluation mode without gradients. Visibility combines genuine readings, positive finite speeds and the external mask before standardization and encoding. Both heads receive the same 110 inputs per sensor. These comprise 64 attention context values, eight learned identity coordinates, twelve historical speed/free-flow ratios and their twelve visibility flags, six frozen forecast ratios, four cyclical origin calendar values, free-flow mph divided by 65, origin visibility, fraction of history visible and fraction of locations with any history. Hidden ratios are zeroed. A temporary forward hook reads the frozen attention output. Use sequential calls per model instance.

Two separate 110 → 48 → 16 → 1 networks with ReLU hidden layers produce logits. The state head uses only artificially hidden origins with valid state labels. The onset head uses resolved Low/Medium origins across both visibility groups. Missing current labels never supervise either head. Known positive outcomes can contain gaps. A negative needs all six observations. Each block has its own complete 12+6 windows. Only the first block updates network weights. The selection block chooses the lowest binary cross entropy epoch for each head. Sigmoid regression on logits uses only the calibration block, separately for hidden state, observed onset and hidden onset. Joint risk combines the two calibrated components without a second fit.

| Block in 2012, inclusive | Windows | State labels | Onset labels |
|---|---:|---:|---:|
| Fit Mar 1 00:00 to May 15 07:05 | 21,669 | 358,270 | 876,247 |
| Select May 15 07:10 to May 23 07:05 | 2,287 | 171,932 | 411,979 |
| Calibrate May 23 07:10 to May 27 07:05 | 1,135 | 85,795 | 207,148 |
| Assess May 27 07:10 to Jun 4 04:45 | 2,259 | 421,905 known | 384,376 eligible and resolved |

A uniform outage level per window hides 0, 52, 104 or 155 random sensors across the full history. Seeds 42, 43 and 44 independently generate training, selection and calibration scenarios. Fit samples 48 sensor rows per window without replacement after encoding all locations. Training used 25,840 High and 37,595 onset positives, no reweighting, seed 42, Adam .002, batches of 4,096 and 12 epochs. Both heads selected epoch 12. Calibration had 8,180 High among hidden state labels, 6,236 onsets in 130,372 observed cases and 4,039 in 76,776 hidden cases. Training through calibration took 29.56 s on CUDA.

The frozen backbone saw the fitting and selection periods in its original training. Its checkpoint selection used validation including the later calibration and assessment dates. In-sample frozen features and previous development reuse limit independence. These are validation results. The reserved test split was untouched.

### Evaluation populations and references

Assessment has 394,167 known non-High origins, 27,738 already High and 45,708 unknown origins. Of the non-High cases, 9,791 lack a resolved outcome. The conditional population contains 13,565 positives and 370,811 negatives. Joint evaluation adds all 27,738 known High origins as structural negatives, giving 412,114 cases. Current-state scoring also includes unresolved futures. Visible state scores are exact observations and provide no evidence about hidden-state inference.

Heads and Raw denote calibrated and original logits converted to probabilities. Sigmoid, Historical and Global are Task 11 controls. They abstain on hidden origins. For joint scoring their observed High cases receive zero. HourPrior uses only fit-block frequencies by sensor and hour, smoothed with 50 pseudo-observations from sensor then global rates, and uses the observed current state when visible. This independent offline reference remains available at total outage. The proposed estimator abstains if no historical observation is visible anywhere. Coverage is issued predictions divided by the target population. Compare controls on visible rows, never against the broader mixed population without accounting for coverage. AP is average precision. ECE uses ten equal-width probability bins weighted by count. Lower Brier, log loss and ECE are better.

### Measured results on original Task 8 masks

Percent hidden is nominal. Counts refer to scored sensor–origin pairs. Under every partial mask and normal coverage the new system covered 100% of each evaluable population, including hidden locations. Task 11 conditional coverage was 100% on visible and 0% on hidden, giving 49.97% overall with 104 hidden. At total outage the live systems both abstained (0% coverage). Metrics exclude unknown labels. Coverage on evaluable rows does not imply all raw windows have observations.

| Hidden % | Group | Target | Method | Scored | Prevalence | AP | ROC-AUC | Brier | Log loss | ECE |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | all | conditional | Heads | 384376 | 0.0353 | 0.6581 | 0.9532 | 0.01863 | 0.07120 | 0.00201 |
| 0 | all | conditional | Raw | 384376 | 0.0353 | 0.6581 | 0.9532 | 0.01865 | 0.07120 | 0.00217 |
| 0 | all | conditional | Sigmoid | 384376 | 0.0353 | 0.6159 | 0.9477 | 0.01997 | 0.07611 | 0.00272 |
| 0 | all | conditional | Historical | 384376 | 0.0353 | 0.5116 | 0.9286 | 0.02298 | 0.08911 | 0.00479 |
| 0 | all | conditional | HourPrior | 384376 | 0.0353 | 0.2395 | 0.8911 | 0.03063 | 0.11357 | 0.00998 |
| 25 | all | state | Heads | 421905 | 0.0657 | 0.9856 | 0.9985 | 0.00564 | 0.02042 | 0.00094 |
| 25 | all | conditional | Heads | 384376 | 0.0353 | 0.6417 | 0.9500 | 0.01916 | 0.07342 | 0.00291 |
| 25 | all | joint | Heads | 412114 | 0.0329 | 0.6057 | 0.9489 | 0.01906 | 0.07255 | 0.00281 |
| 50 | all | state | Heads | 421905 | 0.0657 | 0.9513 | 0.9936 | 0.01138 | 0.04139 | 0.00245 |
| 50 | all | conditional | Heads | 384376 | 0.0353 | 0.6248 | 0.9465 | 0.01975 | 0.07585 | 0.00335 |
| 50 | all | joint | Heads | 412114 | 0.0329 | 0.5495 | 0.9403 | 0.02073 | 0.07879 | 0.00317 |
| 50 | visible | conditional | Heads | 192074 | 0.0386 | 0.6872 | 0.9567 | 0.01930 | 0.07316 | 0.00347 |
| 50 | visible | joint | Heads | 207327 | 0.0358 | 0.6872 | 0.9600 | 0.01788 | 0.06777 | 0.00322 |
| 50 | visible | conditional | Raw | 192074 | 0.0386 | 0.6872 | 0.9567 | 0.01929 | 0.07302 | 0.00251 |
| 50 | visible | joint | Raw | 207327 | 0.0358 | 0.6872 | 0.9600 | 0.01787 | 0.06765 | 0.00233 |
| 50 | visible | conditional | Sigmoid | 192074 | 0.0386 | 0.6558 | 0.9517 | 0.02050 | 0.07767 | 0.00288 |
| 50 | visible | joint | Sigmoid | 207327 | 0.0358 | 0.6558 | 0.9554 | 0.01899 | 0.07195 | 0.00266 |
| 50 | visible | conditional | Historical | 192074 | 0.0386 | 0.5520 | 0.9337 | 0.02377 | 0.09160 | 0.00689 |
| 50 | visible | joint | Historical | 207327 | 0.0358 | 0.5520 | 0.9387 | 0.02203 | 0.08486 | 0.00639 |
| 50 | visible | conditional | HourPrior | 192074 | 0.0386 | 0.2601 | 0.8912 | 0.03306 | 0.12096 | 0.01179 |
| 50 | visible | joint | HourPrior | 207327 | 0.0358 | 0.2601 | 0.8995 | 0.03063 | 0.11206 | 0.01092 |
| 50 | hidden | state | Heads | 209815 | 0.0595 | 0.8083 | 0.9717 | 0.02288 | 0.08323 | 0.00493 |
| 50 | hidden | conditional | Heads | 192302 | 0.0320 | 0.5420 | 0.9335 | 0.02019 | 0.07855 | 0.00459 |
| 50 | hidden | joint | Heads | 204787 | 0.0300 | 0.3216 | 0.9121 | 0.02361 | 0.08995 | 0.00440 |
| 50 | hidden | state | Raw | 209815 | 0.0595 | 0.8083 | 0.9717 | 0.02282 | 0.08292 | 0.00341 |
| 50 | hidden | conditional | Raw | 192302 | 0.0320 | 0.5420 | 0.9335 | 0.02019 | 0.07834 | 0.00362 |
| 50 | hidden | joint | Raw | 204787 | 0.0300 | 0.3230 | 0.9122 | 0.02359 | 0.08970 | 0.00389 |
| 50 | hidden | state | HourPrior | 209815 | 0.0595 | 0.4163 | 0.9182 | 0.04274 | 0.14440 | 0.00872 |
| 50 | hidden | conditional | HourPrior | 192302 | 0.0320 | 0.2114 | 0.8903 | 0.02821 | 0.10618 | 0.00817 |
| 50 | hidden | joint | HourPrior | 204787 | 0.0300 | 0.1727 | 0.8741 | 0.02684 | 0.10478 | 0.00617 |
| 75 | all | state | Heads | 421905 | 0.0657 | 0.8910 | 0.9839 | 0.01828 | 0.06620 | 0.00326 |
| 75 | all | conditional | Heads | 384376 | 0.0353 | 0.5892 | 0.9391 | 0.02083 | 0.08028 | 0.00346 |
| 75 | all | joint | Heads | 412114 | 0.0329 | 0.4522 | 0.9245 | 0.02324 | 0.08823 | 0.00318 |

With no artificial outage conditional AP increased from .6159 to .6581 relative to XGBoost. At 104 hidden, on the identical 192,074 visible eligible rows, AP increased from .6558 to .6872 and Brier decreased from .02050 to .01930. However, visible ECE rose from .00288 to .00347. On the hidden eligible population the hour prior had AP .2114 against .5420 for the new method. On the broader hidden joint population AP was .3216 versus .1727. The gap between conditional and joint scores reflects different tasks and populations. Uncertainty about who is already High matters.

Sigmoid scaling did not consistently improve calibration. At 104 hidden, hidden state ECE increased from .00341 to .00493 and hidden conditional ECE from .00362 to .00459. Joint hidden AP fell from .3230 to .3216. Calibration prevalence and conditions vary by date and location. The assessment results did not change the saved mapping.

The deterministic dropout reference checks whether any future forecast reaches High, scored only where the genuine origin is eligible and outcome resolved. It supplies a binary prediction. We compared the same count of top-ranked conditional probabilities per group with stable ties, without selecting a warning threshold. At 104 hidden, overall the speed reference detected 3,148 true positives in 4,072 predictions (precision .7731, recall .2321). The new ranking found 3,444 (.8458, .2539). Restricted to hidden sensors the comparison was 1,667 versus 1,821 hits in 2,458 predictions each. Visible counts tied at 1,481 in 1,614. Ranking separately within groups can change totals. This retrospective comparison assumes eligibility for scoring and cannot determine live hidden eligibility.

### Additional masks from Improvement 1

Read availability.csv directly and cross-checked seed 42 with Task 8. Seeds 101–105 supply five additional configurations per partial level. These are means and sample standard deviations for the calibrated heads only. See robustness.csv for every metric and comparator.

| Hidden % | Group | Target | AP mean ± SD | Brier mean ± SD |
|---|---|---|---:|---:|
| 25 | all | conditional | 0.6387 ± 0.0036 | 0.01924 ± 0.00009 |
| 25 | all | joint | 0.5880 ± 0.0130 | 0.01957 ± 0.00035 |
| 25 | hidden | conditional | 0.6000 ± 0.0452 | 0.02141 ± 0.00262 |
| 25 | hidden | joint | 0.3468 ± 0.0219 | 0.02632 ± 0.00333 |
| 25 | hidden | state | 0.8266 ± 0.0394 | 0.02495 ± 0.00204 |
| 25 | visible | conditional | 0.6513 ± 0.0134 | 0.01851 ± 0.00079 |
| 25 | visible | joint | 0.6513 ± 0.0134 | 0.01729 ± 0.00076 |
| 50 | all | conditional | 0.6144 ± 0.0071 | 0.02004 ± 0.00022 |
| 50 | all | joint | 0.5157 ± 0.0190 | 0.02160 ± 0.00046 |
| 50 | hidden | conditional | 0.5704 ± 0.0301 | 0.02151 ± 0.00156 |
| 50 | hidden | joint | 0.3292 ± 0.0142 | 0.02588 ± 0.00179 |
| 50 | hidden | state | 0.8033 ± 0.0294 | 0.02520 ± 0.00158 |
| 50 | visible | conditional | 0.6539 ± 0.0277 | 0.01854 ± 0.00127 |
| 50 | visible | joint | 0.6539 ± 0.0277 | 0.01730 ± 0.00123 |
| 75 | all | conditional | 0.5775 ± 0.0092 | 0.02110 ± 0.00025 |
| 75 | all | joint | 0.4289 ± 0.0160 | 0.02372 ± 0.00035 |
| 75 | hidden | conditional | 0.5486 ± 0.0176 | 0.02142 ± 0.00059 |
| 75 | hidden | joint | 0.3144 ± 0.0104 | 0.02539 ± 0.00090 |
| 75 | hidden | state | 0.7922 ± 0.0089 | 0.02569 ± 0.00139 |
| 75 | visible | conditional | 0.6469 ± 0.0307 | 0.02016 ± 0.00190 |
| 75 | visible | joint | 0.6469 ± 0.0307 | 0.01872 ± 0.00169 |

Across additional 50% masks, mean visible conditional AP was .6539 versus .6200 for XGBoost. Mean hidden conditional AP was .5704 versus .2266 for HourPrior. Hidden joint AP was only .3292. A single neural training seed, shared validation period, temporally overlapping windows and fixed spatial masks limit conclusions. Time-varying masks are accepted but not validated here. Training hides whole histories, so natural origin gaps with earlier readings can differ from training conditions. The state estimate is a binary posterior over High versus non-High. No Low versus Medium imputation, confidence interval or independent calibration guarantee is provided.

### Inference and reproduction

```python
from src.forecasting.coverage_aware_probability import CoverageProbability

model = CoverageProbability.load(device="cpu")
result = model.predict(history_mph, observation_mask, sensor_ids, origins, availability)
```

Use batches of about 32 histories. Supply chronological mph and observation masks (B,12,207), ordered IDs, B final history timestamps and optional availability (207,), (12,207) or (B,12,207). No future observations are needed. The DataFrame includes sensor_id, origin, horizon_minutes, availability, current_state, state_source, current_high_probability, conditional_onset_probability, joint_onset_probability, prediction_valid, conditional_valid, uncertainty and source. Observed High has a valid joint zero and undefined conditional estimate. Hidden or missing origins with accessible network history report estimated state provenance, latent_state uncertainty and no categorical assertion. Total absence returns no_visible_history, abstain and NaN probabilities. The live API never presents offline priors as measurements. Task 12's threshold belongs to its original estimator only.

```powershell
$env:MPLCONFIGDIR = Join-Path $env:TEMP "metr-la-mpl"
.\.venv\Scripts\python.exe -X faulthandler -u -m src.forecasting.train_coverage_aware_probability
.\.venv\Scripts\python.exe -X faulthandler -u -m src.forecasting.evaluate_coverage_aware_probability
.\.venv\Scripts\python.exe -m pytest tests/forecasting/test_coverage_aware_probability.py -q
```

The model stem models/forecasting/coverage_aware_probability has .pt head weights and calibration with backbone hash, .json training metadata and .npz offline priors. Outputs in outputs/forecasting/coverage_aware_probability include metrics.csv, current_state.csv, coverage.csv, calibration.csv, deterministic.csv, robustness.csv, detection_robustness.csv, training_history.csv, training.json, assessment.json, precision_recall.png and reliability.png. Plots show visible and hidden results at 104 hidden. All-mask curves are recorded as calibration bins for reliability analysis.

The isolated Task 11 suite command above passed all 83 tests in 23.49 seconds. New tests include three synthetic checks, one real chronological separation check and three saved-model checks with constructed histories. Legacy loader tests used the documented synthetic tail. Fresh-process evaluation and a separate public-interface pass reproduced state, conditional and joint AP, ROC-AUC, Brier and log loss on visible and hidden validation rows for the original 50% mask. Both plots opened successfully. SHA-256 checks matched all 135 previously recorded model and output files.

## Model Improvement 4 — Conditional duration under partial coverage

### Meaning and model

Let A mean current Medium or High, i.e. valid speed below 75% of the original sensor training p95. The new state head estimates P(A | visible history). Improvement 3's probability of High alone would omit Medium. Where a genuine current observation is visible, A is known and the probability is exactly zero or one. At hidden or naturally missing origins, the current severity remains Unknown. The model labels its active/inactive decision as estimated using a diagnostic 0.5 classification cutoff. This does not affect the early-warning policy.

The separate duration head estimates minutes until the first observed Low **assuming A is true**. The selected absolute-error loss targets a conditional median among completed cases. Duration is never multiplied by the state probability. A hidden sensor with low estimated activity still receives a hypothetical duration and timestamp. Observed Low returns no duration. With no visible observations anywhere in a history, both heads abstain (NaN, NaT). The minimum valid duration is five minutes. There is no 30-minute cap.

The frozen Improvement 1 dropout GRU supplies features through Improvement 3's feature extractor. Neither probability head is used or updated. Inputs comprise 64 attention values, 8 identity coordinates, 12 masked historical speed/free-flow ratios and 12 visibility indicators, 6 forecast ratios, 4 calendar values, scaled free-flow speed, current visibility, local history coverage and network coverage. Hidden readings are removed before encoding. Two new independent networks use 110 → 96 → 48 → output with ReLU hidden activations. Raw predictions are not live observations.

### Training and selection

Every block is sliced before constructing 12-step histories, six-step forecasts or scanning backwards for duration. Actual recovery can occur beyond six steps but cannot cross the block end. Gaps before Low produce unknown durations. Uninterrupted activity through block end gives a right-censored duration. Neither becomes a zero. A series of active origins within one episode contributes several related observations.

| 2012 block inclusive | Origins | Complete | Censored | Interrupted |
|---|---:|---:|---:|---:|
| Fit Mar 1 00:00 to May 15 07:05 | 21669 | 516709 | 87 | 29725 |
| Select May 15 07:10 to May 23 07:05 | 2287 | 62573 | 129 | 2324 |
| State calibration May 23 07:10 to May 27 07:05 | 1135 | 36353 | 0 | 292 |
| Assess May 27 07:10 to Jun 4 04:45 | 2259 | 46217 | 0 | 1646 |

Training draws one uniform coverage scenario per window with seed 42. Exactly 0, 52, 104 or 155 locations stay hidden for the full history (5,473 / 5,427 / 5,480 / 5,289 windows). The state head samples 35% of known artificially hidden origins, yielding 542,054 labels including 71,325 active. The duration head uses genuine active labels at both visible and hidden locations. Only training uses stochastic outages. Selection and calibration each cycle deterministically through four fixed masks with separate seeds 403 and 404. Assessment uses the unchanged Task 8 masks and the saved Improvement 1 masks.

Adam used .002, batch 4,096 and 12 epochs per candidate with seed 42. State binary cross entropy on 168,979 hidden selection origins selected epoch 12 (loss .15926). Logistic calibration on 86,889 hidden origins, including 12,714 active, estimates sigmoid(.929825 × logit + .052464). The duration model was selected solely by MAE on completed selection cases. Duration points received no post-selection adjustment.

| Candidate | Training cases | Selected epoch | Selection MAE in minutes |
|---|---:|---:|---:|
| Absolute error | 516709 | 10 | 45.482 |
| Smooth L1 with 30-minute transition | 516709 | 9 | 45.581 |
| Lognormal time to recovery | 516796 | 9 | 48.293 |

Point losses operate in hours with a softplus output above five minutes. The two-output lognormal candidate fits log time in hours with a positive scale and uses negative log survival at elapsed follow-up for the 87 right-censored examples. It excludes gaps and predicts the median floored at five minutes. The winner excludes censored and interrupted cases entirely. That can bias estimates toward shorter or better observed episodes. All training and calibration took 42.49 seconds on CUDA, PyTorch 2.11.0+cu128.

The backbone was trained on both earlier training blocks and selected using validation including calibration and assessment dates. The original XGBoost and historical controls also used the full training period. Their original targets do not cross into assessment. Only new labels were reconstructed per block. Earlier development reuse, a single training seed, correlated windows and different fitting budgets limit causal claims. This is validation only.

### Assessment on genuine completed cases

Heads denotes the new conditional estimate. Historical and XGBoost are the unchanged Task 10 estimators, which require observed active severity. SensorPrior is a separate fit-only comparator for hidden locations. It pools completed durations by sensor across Medium and High and smooths toward the global mean with 50 pseudo-observations. Trajectory assumes activity and takes the first Low from the frozen dropout speed forecasts. Six predicted active steps give only a beyond-horizon indication. All methods abstain at total outage here.

There were 47,863 genuinely active, 374,042 Low and 45,708 unknown origins. Errors below are minutes. Coverage is the fraction of completed cases with a numeric estimate. Heads gated is a separate diagnostic restricted to predicted activity at .5. The ungated estimates answer the conditional question independently of the classifier's ability to find the active locations.

| Hidden % | Locations | Method | Points | Coverage | MAE | RMSE | Median absolute error |
|---|---|---|---:|---:|---:|---:|---:|
| 0 | all | Heads | 46217 | 1.000 | 43.10 | 78.22 | 20.72 |
| 0 | all | Historical | 46217 | 1.000 | 71.20 | 100.20 | 50.94 |
| 0 | all | XGBoost | 46217 | 1.000 | 49.20 | 77.47 | 29.55 |
| 0 | all | Trajectory | 8869 | 0.192 | 11.26 | 30.87 | 5.00 |
| 0 | all | SensorPrior | 46217 | 1.000 | 75.60 | 103.57 | 55.60 |
| 0 | all | Heads gated | 46217 | 1.000 | 43.10 | 78.22 | 20.72 |
| 25 | all | Heads | 46217 | 1.000 | 43.53 | 78.75 | 21.25 |
| 50 | all | Heads | 46217 | 1.000 | 43.98 | 78.45 | 21.84 |
| 50 | visible | Heads | 25674 | 1.000 | 46.45 | 84.31 | 22.01 |
| 50 | visible | Historical | 25674 | 1.000 | 77.06 | 109.21 | 53.82 |
| 50 | visible | XGBoost | 25674 | 1.000 | 52.08 | 82.97 | 30.51 |
| 50 | visible | Trajectory | 4745 | 0.185 | 10.50 | 31.24 | 5.00 |
| 50 | visible | SensorPrior | 25674 | 1.000 | 81.88 | 112.50 | 58.82 |
| 50 | visible | Heads gated | 25674 | 1.000 | 46.45 | 84.31 | 22.01 |
| 50 | hidden | Heads | 20543 | 1.000 | 40.90 | 70.45 | 21.70 |
| 50 | hidden | Trajectory | 7301 | 0.355 | 28.52 | 57.52 | 10.00 |
| 50 | hidden | SensorPrior | 20543 | 1.000 | 67.74 | 91.18 | 53.02 |
| 50 | hidden | Heads gated | 14509 | 0.706 | 46.42 | 77.02 | 26.38 |
| 75 | all | Heads | 46217 | 1.000 | 46.24 | 82.43 | 23.06 |

On the identical full-coverage population the new model reduced MAE by 6.09 minutes (12.4%) relative to XGBoost and median absolute error by 8.82 minutes. RMSE rose by .76 minutes. With 104 hidden sensors the visible comparison again favors the new MAE while XGBoost retains lower RMSE. The original controls have zero hidden coverage, so hidden performance is compared with SensorPrior and on common trajectory cases. Hidden and visible groups differ in composition. The overall 43.98-minute MAE at this level cannot be compared directly against a visible-only XGBoost error.

### Duration ranges and common trajectory cases

Short means up to 30 minutes, medium over 30 through 60, long over 60. The trajectory_points rows restrict comparisons to numeric trajectory recoveries. Their case mix favors early recovery. Other rows use each method's available points.

| Hidden % | Locations | Subset | Method | Points | MAE | RMSE | Median absolute error |
|---|---|---|---|---:|---:|---:|---:|
| 0 | all | short | Heads | 16397 | 21.31 | 51.53 | 6.82 |
| 0 | all | medium | Heads | 6572 | 34.40 | 62.20 | 20.86 |
| 0 | all | long | Heads | 23248 | 60.93 | 95.91 | 36.60 |
| 0 | all | trajectory_points | Heads | 8869 | 11.01 | 30.97 | 3.54 |
| 0 | all | short | XGBoost | 16397 | 36.68 | 63.78 | 19.22 |
| 0 | all | medium | XGBoost | 6572 | 40.26 | 66.57 | 23.04 |
| 0 | all | long | XGBoost | 23248 | 60.55 | 88.36 | 39.96 |
| 0 | all | trajectory_points | XGBoost | 8869 | 18.36 | 33.51 | 9.12 |
| 0 | all | short | Trajectory | 7858 | 5.25 | 8.31 | 5.00 |
| 0 | all | medium | Trajectory | 643 | 26.25 | 28.85 | 25.00 |
| 0 | all | long | Trajectory | 368 | 113.53 | 141.53 | 80.00 |
| 0 | all | trajectory_points | Trajectory | 8869 | 11.26 | 30.87 | 5.00 |
| 0 | all | short | SensorPrior | 16397 | 64.49 | 85.02 | 53.75 |
| 0 | all | medium | SensorPrior | 6572 | 55.08 | 79.88 | 36.13 |
| 0 | all | long | SensorPrior | 23248 | 89.23 | 120.10 | 68.07 |
| 0 | all | trajectory_points | SensorPrior | 8869 | 56.11 | 73.81 | 49.46 |
| 50 | hidden | short | Heads | 7666 | 27.85 | 59.55 | 10.26 |
| 50 | hidden | medium | Heads | 3175 | 35.32 | 63.63 | 21.82 |
| 50 | hidden | long | Heads | 9702 | 53.04 | 79.88 | 34.78 |
| 50 | hidden | trajectory_points | Heads | 7301 | 25.43 | 46.64 | 10.97 |
| 50 | hidden | short | Trajectory | 5093 | 6.84 | 10.34 | 5.00 |
| 50 | hidden | medium | Trajectory | 1115 | 37.99 | 39.40 | 35.00 |
| 50 | hidden | long | Trajectory | 1093 | 119.89 | 141.48 | 90.00 |
| 50 | hidden | trajectory_points | Trajectory | 7301 | 28.52 | 57.52 | 10.00 |
| 50 | hidden | short | SensorPrior | 7666 | 60.74 | 77.68 | 55.60 |
| 50 | hidden | medium | SensorPrior | 3175 | 48.02 | 68.80 | 34.09 |
| 50 | hidden | long | SensorPrior | 9702 | 79.73 | 106.24 | 58.89 |
| 50 | hidden | trajectory_points | SensorPrior | 7301 | 53.18 | 69.57 | 44.77 |

At full visibility XGBoost did slightly better on long-duration MAE and substantially better on long-duration RMSE. On the 8,869 common trajectory cases the proposed MAE was 11.01 versus 11.26 for speed-derived recovery. The latter had slightly lower RMSE. Neither represents performance over all episodes.

### Recovery within 30 minutes

The event is known for 47,343 active origins. A Low by step six with no prior gap confirms 16,397 positives. Continuous activity for all six steps confirms a negative even with later missing data. The other 520 active cases are unknown. A numeric estimate at most 30 predicts recovery and a beyond-only trajectory predicts no recovery within the horizon. These are classification results conditional on genuine activity.

| Hidden % | Locations | Method | Known scored | Accuracy | Precision | Recall | F1 |
|---|---|---|---:|---:|---:|---:|---:|
| 0 | all | Heads | 47343 | 0.8350 | 0.7845 | 0.7219 | 0.7519 |
| 0 | all | Historical | 47343 | 0.7401 | 0.8297 | 0.3141 | 0.4557 |
| 0 | all | XGBoost | 47343 | 0.7905 | 0.8700 | 0.4646 | 0.6057 |
| 0 | all | Trajectory | 47343 | 0.7976 | 0.8829 | 0.4792 | 0.6213 |
| 0 | all | SensorPrior | 47343 | 0.6961 | 0.8031 | 0.1625 | 0.2703 |
| 50 | visible | Heads | 26227 | 0.8468 | 0.7972 | 0.7237 | 0.7587 |
| 50 | visible | Historical | 26227 | 0.7646 | 0.8575 | 0.3514 | 0.4985 |
| 50 | visible | XGBoost | 26227 | 0.8070 | 0.8840 | 0.4837 | 0.6253 |
| 50 | visible | Trajectory | 26227 | 0.8096 | 0.8923 | 0.4868 | 0.6299 |
| 50 | visible | SensorPrior | 26227 | 0.7142 | 0.8263 | 0.1792 | 0.2946 |
| 50 | hidden | Heads | 21116 | 0.7806 | 0.7221 | 0.6431 | 0.6803 |
| 50 | hidden | Trajectory | 21116 | 0.7706 | 0.6916 | 0.6644 | 0.6777 |
| 50 | hidden | SensorPrior | 21116 | 0.6737 | 0.7723 | 0.1434 | 0.2418 |

The new full-coverage recovery recall exceeded XGBoost at a cost in precision. On the 104 hidden locations the trajectory had higher recovery recall while the new head had slightly higher F1.

### Operational identification of hidden congestion

Visible current states are observed, so their perfect classification scores cannot indicate generalization. Hidden scores at the original masks use all known states regardless of future recovery. AP is average precision.

| Hidden % | Known | Active | Accuracy | Precision | Recall | F1 | AP | ROC-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25 | 106262 | 10763 | 0.9569 | 0.8351 | 0.7158 | 0.7709 | 0.8562 | 0.9655 | 0.0330 |
| 50 | 209815 | 21388 | 0.9540 | 0.8153 | 0.7093 | 0.7586 | 0.8509 | 0.9661 | 0.0342 |
| 75 | 315390 | 34623 | 0.9505 | 0.8108 | 0.7162 | 0.7605 | 0.8463 | 0.9615 | 0.0371 |

For 104 hidden sensors, 15,170 of 21,388 active cases were identified in 18,607 predicted positives. Only 14,509 of 20,543 completed cases passed the diagnostic gate, with MAE 46.42. Full conditional coverage does not establish reliable identification of all congestion. At total outage coverage is zero and errors are undefined.

### Additional masks

Mean ± sample standard deviation over seeds 101–105 at each partial level. The original seed 42 is excluded. All duration errors are minutes. These spreads describe differences across masks on the same dates.

| Hidden % | Locations | Method | MAE | RMSE | Median absolute error |
|---|---|---|---:|---:|---:|
| 25 | all | Heads | 43.81 ± 0.30 | 79.11 ± 0.47 | 21.17 ± 0.27 |
| 25 | hidden | Heads | 46.71 ± 7.24 | 81.74 ± 14.91 | 22.75 ± 2.12 |
| 25 | hidden | SensorPrior | 77.59 ± 5.95 | 105.38 ± 9.38 | 57.19 ± 2.34 |
| 25 | visible | Heads | 42.50 ± 2.59 | 77.02 ± 6.08 | 20.60 ± 0.44 |
| 25 | visible | XGBoost | 48.64 ± 2.42 | 76.45 ± 5.08 | 29.29 ± 0.77 |
| 50 | all | Heads | 44.69 ± 0.37 | 80.34 ± 0.45 | 21.67 ± 0.27 |
| 50 | hidden | Heads | 44.45 ± 3.37 | 77.35 ± 7.97 | 22.44 ± 0.68 |
| 50 | hidden | SensorPrior | 73.92 ± 3.44 | 100.69 ± 5.00 | 55.47 ± 1.95 |
| 50 | visible | Heads | 44.69 ± 3.10 | 82.20 ± 7.56 | 20.84 ± 0.37 |
| 50 | visible | XGBoost | 50.57 ± 2.79 | 80.56 ± 6.12 | 29.83 ± 0.80 |
| 75 | all | Heads | 46.13 ± 0.51 | 82.15 ± 0.98 | 22.63 ± 0.32 |
| 75 | hidden | Heads | 45.96 ± 4.12 | 80.42 ± 8.79 | 23.04 ± 1.34 |
| 75 | hidden | SensorPrior | 73.98 ± 4.01 | 101.14 ± 6.35 | 54.94 ± 1.26 |
| 75 | visible | Heads | 45.47 ± 9.09 | 81.93 ± 18.10 | 21.64 ± 2.71 |
| 75 | visible | XGBoost | 51.11 ± 8.21 | 79.99 ± 15.52 | 30.51 ± 2.86 |

Mean hidden activity recall was .7304 ± .0358, .7138 ± .0217 and .6914 ± .0179 at nominal 25%, 50% and 75% hiding. The locations differ, so a lower MAE at one level need not mean that hiding more sensors helps.

### Member 3 interface

```python
from src.forecasting.coverage_aware_duration import CoverageDuration

model = CoverageDuration.load(device="cpu")
result = model.predict(history_mph, observation_mask, sensor_ids, origins, availability)
```

Supply chronological mph and genuine masks (B,12,207), ordered IDs, B five-minute origin timestamps and optional binary visibility (207,), (12,207) or (B,12,207). Use sequential calls in batches around 32. No future targets are required. Results include sensor_id, origin, availability, observed_severity, congestion_status, congestion_probability, conditional_minutes, conditional_recovery rounded to the nearest second, prediction_valid, state_valid, source and uncertainty. A valid conditional duration for estimated_inactive is hypothetical. It does not assert current congestion. Keep the original genuine target masks during evaluation. Time-dependent availability is supported but fixed masks were assessed. No warning or placement policy was changed.

### Reproduction

```powershell
$env:MPLCONFIGDIR = Join-Path $env:TEMP "metr-la-mpl"
.\.venv\Scripts\python.exe -X faulthandler -u -m src.forecasting.train_coverage_aware_duration
.\.venv\Scripts\python.exe -X faulthandler -u -m src.forecasting.evaluate_coverage_aware_duration
.\.venv\Scripts\python.exe -m pytest tests/forecasting/test_coverage_aware_duration.py -q
```

The models/forecasting/coverage_aware_duration stem holds .pt weights, calibration and reference checks, .json training configuration and .npz sensor means. Under outputs/forecasting/coverage_aware_duration, duration.csv, coverage.csv, recovery.csv and current_state.csv have corresponding _robustness.csv summaries. See training_history.csv, training.json, assessment.json, error_distribution.png and robustness.png.

The Task 11 isolated full-suite command passed all 89 tests in 18.48 seconds. The six new tests include three synthetic logic tests, one real block separation check and two saved-model tests on constructed inputs. Legacy split checks use a synthetic tail. Fresh-process evaluation and an independent forward scan verified the assessment durations. A separate public-interface reload reproduced errors and state AP at full coverage and the original 50% mask. Both plots verified. All 150 pre-existing model and output SHA-256 hashes matched.

## Model Improvement 5 — Coverage-aware onset warning reliability

### Recommendation and semantics

For the research comparison, retain simple thresholding of the frozen Improvement 3 **raw** probabilities at **0.119**, inclusive. This threshold was selected separately from the Task 12 XGBoost control at .120. Raw means sigmoid probabilities before the later calibration mappings, never raw logits. This is a recall-oriented operating point. False positives at hidden locations are substantial. No deployment threshold, model freeze or final evaluation was performed.

Improvement 1's frozen dropout attention supplies Improvement 3's features. The warning rule uses q = probability of High now, c = probability of any High within six steps conditional on non-High now, and j = (1−q)c. Improvement 4's Medium-or-High head is not a substitute for q and is unused. Visibility combines genuine observation flags with the external mask before encoding.

- Observed Low or Medium uses c. Observed High returns already_severe with no onset score.
- Hidden sensors and naturally missing origins with some network history use j. Current state is explicitly estimated, with estimated_high at q ≥ .5 and estimated_non_high otherwise. This descriptive flag is separate from the decision. A location can plausibly be severe already and still carry joint onset risk. No hidden observation establishes eligibility.
- A completely unavailable network history yields insufficient_data with no score or threshold and prediction_valid false. No historical probability is represented as a live decision.

### Chronological design

Reused Task 12's two post-calibration validation blocks. Selection uses May 27 07:10 through May 31 07:05, 2012 (1,135 origins from 08:05 through 06:35). Subsequent assessment uses May 31 07:10 through June 4 04:45 (1,107 origins from 08:05 through 04:15). Each has separate 12-step histories and six-step targets. No windows cross the cut. Policies reset at each block and mask.

Task 11 and Improvement 3 calibrated on earlier validation dates through May 27 07:05. Both later blocks previously appeared in Task 11 and Improvements 3–4 assessments. Task 12 selected controls on the first and assessed on the second. Earlier speed, severity, duration and missing-sensor studies evaluated validation data, and both attention checkpoints used validation for selection. Task 8 masks and seeds 101–105 have been studied before. These are reused development results. Overlapping windows and repeated scenarios are correlated. No test split was accessed for model evaluation.

### Selection protocol

A separate nested permutation (seed 505) hides 0, 52, 104 or 155 sensors. Each mask has 226,508 known joint outcomes, including 6,726 positives. Pool counts across the four masks. A genuine Low or Medium origin is positive if any future step is High, even with gaps. A negative needs six observed non-High steps. Already High is a structural negative for new onset, including at hidden sites. Missing origins and unresolved eligible futures are unscored. Ground truth is used solely for retrospective scoring.

We searched inclusive cutoffs .001 to 1 in .001 increments on calibrated and raw scores. F2 = 5TP / (5TP + 4FN + FP). For separate thresholds we optimize pooled F-beta by iterating a ratio. Each group independently maximizes (1+beta²)TP minus the previous pooled score times the number of warnings. Higher thresholds win exact ties. Split uses observed versus latent state. Coverage chooses one shared cutoff per nominal outage level, mapped to the nearest external hidden percentage at the origin. We required an absolute .005 improvement over the simpler selection score to add complexity.

| Probability | Strategy | Cutoffs in group order | Selection F2 | False per 1,000 |
|---|---|---|---:|---:|
| Raw | Shared | .119 | .61448 | 35.79 |
| Raw | Observed / latent | .124 / .119 | .61484 | 35.11 |
| Raw | 0 / 25 / 50 / 75% | .111 / .114 / .121 / .116 | .61511 | 36.71 |
| Calibrated | Shared | .120 | .61438 | 37.04 |
| Calibrated | Observed / latent | .128 / .120 | .61490 | 35.89 |
| Calibrated | 0 / 25 / 50 / 75% | .117 / .119 / .121 / .122 | .61465 | 37.00 |

The two shared scores were nearly tied. Neither extra thresholds nor calibration showed a material selection advantage. The simpler F1 alternative is raw .250 (selection F1 .54225). The absolute grid maximum F1 was .54314 at calibrated coverage cutoffs .278/.265/.250/.245. The high-precision alternative maximizes shared recall subject to at least 80% precision on selection, yielding raw .621. No assessment result changed these choices.

### Causal policies

Thresholding emits at every qualifying origin. Confirmation needs two successive qualifying origins. Hysteresis keeps an existing warning active down to 80% of its entry cutoff. Rising emits only at the start of an above-threshold run. Cooldown allows the next issuance after 15 minutes, skipping the two intervening five-minute origins. Observed High, abstention or a gap in consecutive timestamps resets relevant history. These rules track only past and current predictions. Scores measure emitted warnings rather than crediting silent cooldown steps.

A temporal alternative needed at least .005 extra selection F2, no additional false positives and at most .01 absolute loss in both episode recall and the fraction of all evaluable episodes warned at least 15 minutes ahead. None qualified.

| Selection policy | F2 | FP | Episode recall | ≥15 min among all episodes | Duplicates |
|---|---:|---:|---:|---:|---:|
| Threshold | .6145 | 32425 | .8631 | .4079 | 12681 |
| Confirm | .5263 | 26258 | .6257 | .3472 | 10675 |
| Hysteresis | .6133 | 35729 | .8700 | .4103 | 13040 |
| Rising | .1645 | 6167 | .4891 | .1614 | 136 |
| Cooldown | .3219 | 13263 | .7837 | .3856 | 2275 |

### Assessment populations and controls

There are 167,543 resolved eligible origins, 6,439 positive, plus 14,588 already High for 182,131 known joint outcomes. Confirmed already-High observations are valid non-alert decisions. Unknown futures and missing true origins are retained in operational volume but excluded from counts of correct and incorrect decisions. In windows.csv, tp/fp/tn/fn and precision, recall, F1, F2, FPR, FNR describe known cases with decisions. The system columns count an unavailable positive as a miss and treat abstention as no emitted warning for detection metrics. Coverage and abstention are explicit. False alarms per 1,000 below use all known joint observations, which differs from Task 12's eligible-only denominator. High FP is the subset of FP at already-High origins.

No warning is a silent reference. Historical and XGBoost retain Task 12's .160 and .120 respectively and abstain without observed current state. Both deterministic references flag any forecast High unless already observed High. Their hidden predictions have no latent-state correction. Every method abstains on complete network outage. System recall then falls to zero while conditional metrics are undefined.

| Hidden % | Method | Coverage | Issued | TP | FP | High FP | Precision | System recall | System F1 | System F2 | False/1,000 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | No warning | 1.000 | 0 | 0 | 0 | 0 | — | 0.000 | 0.000 | 0.000 | 0.00 |
| 0 | Historical | 1.000 | 10440 | 4014 | 6239 | 0 | 0.391 | 0.623 | 0.481 | 0.557 | 34.26 |
| 0 | XGBoost | 1.000 | 11058 | 4798 | 6008 | 0 | 0.444 | 0.745 | 0.556 | 0.656 | 32.99 |
| 0 | Original attention | 1.000 | 1536 | 1245 | 123 | 0 | 0.910 | 0.193 | 0.319 | 0.230 | 0.68 |
| 0 | Dropout attention | 1.000 | 1392 | 1038 | 80 | 0 | 0.928 | 0.161 | 0.275 | 0.193 | 0.44 |
| 0 | Proposed | 1.000 | 12238 | 4905 | 5790 | 0 | 0.459 | 0.762 | 0.573 | 0.673 | 31.79 |
| 25 | XGBoost | 0.748 | 8686 | 3790 | 4706 | 0 | 0.446 | 0.589 | 0.508 | 0.553 | 25.84 |
| 25 | Proposed | 1.000 | 13270 | 4738 | 7071 | 1374 | 0.401 | 0.736 | 0.519 | 0.631 | 38.82 |
| 50 | No warning | 1.000 | 0 | 0 | 0 | 0 | — | 0.000 | 0.000 | 0.000 | 0.00 |
| 50 | Historical | 0.499 | 5714 | 2327 | 3301 | 0 | 0.413 | 0.361 | 0.386 | 0.371 | 18.12 |
| 50 | XGBoost | 0.499 | 5838 | 2695 | 3024 | 0 | 0.471 | 0.419 | 0.443 | 0.428 | 16.60 |
| 50 | Original attention | 1.000 | 2640 | 1016 | 1450 | 1303 | 0.412 | 0.158 | 0.228 | 0.180 | 7.96 |
| 50 | Dropout attention | 1.000 | 6063 | 1483 | 4253 | 3791 | 0.259 | 0.230 | 0.244 | 0.235 | 23.35 |
| 50 | Proposed | 1.000 | 14293 | 4561 | 8385 | 2447 | 0.352 | 0.708 | 0.471 | 0.589 | 46.04 |
| 75 | XGBoost | 0.251 | 3005 | 1429 | 1509 | 0 | 0.486 | 0.222 | 0.305 | 0.249 | 8.29 |
| 75 | Proposed | 1.000 | 16360 | 4296 | 10797 | 4651 | 0.285 | 0.667 | 0.399 | 0.526 | 59.28 |
| 100 | XGBoost | 0.000 | 0 | 0 | 0 | 0 | — | 0.000 | 0.000 | 0.000 | 0.00 |
| 100 | Proposed | 0.000 | 0 | 0 | 0 | 0 | — | 0.000 | 0.000 | 0.000 | 0.00 |

With 104 hidden, the proposed confusion counts were 4,561 TP, 8,385 FP, 167,307 TN and 1,878 FN (FPR .0477, FNR .2917). Of 14,293 emitted warnings, 1,347 were unscorable. At hidden locations alone, 1,778 TP and 5,351 FP yielded .2494 precision and .6072 recall. Already-High locations caused 2,447 of those false alerts. On the same 82,627 resolved eligible visible observations, the proposed system detected 2,783 positives with 3,034 false alarms versus 2,695 and 3,024 for XGBoost. F2 was .7006 versus .6818. Coverage gains alone cannot establish better accuracy.

### Episode-level detection and timing

Reuse Task 12's bounded consecutive High runs. Medium or Low ends a run. Gaps never imply recovery. Exclude 155 ambiguous runs and 70 lacking a usable origin. A warning can credit only the first actual High in its horizon with no intervening missing reading. A detected episode receives credit once at its earliest valid warning. Additional qualifying warnings count as duplicates. Window leads exclude true positives whose exact onset is obscured by a gap. For example, with 104 hidden, 41 proposed true positives were uncertain. Mean uninterrupted window lead was 13.18 minutes and median 10. Episode percentages below are fractions of detected episodes. Recall uses all 1,930 evaluable episodes, including episodes at unavailable locations.

| Hidden % | Method | Detected | Missed | Recall | Duplicates | Mean min | Median min | ≥5 | ≥10 | ≥15 | ≥20 | ≥25 | ≥30 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | XGBoost | 1853 | 77 | 0.960 | 2846 | 13.26 | 10 | 1.000 | 0.553 | 0.384 | 0.298 | 0.236 | 0.182 |
| 0 | Proposed | 1812 | 118 | 0.939 | 2996 | 13.77 | 10 | 1.000 | 0.573 | 0.406 | 0.318 | 0.256 | 0.200 |
| 25 | XGBoost | 1453 | 477 | 0.753 | 2253 | 13.29 | 10 | 1.000 | 0.559 | 0.389 | 0.297 | 0.233 | 0.180 |
| 25 | Proposed | 1731 | 199 | 0.897 | 2912 | 13.97 | 10 | 1.000 | 0.581 | 0.416 | 0.329 | 0.260 | 0.207 |
| 50 | XGBoost | 1080 | 850 | 0.560 | 1559 | 12.71 | 10 | 1.000 | 0.552 | 0.362 | 0.269 | 0.206 | 0.153 |
| 50 | Proposed | 1632 | 298 | 0.846 | 2839 | 14.30 | 10 | 1.000 | 0.596 | 0.427 | 0.340 | 0.273 | 0.223 |
| 75 | XGBoost | 586 | 1344 | 0.304 | 811 | 12.35 | 10 | 1.000 | 0.548 | 0.341 | 0.246 | 0.188 | 0.147 |
| 75 | Proposed | 1523 | 407 | 0.789 | 2667 | 14.45 | 10 | 1.000 | 0.595 | 0.432 | 0.347 | 0.284 | 0.232 |

At full availability the proposed system detected 41 fewer episodes than XGBoost despite higher window F2. At 104 hidden, it detected 571 of 813 hidden episodes and 1,061 of 1,117 visible episodes. XGBoost detected no hidden episodes and 1,080 visible ones.

### Policy and threshold assessment at the original 50% mask

Useful is the fraction of all evaluable episodes with at least 15 minutes of warning. The f1 row uses the simpler shared alternative and max_f1 uses the selection grid maximum.

| Policy | Issued | FP | Precision | Recall | F1 | F2 | Episodes detected | Duplicates | Mean min | Useful |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Proposed | 14293 | 8385 | 0.352 | 0.708 | 0.471 | 0.589 | 1632 | 2839 | 14.30 | 0.361 |
| f1 | 6767 | 3112 | 0.507 | 0.497 | 0.502 | 0.499 | 1273 | 1875 | 13.41 | 0.264 |
| precision | 1767 | 337 | 0.807 | 0.219 | 0.344 | 0.256 | 753 | 632 | 10.66 | 0.111 |
| confirm | 11707 | 7071 | 0.331 | 0.544 | 0.412 | 0.482 | 1148 | 2294 | 15.78 | 0.298 |
| hysteresis | 15647 | 9423 | 0.333 | 0.731 | 0.458 | 0.590 | 1663 | 2944 | 14.32 | 0.366 |
| rising | 2586 | 1314 | 0.446 | 0.164 | 0.240 | 0.188 | 996 | 33 | 11.00 | 0.161 |
| cooldown | 5874 | 3315 | 0.378 | 0.313 | 0.343 | 0.324 | 1475 | 496 | 13.60 | 0.341 |
| max_f1 | 7009 | 3288 | 0.496 | 0.503 | 0.499 | 0.502 | 1277 | 1910 | 13.52 | 0.266 |
| raw_shared | 14293 | 8385 | 0.352 | 0.708 | 0.471 | 0.589 | 1632 | 2839 | 14.30 | 0.361 |
| raw_split | 14158 | 8274 | 0.355 | 0.706 | 0.472 | 0.589 | 1632 | 2825 | 14.27 | 0.360 |
| raw_coverage | 14095 | 8247 | 0.355 | 0.704 | 0.472 | 0.588 | 1623 | 2822 | 14.30 | 0.360 |
| calibrated_shared | 14695 | 8670 | 0.347 | 0.714 | 0.467 | 0.589 | 1639 | 2864 | 14.32 | 0.363 |
| calibrated_split | 14504 | 8508 | 0.350 | 0.711 | 0.469 | 0.590 | 1635 | 2850 | 14.31 | 0.361 |
| calibrated_coverage | 14592 | 8595 | 0.348 | 0.712 | 0.467 | 0.589 | 1636 | 2854 | 14.32 | 0.363 |

Confirmation's higher mean among survivors hides a cost. It lost 484 episodes and delayed 487 of the 1,148 shared detections, shortening shared lead by 2.25 minutes on average. Useful detections dropped from 697 to 576. Cooldown lost 157 episodes and delayed 290 of 1,475 shared detections by a mean of 1.52 minutes across all shared detections. It retained 658 useful detections. Rising-edge suppression cut duplicates to 33 but lost 636 episodes. Hysteresis added 31 episodes and 1,038 false positives. Simple thresholding remains a research baseline. Operational tolerance for this alert burden is unverified.

### Additional masks

Mean ± sample SD across the five additional nested configurations at each level (101–105), excluding seed 42. Mask variation does not estimate uncertainty across different roads, training seeds or time periods.

| Hidden % | Group | Method | System recall | System F2 | False/1,000 | Episode recall |
|---|---|---|---:|---:|---:|---:|
| 25 | all | Proposed | 0.724 ± 0.004 | 0.614 ± 0.005 | 41.41 ± 2.52 | 0.883 ± 0.010 |
| 25 | all | XGBoost | 0.547 ± 0.052 | 0.523 ± 0.041 | 24.07 ± 1.72 | 0.707 ± 0.061 |
| 25 | hidden | Proposed | 0.646 ± 0.067 | 0.485 ± 0.052 | 72.43 ± 12.14 | 0.728 ± 0.064 |
| 25 | visible | Proposed | 0.748 ± 0.018 | 0.664 ± 0.018 | 31.02 ± 1.33 | 0.934 ± 0.007 |
| 50 | all | Proposed | 0.694 ± 0.005 | 0.564 ± 0.007 | 51.52 ± 1.86 | 0.837 ± 0.009 |
| 50 | all | XGBoost | 0.365 ± 0.053 | 0.378 ± 0.048 | 15.84 ± 1.43 | 0.478 ± 0.062 |
| 50 | hidden | Proposed | 0.638 ± 0.033 | 0.480 ± 0.028 | 71.35 ± 6.21 | 0.737 ± 0.028 |
| 50 | visible | Proposed | 0.749 ± 0.030 | 0.662 ± 0.030 | 31.53 ± 3.65 | 0.934 ± 0.015 |
| 75 | all | Proposed | 0.661 ± 0.017 | 0.517 ± 0.013 | 61.27 ± 1.78 | 0.794 ± 0.018 |
| 75 | all | XGBoost | 0.201 ± 0.047 | 0.226 ± 0.049 | 8.37 ± 0.72 | 0.263 ± 0.056 |
| 75 | hidden | Proposed | 0.629 ± 0.016 | 0.471 ± 0.017 | 70.79 ± 1.60 | 0.740 ± 0.009 |
| 75 | visible | Proposed | 0.741 ± 0.047 | 0.659 ± 0.043 | 33.08 ± 5.12 | 0.932 ± 0.021 |

### Member 3 inference and reproduction

```python
from src.forecasting.coverage_aware_early_warning import CoverageWarning

system = CoverageWarning.load(device="cpu")
alerts = system.predict(history_mph, observation_mask, sensor_ids, origins, availability)
```

Supply chronological mph and original masks (B,12,207), ordered sensor IDs, B final timestamps and optional availability (207,), (12,207) or (B,12,207). Use sequential batches around 32. No future values are needed. Output includes sensor_id, origin, availability, current_state, state_source, current_high_probability, conditional_onset_probability, joint_onset_probability, warning_score, threshold, warning_status, prediction_valid, source, uncertainty, variant and horizon_minutes. Already severe is a valid status with no threshold. The primary rule is stateless. Temporal experiments require increasing consecutive origins, one stream per sensor ordering and mask experiment, and system.reset() between streams. Time-dependent availability is supported but assessed masks are fixed.

```powershell
$env:MPLCONFIGDIR = Join-Path $env:TEMP "metr-la-mpl"
.\.venv\Scripts\python.exe -X faulthandler -u -m src.forecasting.select_coverage_aware_warning
.\.venv\Scripts\python.exe -X faulthandler -u -m src.forecasting.evaluate_coverage_aware_warning
.\.venv\Scripts\python.exe -m pytest tests/forecasting/test_coverage_aware_warning.py -q
```

The new models/forecasting/coverage_aware_early_warning.json includes the frozen probability checkpoint hash. Under outputs/forecasting/coverage_aware_early_warning see configuration.json, assessment.json, thresholds.csv, strategies.csv, policy_selection.csv, policy_assessment.csv, windows.csv, comparison.csv, coverage.csv, matched_eligible.csv, episodes.csv, episode_details.csv, paired_lead_changes.csv and robustness.csv. The precision-recall and trade-off plots use selection data. The timeline uses the visible and hidden sensors with the most positive event windows in each group on the original 50% mask, ties by sensor order. Actual High shading is evaluation-only.

The isolated Task 11 suite command passed all 99 tests in 18.62 seconds. Nine new synthetic cases cover scoring, boundaries, temporal causality, resets, repeats, lead uncertainty, coverage and pooled optimization. One saved-model test uses constructed histories. Existing integration tests use the documented synthetic tail. A fresh process reloaded the configuration and reproduced the five original mask warning counts, High false alarms and all non-outage confusion matrices via public inference. Three PNGs verified. All 166 pre-existing model and output hashes matched.
