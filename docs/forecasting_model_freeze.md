# METR-LA forecasting model freeze

**Frozen on 2026-12-16 at 12:55:20 UTC.** The local branch `feature/forecasting-early-warning` and its local tracking reference pointed to `380963575940b1a04804704ff5fb8862a5943e1b`. This identifies the existing implementation before adding the freeze files. No commit, push, model fit, threshold search or final evaluation was performed.

**Decision.** Use dropout-trained attention for speed, the existing ratio rule for severity, the coverage-aware heads for probability and duration, and the raw shared **0.119** threshold for warnings. Keep calibrated probabilities for standalone reporting. Preserve the XGBoost warning control at **0.120**. Camera placement configurations remain **pending Member 3's finalization**. Development masks are experimental inputs only.

## Freeze boundary and integrity

The [machine-readable manifest](../configs/forecasting/model_freeze.json) contains 29 registry entries, ordered output schemas, model dependencies, feature names, relative file paths, byte sizes and full SHA-256 digests. It records five proposed components, thirteen baselines, eight controls, two preprocessing entries and one entry for duration candidates retained as selection history. The [development record](forecasting.md) contains the experimental procedures and results. This freeze adds no new performance estimates.

The manifest itself has SHA-256 `5002ef4e57311f8c965d362324f53a2e818eae2419908e8dfa9d193b00383ecd`. Compare this value with a trusted copy of this report before relying on the manifest. Hashes identify exact bytes, including line endings. This is a read-only integrity snapshot with drift detection. It does not lock the filesystem or make an independent checkpoint backup.

| Inventory | Files | Scope |
|---|---:|---|
| Models | 24 | Five PyTorch checkpoints, three XGBoost boosters, six NPZ artifacts, ten JSON configurations |
| Forecasting source | 43 | All 42 original Python files plus the verifier |
| Fitted preprocessing and order | 3 | Free-flow references, scaler and sensor metadata |
| Development provenance | 2 | Training and validation NPZ bytes hashed only |
| Prior experimental evidence | 160 | 90 CSV, 19 JSON and 51 PNG files, including stored availability panels and report copies |
| Environment and research record | 2 | requirements-forecasting.txt and docs/forecasting.md |
| **Total** | **234** | No raw HDF5 or reserved split in the manifest |

**Artifact availability.** The checkpoints under `models/forecasting/` and processed data under `data/metr_la/processed/` are Git-ignored. A Git checkout alone cannot reproduce this freeze. Retain the corresponding backed-up files at their recorded paths. The full integrity check needs the archived reports and development files even though deployed inference uses only model code, model assets and fitted references. Keep this manifest with the exact snapshot. If an artifact changes, investigate the discrepancy against the trusted backup before accepting any new snapshot.

## Proposed model registry

File names in the following tables are relative to `models/forecasting/` unless otherwise stated. Adjacent training JSONs document the run even where a runtime loader needs only the checkpoint. Ordered sensor IDs, means and scales are embedded in speed checkpoints.

| ID | Frozen implementation and artifacts | Dependencies and behavior |
|---|---|---|
| speed | `AttentionForecast.load(path=...)`, `gru_attention_dropout.pt` and .json, epoch 12 | Explicitly supply the dropout path. The default loader selects the original attention control. Shared two-layer GRU, 64 hidden units, 8 identity coordinates, 4 attention heads, six direct speed leads. Historical Average supplies the network-outage fallback. |
| severity | `congestion_severity.predict_severity` | Deterministic classification of predicted mph using the training-only free-flow array. No separate fitted classifier. |
| probability | `CoverageProbability.load()`, `coverage_aware_probability.pt` and .json | Frozen speed encoder and 110 causal inputs. Two 110 → 48 → 16 → 1 heads with separate stored sigmoid calibration for hidden state, observed onset and hidden onset. The default predict method reports calibrated outputs. |
| duration | `CoverageDuration.load()`, `coverage_aware_duration.pt` and .json | Reuses the frozen feature extractor through CoverageProbability.features. No onset probability weights are needed for duration. Separate 110 → 96 → 48 → 1 active-state and duration networks. State epoch 12 with sigmoid calibration. Absolute-error regression epoch 10. |
| warning | `CoverageWarning.load()`, `coverage_aware_early_warning.json` | Loads the probability checkpoint and checks its hash. Uses raw sigmoid outputs before post-hoc calibration, inclusive shared cutoff .119 and stateless thresholding. No confirmation, cooldown, suppression or hysteresis. |

The probability and duration loaders bind to the exact dropout backbone digest and stored free-flow values. They also construct the attention inference wrapper, which loads Historical Average. When all observations are unavailable, the speed fallback is **not** evidence of a current state for the other heads.

### Controls and reference artifacts

| Family | Preserved entries | Files and scope |
|---|---|---|
| Historical speed and persistence | Sensor/day/time averages and latest visible speed | `historical_average.npz`. Minimum count one. Fallback through daily time slot, sensor mean and global mean. Persistence uses a training fallback when the history is empty. |
| Speed XGBoost | Shared direct regression | `xgboost.ubj`, `xgboost.json` with feature order and IDs |
| Neural speed | Ordinary GRU and original masked attention | `gru.pt`, `gru.json`, `gru_attention.pt`, `gru_attention.json`. Paired availability comparisons wrap ordinary GRU with the same historical fallback. |
| Severity | All baseline ratio classifiers and majority Low | Use the same ratio rule. Majority is from the training row of the existing targets summary. |
| Duration | Task 10 XGBoost, sensor/severity historical means, speed-trajectory recovery and pooled sensor prior | `duration.ubj`, `duration.json`, `duration_means.npz`, `coverage_aware_duration.npz`. Trajectory references use the respective attention checkpoint and return beyond-horizon if no Low is forecast. Smooth L1 and censored lognormal candidates have selection records only. No candidate checkpoint is required. |
| Onset | Raw and calibrated XGBoost, global frequency, smoothed historical frequency and offline sensor/hour prior | `onset.ubj`, `onset.json`, `onset.npz`, `onset_flow.npz`, `coverage_aware_probability.npz`. The raw neural probability comparison uses the proposed head weights. |
| Warning | XGBoost .120, historical .160, silent reference and both deterministic attention references | `early_warning.json` plus their upstream models. Deterministic references look for any predicted High. Threshold variants and causal temporal alternatives are retained in the Improvement 5 reports. |

## Preprocessing, shapes and semantics

- Use the 207 string sensor IDs in `data/metr_la/graph_sensor_locations.csv` order. METR-LA is the forecasting source. No road or event alignment to UA-DETRAC is implied.
- Use the stored training-only mean and population SD in `data/metr_la/processed/sequences/scaler.npz`. Public neural prediction receives original mph. Do not standardize twice. Use `data/metr_la/processed/free_flow.npz` for each sensor's 95th percentile of originally valid training speeds.
- Histories and original observation masks each have shape `(B,12,207)`, oldest first. The 12 bins cover one hour at five-minute sampling. Origins are the final input timestamps, shape `(B,)`. Forecast times are `(B,6)` at +5, +10, +15, +20, +25 and +30 minutes. Use the dataset clock, five-minute alignment and stride one.
- The original mask equals one for a genuine positive finite reading, zero for missing, invalid or imputed data. External availability is optional, binary and fixed `(207,)`, time-dependent `(12,207)` or batched `(B,12,207)`. A one enables a reading only if the original mask also permits it. Hide measurements before encoding. Never change genuine target eligibility when masking inputs. Do not supply future observations for inference.
- Missing standardized measurements use a zero speed channel with an unavailable indicator. Locations with no visible history cannot act as observed attention keys or values. Their queries can use sensor identity, calendar information and visible locations. In a sample with no usable network observations the speed wrapper uses Historical Average and marks the fallback. Severity derived from those speeds inherits that provenance. Probability, duration and warning abstain.

### Output contracts

The manifest lists exact field names. Tabular outputs contain one row per batch origin and sensor in that order. All probabilities are fractions in [0,1] when valid. Unavailable estimates use NaN and unknown timestamps use NaT.

| Output | Interpretation |
|---|---|
| Speed | Floating-point mph `(B,6,207)`. Request `return_fallback=True` for a Boolean vector `(B,)`. |
| Severity | Labels, ratios, names, valid and clipped masks aligned with speed. Floor finite negative forecasts at zero for classification. Divide by sensor free-flow mph. Low = 0 for ratio ≥ .75, Medium = 1 for .50 ≤ ratio < .75, High = 2 for ratio < .50, Unknown = −1 for invalid values. These are research settings. |
| Probability | q = P(High now given visible inputs), c = P(any High in next six steps given currently non-High and visible inputs), j = (1−q)c. A genuinely observed origin fixes q at zero or one. For observed High, c is undefined and joint onset risk is zero. Hidden state is estimated and never asserted as observed. Check both prediction_valid and conditional_valid. |
| Duration | Probability of Medium **or** High now. Minutes until first Low conditional on activity, with a five-minute minimum and no 30-minute cap. Recovery is origin plus estimated minutes rounded to the nearest second. Observed Low is inapplicable. Estimated inactive can still have a hypothetical duration. State validity and duration validity differ. |
| Warning | Use raw c for observed Low or Medium and raw j for an unknown origin. Issue early_warning for score ≥ .119, otherwise no_warning. Observed High returns already_severe without a new score. No network history returns insufficient_data. A latent q ≥ .5 marks estimated_high for description only. Source, uncertainty, validity and applied threshold accompany each decision. |

The public warning and probability tables can legitimately contain different probability values for identical inputs. Do not feed the calibrated reporting column into the frozen raw warning rule.

### Loading the proposed stack

```python
from src.forecasting.gru_attention_model import AttentionForecast
from src.forecasting.train_gru_attention_dropout import CHECKPOINT
from src.forecasting.targets import FreeFlow
from src.forecasting.congestion_severity import predict_severity
from src.forecasting.coverage_aware_probability import CoverageProbability
from src.forecasting.coverage_aware_duration import CoverageDuration
from src.forecasting.coverage_aware_early_warning import CoverageWarning

speed = AttentionForecast.load(path=CHECKPOINT, device="cpu")
probability = CoverageProbability.load()
duration = CoverageDuration.load()
warning = CoverageWarning.load()

mph, fallback = speed.predict(history_mph, mask, ids, forecast_times,
                              availability, return_fallback=True)
severity = predict_severity(mph, ids, FreeFlow.load(), forecast_times)
args = history_mph, mask, ids, origins, availability
risk = probability.predict(*args)
remaining = duration.predict(*args)
alerts = warning.predict(*args)
```

Use sequential batches around 32 because the shared feature implementation temporarily registers an attention hook. Member 3 can supply external masks without training. Preserve sensor order and report results by visible, hidden and overall location. No placement configuration has been selected or implemented.

## Verification record

Run from the repository root using the existing virtual environment.

```powershell
Get-FileHash -Algorithm SHA256 configs/forecasting/model_freeze.json
.\.venv\Scripts\python.exe -B -X faulthandler -m src.forecasting.verify_freeze
```

The [verifier](../src/forecasting/verify_freeze.py) reads the static manifest without regenerating it. It checks all fingerprints before loading forecasting implementations, validates the registry, checks training report mirrors, stored epochs, feature orders, scaler and free-flow consistency, availability panels and checkpoint dependencies. It uses CPU and synthetic histories. It blocks raw HDF5 and reserved split reads and calls no dataset loader. Development archives are only streamed for integrity checks.

**Verification passed with exit code 0.** Python 3.12.10 and all ten pins in requirements-forecasting.txt matched. All 234 fingerprints matched. The five PyTorch checkpoints, three XGBoost boosters and supporting tables loaded. No missing required artifact, dependency or unresolved configuration mismatch was found. The XGBoost speed report adds evaluation metadata to the stored training record. All shared fields agree.

The synthetic batch used normal visibility, partial/time-varying visibility and complete outage. It returned speed and severity arrays of shape (3,6,207) and 621 rows each for probability, duration and warning. Checks included hidden-value perturbation invariance, historical fallback, abstention, severity boundaries, observed High, conditional duration validity, raw versus calibrated output routing and warning equality at .119. The first fixture needed six masked, empty future placeholders to align persistence with its timestamp axis. The corrected fixture contains no real targets. A negative check on an in-memory manifest copy rejected a simulated missing file, digest mismatch and package mismatch without changing any original file.

### Known limitations carried forward

- **Hidden false alarms.** In the original 50% hiding development scenario, 2,447 false onset warnings occurred where hidden sensors were already High. Joint risk accounts for uncertainty but cannot remove it.
- **Long durations.** Over 60 minutes, full-coverage validation MAE was 60.93 minutes versus 60.55 for XGBoost. The selected head also had higher overall RMSE.
- **Conditional uncertainty.** A duration is meaningful under the active-state hypothesis. At 104 hidden locations the diagnostic classifier recalled 70.93% of genuinely active origins. Numeric coverage alone does not establish detection quality.
- **Complete-case bias.** The selected median head excluded interrupted and right-censored durations. Shorter, well-observed outcomes may be overrepresented.
- **Calibration.** Sigmoid adjustments did not consistently improve hidden-state or onset calibration. The standalone risk estimates and warning scores have different intended uses.
- **Complete network outage.** Only historical speed and derived severity remain available. They are calendar estimates, never live measurements. Downstream systems abstain.
- **Previous exposure.** Validation periods helped select attention checkpoints, calibrate probability and state heads, select duration losses and choose warning policies. Earlier reports reuse these periods and overlapping windows. Synthetic checks establish integrity and executable interfaces only. Final generalization is unassessed.

The reserved split remains excluded. Task 13 has not begun.
