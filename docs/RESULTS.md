[← Traffic Intelligence](../README.md)

# Final research results

**Which model would you use if a sensor went dark?** At full availability the original attention model had the smallest speed error. At sites hidden by a 50% outage, training with sensor dropout cut average error by **1.67 mph**. The warning system still issued many false alarms. These findings answer different questions about the same network.

[Speed and severity](#speed-and-severity) · [Risk](#risk-and-calibration) · [Duration](#remaining-duration) · [Warnings](#warnings-and-episodes) · [Placement](#budget-and-placement) · [Failures](#camera-failures) · [Definitions](METHODOLOGY.md)

## Evidence and scope

These are **final held-out METR-LA results** preserved on 31 December 2026. Charts and rounded tables use the published aggregates. No new model runs are needed to read them.

| Evidence | What to check |
| --- | --- |
| [Frozen protocol](phase8a_evaluation_protocol.md) and [runner](phase8b_runner.md) | Comparisons, targets, grouping, reuse and aggregation |
| [Completion record](../reports/final_evaluation/complete.json) and [seal](../reports/final_evaluation/complete.seal) | Completion and integrity of the recorded run |
| [Summary](../reports/final_evaluation/summary.json) | Conditions, schedule reuse and paired comparisons |
| [Seed summary](../reports/final_evaluation/seed_summary.csv) | Means, spread, groups and denominators |
| [Full coverage metrics](../reports/final_evaluation/full_coverage_metrics.json) | 702 rows for the full network condition C001, including horizon and subgroup detail |

The frozen design had **230 conditions**. There were 20 availability checks, 75 placement comparisons and 135 failure experiments. **151 distinct availability schedules** were needed. The runner reused predictions exactly 79 times and reported 270 paired comparisons. Reuse saves work without adding independent evidence.

- 6,837 origins × 207 locations × six forecast horizons give 8,491,554 potential speed targets. **7,461,354** had genuine observations. A location hidden from a model can still supply evaluation truth.
- Full coverage means every location is enabled. In C001, 531 windows still lacked any visible network history. Speed fallback keeps forecasts available. Risk, duration and warnings abstain during these outages.
- All models in a comparison face the same ground truth. Some methods return fewer answers. Where that matters, compare both the number scored and the common subset.
- **Training** supplied estimates, fitted models and location weights. **Validation** informed model selection, calibration, thresholds and earlier comparisons. Some development periods were reused across tasks. The [app walkthrough](USER_GUIDE.md) uses that validation replay and separate recorded footage. Its examples and the saved Analytics page have no role in the tables below.

## Speed and severity

### All locations enabled

Mean absolute error (MAE) measures a typical absolute miss. Root mean squared error (RMSE) penalizes large misses more. Mean absolute percentage error (MAPE) gives slow speeds extra influence. Lower is better for these errors. Accuracy counts all correct severity labels, macro F1 gives each class equal weight, and High recall counts how many genuinely High targets were found.

| Model | MAE mph | RMSE mph | MAPE | Accuracy | Macro F1 | High recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical Average | 4.1913 | 7.8591 | 13.05% | 88.6% | 0.6492 | 45.3% |
| XGBoost | 3.2217 | 5.8614 | 8.81% | 92.0% | 0.7415 | 68.1% |
| GRU | 2.9512 | 5.8254 | 8.03% | 92.6% | 0.7501 | 74.3% |
| Dropout attention | 2.8759 | 5.6327 | 7.73% | 92.9% | 0.7561 | 76.3% |
| Original attention | 2.8582 | 5.5901 | 7.54% | 92.9% | 0.7598 | 77.7% |

Both attention models round to 92.9% accuracy. Their High recall differs by 1.4 percentage points. Dropout incurred **+0.0177 mph** MAE versus original attention at full coverage. The full-network result alone would favour the original model.

### How errors grow with lead time

Each cell is **MAE / RMSE in mph**. The models predict all six steps together or directly by horizon. They receive no intervening observations.

| Model | 5 min | 10 min | 15 min | 20 min | 25 min | 30 min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical Average | 4.19 / 7.86 | 4.19 / 7.86 | 4.19 / 7.86 | 4.19 / 7.86 | 4.19 / 7.86 | 4.19 / 7.86 |
| XGBoost | 2.49 / 4.17 | 2.85 / 5.08 | 3.15 / 5.70 | 3.39 / 6.19 | 3.63 / 6.60 | 3.82 / 6.96 |
| GRU | 2.35 / 4.15 | 2.68 / 5.08 | 2.91 / 5.69 | 3.09 / 6.16 | 3.26 / 6.55 | 3.41 / 6.89 |
| Dropout attention | 2.33 / 4.10 | 2.63 / 4.97 | 2.84 / 5.52 | 3.01 / 5.94 | 3.16 / 6.29 | 3.30 / 6.60 |
| Original attention | 2.31 / 4.05 | 2.61 / 4.92 | 2.82 / 5.48 | 2.99 / 5.90 | 3.14 / 6.25 | 3.27 / 6.56 |

![MAE by lead time for five speed models. The historical line stays near 4.19 mph and both attention curves rise together.](assets/readme/results/horizons.png)

The dropout model's MAE grows from 2.33 to 3.30 mph. The historical reference depends on calendar slot and location, so its aggregate varies little across horizons.

### Partial coverage

Means over five additional fixed masks per level (seeds 101–105). The original seed 42 comparison is separate. Visible and hidden identify configured inputs. All speed errors below use mph. The subset of hidden sites changes with the mask.

| Hidden sites | Model | All MAE | Visible MAE | Hidden MAE | Hidden RMSE | Hidden High recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 25% | Historical Average | 4.19 | 4.11 | 4.43 | 8.15 | 45.3% |
| 25% | XGBoost | 4.63 | 3.17 | 8.99 | 13.13 | 0.0% |
| 25% | GRU | 3.81 | 2.90 | 6.53 | 11.75 | 1.8% |
| 25% | Dropout attention | 3.07 | 2.83 | 3.79 | 7.46 | 65.1% |
| 25% | Original attention | 3.50 | 2.82 | 5.53 | 9.66 | 16.7% |
| 50% | Historical Average | 4.19 | 4.11 | 4.27 | 7.96 | 43.9% |
| 50% | XGBoost | 5.99 | 3.17 | 8.79 | 12.82 | 0.0% |
| 50% | GRU | 4.59 | 2.89 | 6.27 | 11.51 | 1.5% |
| 50% | Dropout attention | 3.29 | 2.84 | 3.75 | 7.47 | 62.8% |
| 50% | Original attention | 4.13 | 2.83 | 5.41 | 9.66 | 13.6% |
| 75% | Historical Average | 4.19 | 4.21 | 4.18 | 7.86 | 44.8% |
| 75% | XGBoost | 7.30 | 3.24 | 8.67 | 12.66 | 0.0% |
| 75% | GRU | 5.33 | 2.97 | 6.12 | 11.35 | 1.8% |
| 75% | Dropout attention | 3.57 | 2.94 | 3.79 | 7.63 | 61.0% |
| 75% | Original attention | 4.77 | 2.96 | 5.38 | 9.68 | 13.2% |

![Visible and hidden location speed errors under increasing sensor loss, comparing dropout with two controls](assets/readme/results/coverage.png)

With half the network hidden, the paired hidden-site MAE difference (dropout minus original) was **−1.667 ± 0.069 mph** across masks. Visible MAE changed little. Original attention and the ordinary GRU both fell behind a calendar average at hidden sites. The tree model's hidden High recall rounded to zero. Adding dropout improved this particular comparison but did not restore full-information performance.

## Risk and calibration

Average precision (AP) rewards retrieving rare events early in a ranking. ROC-AUC measures ranking across positive and negative pairs. Higher is better for both. Brier score and log loss penalize inaccurate probabilities. Expected calibration error (ECE) compares predicted and observed frequencies within bins. Lower is better for all three losses. A probability can rank well yet give poor estimates of frequency.

### Conditional onset

The population starts in Low or Medium with a known 30-minute outcome. All rows use the same origins and sensors.

| Model | N | Event rate | AP | ROC-AUC | Brier | Log loss | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Calibrated heads | 1,103,400 | 5.1% | 0.6871 | 0.9552 | 0.0255 | 0.0926 | 0.0016 |
| Raw heads | 1,103,400 | 5.1% | 0.6871 | 0.9552 | 0.0255 | 0.0927 | 0.0023 |
| Global frequency | 1,103,400 | 5.1% | 0.0507 | 0.5000 | 0.0482 | 0.2013 | 0.0080 |
| Historical frequency | 1,103,400 | 5.1% | 0.5992 | 0.9438 | 0.0296 | 0.1065 | 0.0063 |
| XGBoost + sigmoid | 1,103,400 | 5.1% | 0.6509 | 0.9483 | 0.0272 | 0.0994 | 0.0024 |

### Joint onset

The broader population includes already High origins as negatives for **new** onset. The event is being non-High now and entering High in the next six readings.

| Model | N | Event rate | AP | ROC-AUC | Brier | Log loss | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Calibrated heads | 1,215,249 | 4.6% | 0.6871 | 0.9595 | 0.0231 | 0.0841 | 0.0014 |
| Raw heads | 1,215,249 | 4.6% | 0.6871 | 0.9595 | 0.0232 | 0.0842 | 0.0021 |
| Global frequency | 1,215,249 | 4.6% | 0.0507 | 0.5482 | 0.0438 | 0.1828 | 0.0073 |
| Historical frequency | 1,215,249 | 4.6% | 0.5992 | 0.9492 | 0.0269 | 0.0967 | 0.0057 |
| XGBoost + sigmoid | 1,215,249 | 4.6% | 0.6509 | 0.9533 | 0.0247 | 0.0902 | 0.0022 |

![Reliability diagram comparing predicted onset risks with observed event frequencies and the equal-frequency reference](assets/readme/results/calibration.png)

At full coverage, calibration reduced conditional ECE from 0.0023 to 0.0016 with essentially unchanged AP. Calibration at hidden locations was inconsistent during development. The application shows calibrated estimates and uses the separately frozen **raw** score for decisions. Do not apply the warning cutoff to the calibrated column.

## Remaining duration

The question is how many minutes remain **if congestion is active now**. Only completed recoveries with known timing count. Among active origins, 15,476 durations were unknown and zero were right-censored in this evaluation. The complete-case restriction can favour easier recoveries.

| Estimator | Exact N | Coverage | MAE | RMSE | Median error¹ | Common MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Duration head | 176,376 | 100.0% | 46.63 | 86.00 | 21.85 | 11.23 |
| Historical mean | 176,376 | 100.0% | 72.19 | 106.87 | 49.94 | 42.08 |
| XGBoost duration | 176,376 | 100.0% | 51.97 | 85.36 | 30.41 | 17.77 |
| Dropout trajectory | 32,740 | 18.6% | 11.43 | 32.14 | 5.00 | 11.43 |

¹ Median absolute error. All error columns are minutes. Common MAE restricts every model to the 32,740 cases where the speed trajectory also gave an exact recovery within 30 minutes. A trajectory with no predicted recovery within six steps has no exact time. Its 11.43-minute error cannot be compared directly with 46.63 over the entire population.

The head reduced MAE relative to XGBoost, but **XGBoost had lower RMSE**. The head still made large individual errors. Bias below is estimate minus observed duration. The first two rows partition by origin severity and the last three partition the same cases by duration.

| Origin or remaining time | N | MAE min | RMSE min | Bias min |
| --- | ---: | ---: | ---: | ---: |
| Medium | 75,765 | 40.07 | 82.56 | -14.73 |
| High | 100,611 | 51.56 | 88.50 | -12.97 |
| ≤30 min | 61,325 | 20.86 | 46.79 | 16.96 |
| >30–60 min | 24,997 | 31.59 | 53.61 | 11.72 |
| >60 min | 90,054 | 68.34 | 110.44 | -41.69 |

![Mean absolute error in minutes for the historical mean, XGBoost and duration head by true remaining duration](assets/readme/results/duration.png)

Short events tended to be overestimated and long events underestimated. Above an hour, mean signed error was −41.69 minutes. The displayed recovery time is especially uncertain in this range.

## Warnings and episodes

### One decision per sensor and origin

A true warning anticipates a new High state within 30 minutes. Precision asks how often a resolved alert was right. Recall asks how many positive windows were warned. F2 gives extra weight to recall. False alarms per 1,000 use the known population. Unresolved alerts lack enough evidence to score. A dash means undefined.

| Rule | Precision | Recall | F2 | False alarms | Per 1,000 | Unresolved alerts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw heads | 46.1% | 80.8% | 0.7020 | 52,814 | 43.5 | 14,220 |
| Silent | — | 0.0% | 0.0000 | 0 | 0.0 | 0 |
| Historical rule | 48.4% | 67.8% | 0.6275 | 40,411 | 33.3 | 1,160 |
| XGBoost + sigmoid | 45.1% | 77.2% | 0.6757 | 52,550 | 43.2 | 1,678 |
| Original trajectory | 87.0% | 23.2% | 0.2722 | 1,946 | 1.6 | 2,602 |
| Dropout trajectory | 90.9% | 18.1% | 0.2155 | 1,012 | 0.8 | 3,983 |

The frozen raw rule at 0.119 detected **45,183 of 55,950** positive windows, missed 10,767 and produced **52,814 false alarms**. More than half of resolved warnings were false. Of the hits, 276 had uncertain onset timing. The trajectory rules were more precise but missed most positive windows.

![Window precision, window recall and episode recall of five warning rules at their frozen operating points](assets/readme/results/warnings.png)

### One decision per episode

Consecutive High observations can attract several alerts. Each evaluable onset counts once, using its earliest qualifying warning. **16,333** episodes were evaluable and 1,035 were ambiguous. Lead time is conditional on detection. Duplicates count extra warnings associated with the same episode.

| Rule | Detected | Missed | Recall | Mean lead min | Median min | Duplicates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw heads | 15,546 | 787 | 95.2% | 14.56 | 10.00 | 28,229 |
| Silent | 0 | 16,333 | 0.0% | — | — | 0 |
| Historical rule | 15,101 | 1,232 | 92.5% | 13.17 | 10.00 | 21,752 |
| XGBoost + sigmoid | 15,720 | 613 | 96.2% | 13.99 | 10.00 | 26,206 |
| Original trajectory | 7,665 | 8,668 | 46.9% | 9.77 | 5.00 | 4,869 |
| Dropout trajectory | 6,497 | 9,836 | 39.8% | 9.14 | 5.00 | 3,280 |

The XGBoost control detected **174 more episodes** than the raw rule despite lower window recall. The raw rule gave slightly more mean lead time among detections. Neither measure captures the cost of repeated alerts.

| Minimum advance notice | 5 min | 10 min | 15 min | 20 min | 25 min | 30 min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Share of episodes detected by the raw rule with this much notice | 100% | 60.0% | 43.9% | 35.1% | 28.6% | 23.7% |

## Budget and placement

Each location costs 100 simulated first-year units. Weight covered measures the share of training congestion importance represented by selected sites. Warning coverage measures the fraction of the relevant evaluation population receiving decisions. A 100% entry can reflect rounding or inferred states at unobserved locations.

| Units | Sites | Method | Weight covered | MAE ± SD mph | High recall | Warning coverage | Episode recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | Greedy | 0.0% | 4.191 ± 0.000 | 45.3% | 0.0% | 0.0% |
| 0 | 0 | Uniform | 0.0% | 4.191 ± 0.000 | 45.3% | 0.0% | 0.0% |
| 0 | 0 | Random | 0.0% | 4.191 ± 0.000 | 45.3% | 0.0% | 0.0% |
| 5,200 | 52 | Greedy | 56.9% | 3.763 ± 0.000 | 64.8% | 100.0% | 84.0% |
| 5,200 | 52 | Uniform | 24.7% | 3.553 ± 0.000 | 66.8% | 100.0% | 80.8% |
| 5,200 | 52 | Random | 26.0% | 3.584 ± 0.078 | 65.0% | 100.0% | 81.5% |
| 10,400 | 104 | Greedy | 83.3% | 3.254 ± 0.000 | 73.7% | 100.0% | 89.7% |
| 10,400 | 104 | Uniform | 52.1% | 3.218 ± 0.000 | 72.0% | 100.0% | 86.2% |
| 10,400 | 104 | Random | 51.7% | 3.242 ± 0.021 | 70.3% | 100.0% | 86.5% |
| 15,500 | 155 | Greedy | 97.2% | 2.934 ± 0.000 | 75.8% | 100.0% | 94.0% |
| 15,500 | 155 | Uniform | 74.1% | 3.039 ± 0.000 | 74.4% | 100.0% | 90.4% |
| 15,500 | 155 | Random | 74.1% | 3.055 ± 0.030 | 73.3% | 100.0% | 90.1% |
| 20,700 | 207 | Greedy | 100.0% | 2.876 ± 0.000 | 76.3% | 100.0% | 95.2% |
| 20,700 | 207 | Uniform | 100.0% | 2.876 ± 0.000 | 76.3% | 100.0% | 95.2% |
| 20,700 | 207 | Random | 100.0% | 2.876 ± 0.000 | 76.3% | 100.0% | 95.2% |

![Budget in simulated units versus speed MAE and episode detection for greedy, uniform and random placement](assets/readme/results/budget.png)

At 5,200 units greedy covered the most weight and detected more episodes, but **uniform had lower speed error**. Greedy MAE exceeded uniform by 0.210 mph and random by 0.179 ± 0.078 mph. At 15,500 units greedy had lower MAE than both. A placement objective changes which plan looks attractive.

## Camera failures

These comparisons start from 52 selected locations at 5,200 units. Failures remove selected inputs. MAE uses all network targets in mph. Warning columns, including the false alarm rate, refer to greedy. Intact is the corresponding budget reference.

| Scenario | Greedy MAE | Uniform MAE | Random MAE | Greedy precision | Greedy recall | False alarms per 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Intact | 3.763 | 3.553 | 3.584 | 33.1% | 70.3% | 65.40 |
| Single | 3.764 | 3.563 | 3.590 | 33.0% | 70.1% | 65.51 |
| Multiple | 3.773 | 3.571 | 3.609 | 33.0% | 69.7% | 65.17 |
| Important | 3.763 | 3.615 | 3.605 | 33.0% | 70.2% | 65.72 |
| 25% fixed | 3.912 | 3.695 | 3.733 | 30.2% | 68.6% | 73.02 |
| 50% fixed | 4.117 | 3.874 | 3.951 | 27.2% | 66.7% | 81.96 |
| 75% fixed | 4.685 | 4.275 | 4.404 | 22.5% | 60.9% | 96.76 |
| 100% fixed | 4.191 | 4.191 | 4.191 | — | 0.0% | — |
| Random dropout | 3.994 | 3.756 | 3.803 | 27.9% | 68.8% | 82.03 |
| Intermittent | 3.949 | 3.702 | 3.734 | 29.0% | 69.4% | 78.07 |

At 50% fixed loss MAE rose by 0.354, 0.321 and 0.367 mph for greedy, uniform and random respectively. The greedy rule's false alarm burden grew as inputs disappeared. At 75% loss, speed error was **higher** than at complete loss for all three placements. Full loss triggers Historical Average and suspends warning decisions. The table preserves the unavailable alert rates from the summary. Zero detections during abstention are a loss of service.

### Limits of inference

Placement and failure summaries use seeds 42–46. Spread is sample standard deviation across seeds. Deterministic plans can repeat exactly. No interval here estimates performance in a new city. Adjacent windows overlap, camera costs are simulated, and the same road network supplied training and testing. The results establish neither financial savings nor the performance of video-derived features in the forecasting model.

[Inspect the calculation rules](METHODOLOGY.md) · [Understand the integrated system](ARCHITECTURE.md)
