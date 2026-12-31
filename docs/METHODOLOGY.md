[← Traffic Intelligence](../README.md)

# Research methodology

[Data](#two-independent-measurement-systems) · [Forecasts](#forecasting-speed) · [Risk](#onset-risk) · [Duration](#remaining-duration) · [Warnings](#warning-decisions) · [Placement](#placement-and-failures) · [Scoring](#scoring)

The central experiment hides measurements that originally existed and evaluates predictions against the unchanged record. This makes it possible to ask how much forecasts depend on sensor placement without installing any cameras.

## Two independent measurement systems

**Road speeds.** METR-LA provides repeated measurements in mph at 207 geographically identified locations. The [DCRNN dataset reference](https://github.com/liyaguang/DCRNN) supplied the sensor metadata and missing-value convention. [PyTables reconstruction](../src/forecasting/data_loader.py) decodes the original HDF5 axes and verifies them against the ordered catalog. The dataset clock is preserved. No geographical adjacency is inferred from sensor IDs.

**Recorded footage.** The [video registry](../outputs/camera_registry.csv) links project recordings to camera IDs. The worker uses YOLO11n detections and ByteTrack identities for cars, motorcycles, buses and trucks. A region restricts the analysis to road pixels. Counting line crossings distinguishes vehicles passing a boundary from simultaneous frame counts. Image-plane displacement and elapsed time yield pixels per second. Camera motion and perspective limit interpretation. The queue method uses lane geometry and usable tracks where available. See [original video work](member1_video_processing_handover.md) and [worker integration](../backend/app/vision_worker.py).

Occupancy estimates the union of vehicle bounding boxes intersecting the region divided by region area. [Video classification](../src/classify_congestion.py) smooths occupancy over up to 30 frames and uses empirical quantiles 0.3333 and 0.6667. The clip or recording defines its own relative thresholds. That retrospective heuristic is unsuitable as a causal input to a different road's forecast. No synchronized site pairing, physical speed conversion or feature fusion was established.

## Time, masks and labels

The published [preparation record](forecasting.md) describes 34,272 five-minute rows. Split chronologically before making windows. Dates are inclusive in 2012.

| Split | Dataset clock | Rows | Forecast origins | Purpose |
| --- | --- | ---: | ---: | --- |
| Training | Mar 1 00:00 – May 23 07:05 | 23,990 | 23,973 | Fit preprocessing, predictors and importance |
| Validation | May 23 07:10 – Jun 4 04:45 | 3,428 | 3,411 | Selection, calibration, development studies and interactive replay |
| Held out | Jun 4 04:50 – Jun 27 23:55 | 6,854 | 6,837 | Completed final evaluation only |

Let $x_{ti}$ be speed at time $t$ and sensor $i$. Genuine observation flag $O_{ti}$ requires a finite, positive recorded speed. DCRNN masks zeros. The same convention avoids treating a missing code as gridlock, though true stops cannot be distinguished from that code. Positive extremes remain. [Preprocessing](../src/forecasting/preprocess.py) carries the last valid value forward, even from earlier splits. The 66 leading training cells with no predecessor receive a zero placeholder. Original masks never change.

The [scaler](../src/forecasting/scaler.py) learns each sensor's mean and standard deviation from genuine training cells only. A constant series uses a safe scale. The [sequence loader](../src/forecasting/sequences.py) indexes windows lazily. Origin $t$ closes the history $t-11,\ldots,t$. Targets are $t+1,\ldots,t+6$. Stride is one. Each split loses 17 possible start positions. No forecast window crosses a split.

Deployment $P_i$, online status $A_{ti}$ and genuine measurements govern visibility. Training can also hide whole locations using a sampled keep flag $D_i$. In ordinary inference $D_i=1$.

$$
V_{ti}=O_{ti}P_i A_{ti}D_i,\qquad
z_{ti}=
\begin{cases}
(x_{ti}-\mu_i)/s_i & V_{ti}=1\\
0 & V_{ti}=0
\end{cases}
$$

Models receive a visibility channel with the normalized speed. A hidden reading and any forward-filled copy are unavailable for encoding. Only the **original future** observation mask controls target validity. Calendar features come from known timestamps.

### Congestion severity

The [target definitions](../src/forecasting/targets.py) compare each site with its own free-flow reference. A slow speed on one road might be normal on another.

$$
f_i=Q_{0.95}\{x_{ti}: t\in\mathrm{train}, O_{ti}=1\},\qquad r_{ti}=x_{ti}/f_i
$$

$$
S_{ti}=
\begin{cases}
-1 & \text{observation unknown}\\
0\ \text{(Low)} & r_{ti}\ge 0.75\\
1\ \text{(Medium)} & 0.50\le r_{ti}<0.75\\
2\ \text{(High)} & r_{ti}<0.50
\end{cases}
$$

For [predicted severity](../src/forecasting/congestion_severity.py), invalid predictions are unknown. Finite negative predictions are flagged and floored at zero for classification. Speed evaluation retains the original forecast. These boundaries are frozen research choices, without independent traffic-engineering validation.

## Forecasting speed

Every method outputs mph for six leads at all locations. They differ in what they can infer about a location that goes silent.

| Predictor | Computation and fit | What it misses |
| --- | --- | --- |
| [Historical Average](../src/forecasting/historical_average.py) | Mean of valid training speeds by sensor, weekday and five-minute slot. A group needs one observation. Fall back to sensor/slot across days, sensor mean, then global mean. | Handles complete loss but cannot detect unexpected incidents. Persistence, an earlier reference, carries the latest available value instead. |
| [XGBoost](../src/forecasting/xgboost_model.py) | Shared squared-error histogram regression. [Features](../src/forecasting/features.py) describe 12 masked lags, recent changes, rolling summaries, missingness, sensor, calendar and lead. Seed 42 sampled 512 genuine targets per sensor and horizon, 635,904 total. 120 trees, depth 8 and learning rate 0.08. | Efficient nonlinear baseline. No direct exchange of current evidence across sites. |
| [GRU](../src/forecasting/gru_model.py) | A gated recurrent unit remembers changes within the last hour. Two shared 64-unit layers, dropout 0.1, two input channels, eight identity values and four cyclic calendar values per future time. A 64-unit ReLU head predicts six changes together, added to the masked final standardized input. | Identity and time distinguish sites, but histories are encoded independently. |
| [Original attention](../src/forecasting/gru_attention_model.py) | Adds projected identity and exchanges evidence across sites using four heads and residual normalization. Trained on ordinary histories. | Strong full-coverage comparator, vulnerable to entire locations disappearing. |
| [Dropout attention](../src/forecasting/train_gru_attention_dropout.py) | Same architecture from fresh initialization. Randomly hides sites for entire histories and learns from the genuine future targets at those sites. | Gains under missing inputs can cost accuracy at full coverage. It cannot recover information absent across the entire network. |

### Masked attention and sensor dropout

A location with no history can ask a question using its identity. It cannot offer a hidden measurement as an answer. A batch produces $B\times207\times64$ temporal representations. Each [attention head](../src/forecasting/masked_attention.py) has width 16. For a sample let $J$ contain sites with at least one visible historical reading. With tokens $H$ equal to GRU output plus projected identity, inference for head $h$ uses

$$
Z_h=\operatorname{softmax}\left(\frac{Q_h K_{h,J}^{\mathsf T}}{\sqrt{16}}\right) V_{h,J},
\qquad H'=\operatorname{LayerNorm}\left(H+[Z_1,\ldots,Z_4]W_O+b_O\right).
$$

Here $V_{h,J}$ denotes attention value vectors. The visibility mask above is a separate Boolean tensor. All queries survive. During training attention dropout is 0.1. An empty key set gets a safe internal slot and the update is discarded. Public inference then uses Historical Average for speed and the derived severity only. Attention weights cannot establish physical links between roads.

Per training sample draw $k$ uniformly from $\{0,52,104,155\}$ and sample a subset $U$ of $k$ sensor indices without replacement. Use $D_i=\mathbf{1}[i\notin U]$ through all 12 steps. An ordinary control has $k=0$. Training minimizes masked standardized MAE over genuine future cells $G$.

$$
L=\frac{1}{|G|}\sum_{(t,i,h)\in G}\left|\widehat z_{t+h,i}-z^{\mathrm{target}}_{t+h,i}\right|
$$

Empty batches skip the update. The dropout training run used 23,973 windows, 27,652,037 valid cells, seed 42, Adam at 0.001, batch 32, gradient norm cap 1 and up to 12 epochs. Selection minimized the mean of four validation losses at 0%, 25%, 50% and 75% hidden before historical fallback. Epoch 12 was frozen. The original recurrent controls selected on ordinary validation loss. See [training details](forecasting.md).

## Frozen features and development separation

Lightweight heads use the frozen dropout backbone in evaluation mode. A sensor gets **110 values** — 64 attention coordinates, eight identity values, twelve visible history ratios, twelve visibility indicators, six forecast ratios, four cyclic origin features, free-flow speed divided by 65, origin visibility, visible history fraction and network history coverage. Hidden ratios are zero. The heads see neither future labels nor a hidden origin's real state.

| Head development stage | Inclusive dataset times in 2012 | Windows |
| --- | --- | ---: |
| Fit | Mar 1 00:00 – May 15 07:05 | 21,669 |
| Select | May 15 07:10 – May 23 07:05 | 2,287 |
| Calibrate | May 23 07:10 – May 27 07:05 | 1,135 |
| Assess | May 27 07:10 – Jun 4 04:45 | 2,259 |

Each block starts with fresh history and ends with its own targets. Duration searches also stop at the boundary. The backbone and free-flow references had prior exposure to the full training interval, and validation informed earlier checkpoint choices. These development assessments are correlated. Only the later sealed evaluation was held out from model selection.

## Onset risk

**High now** and **becoming High** are different events. At a genuinely non-High origin, any observed High in the next six steps establishes a positive. A negative requires six known non-High observations. Gaps without positive evidence leave the outcome unresolved. Already High origins are ineligible for conditional onset and structurally negative for new onset. An unknown actual origin is unscored.

Let $X$ be observable information, $H_t$ indicate High now, and $E$ indicate any High during the forecast. The [coverage-aware estimator](../src/forecasting/coverage_aware_probability.py) computes

$$
q=P(H_t=1\mid X),\qquad c=P(E=1\mid H_t=0,X),\qquad
j=P(H_t=0,E=1\mid X)=(1-q)c.
$$

An observed Low or Medium fixes $q=0$. Observed High fixes $q=1$, leaves conditional risk inapplicable and sets joint onset to zero. Hidden sites require estimated state risk. If no network history exists, the system abstains.

Two ReLU networks of widths 110 → 48 → 16 → 1 learn state and onset logits. The state task uses known artificially hidden origins. The onset task uses resolved eligible examples from both groups. Training encoded all sites and sampled 48 per window, without reweighting. Adam at 0.002, batches of 4,096 and binary cross-entropy selection chose epoch 12 for both. Separate sigmoid calibrators map logits to hidden state, observed onset and hidden onset probabilities. Joint risk combines the corresponding components. Calibration changes probability magnitudes and may not improve every subgroup.

Controls include training event frequency, a smoothed sensor/time/state reference and [logistic XGBoost](../src/forecasting/severe_probability.py) with post-fit sigmoid calibration. The latter depends on an observed current state. Trajectory controls simply check the predicted High labels. Those binary decisions have no calibrated confidence.

## Remaining duration

For an active origin (Medium or High), how long until the next Low reading? The exact label requires genuine, consecutive evidence through recovery. For an observed first Low at step $k$ the label is

$$
D_t=5\min\{k\ge1:S_{t+k}=0\}\quad\text{minutes}.
$$

A gap before recovery makes the duration unknown. An uninterrupted active run reaching a block end is right-censored. Observed Low means inapplicable. None of these cases is a zero-minute training label. A six-step trajectory with no recovery says only **beyond 30 minutes**.

The [duration model](../src/forecasting/coverage_aware_duration.py) separately estimates activity $a=P(S_t\in\{1,2\}\mid X)$ and conditional minutes. This active probability includes Medium, unlike $q$. Two 110 → 96 → 48 → 1 networks use the shared frozen features. With regression output $u$ the selected model predicts

$$
\widehat D_t=5+60\log(1+\exp u),\qquad
\widehat T_{\mathrm{recovery}}=T_t+\widehat D_t\ \text{minutes}.
$$

Adam at 0.002 trained candidates for up to 12 epochs. State classification used hidden known labels, binary cross-entropy and sigmoid calibration. Absolute error on completed cases selected duration epoch 10 and the state head selected epoch 12. Smooth L1 and censored lognormal candidates remained development comparisons. The selected estimate targets a **conditional median among completed cases**. Unknown and censored exclusions can bias the fit. It is never multiplied by activity probability. At a hidden location it remains hypothetical, even when estimated activity is unlikely.

[Duration controls](../src/forecasting/congestion_duration.py) use historical completed-case means, XGBoost regression or first predicted Low. Their coverage differs. Compare exact times on matched cases as well as each method's own denominator.

## Warning decisions

The [frozen policy](../src/forecasting/coverage_aware_early_warning.py) uses raw sigmoid probabilities before calibration. Let $s$ be the operational score.

$$
s=
\begin{cases}
c_{\mathrm{raw}} & \text{observed Low or Medium}\\
(1-q_{\mathrm{raw}})c_{\mathrm{raw}} & \text{current state unobserved, network usable}
\end{cases}
\qquad \mathrm{warn}=\mathbf{1}[s\ge0.119].
$$

Observed High bypasses scoring as already severe. With no evidence the output is insufficient data. There is no cooldown, confirmation delay or duplicate suppression. The original XGBoost control remains at 0.120.

Selection used May 27 07:10 through May 31 07:05, then assessment used May 31 07:10 through June 4 04:45. Both periods had previous development use. Seed 505 supplied nested masks at four coverage levels. The search pooled F2 over known joint outcomes and compared raw and calibrated scores, shared, state-specific and coverage-specific thresholds in 0.001 steps. A more complex rule needed at least 0.005 improvement. Temporal policies also traded fewer alerts against lost detection or lead time. The shared raw rule remained frozen.

## Placement and failures

The [original corridor](member3_phase1_camera_network.md) tests algorithms on synthetic segments. The [integrated adapter](../backend/app/placement.py) instead assigns each candidate exactly one METR-LA location. If $n_i$ is the sensor's genuine training count and $m_i,h_i$ count Medium and High readings, define

$$
w_i=\frac{m_i+2h_i}{2n_i},\qquad
C(P)=\sum_i P_i(80+20)\le B,\qquad
W(P)=\frac{\sum_i P_i w_i}{\sum_i w_i}.
$$

The 80 installation and 20 maintenance units are simulated. Count coverage is selected count divided by 207. Weighted coverage measures historical importance. [Greedy](../src/optimize_camera_placement.py) ranks incremental covered weight per cost. Disjoint equal-cost points simplify this to importance order. Uniform spatial selection spreads points by distance using a local coordinate projection. Seeded random shuffles candidates. All use the same budget and restore canonical ID order.

The [failure functions](../src/camera_failure_simulation.py) remove one, two, the most important or a fixed fraction of deployed sites. At a budget of 5,200 the fixed scenarios remove 13, 26, 39 or 52 locations. Temporal dropout independently removes sites at 25% per step. Intermittent outages start with 4% probability on eligible steps, last eight steps and require an online step between bursts. Failures do not refund costs. A continuous 6,848-row schedule preserves overlap across 6,837 origins. Seeds 42–46 pair methods and budgets. Only the 5,200-unit placement was subjected to the final failure sweep.

## Scoring

Use genuine outcomes only. For $n$ valid predictions with errors $e_i=\hat y_i-y_i$, speed in mph or duration in minutes,

$$
\mathrm{MAE}=\frac{\sum_i|e_i|}{n},\quad
\mathrm{RMSE}=\sqrt{\frac{\sum_i e_i^2}{n}},\quad
\mathrm{MAPE}=\frac{100}{n}\sum_i\left|\frac{e_i}{y_i}\right|.
$$

MAPE here uses positive observed speeds. Coverage divides issued predictions by relevant known targets. Accuracy divides correct classifications by scored cases. Class recall is true positives divided by actual positives. Macro F1 averages the three class F1 scores equally.

$$
\mathrm{Precision}=\frac{TP}{TP+FP},\quad
\mathrm{Recall}=\frac{TP}{TP+FN},\quad
F_\beta=\frac{(1+\beta^2)TP}{(1+\beta^2)TP+\beta^2 FN+FP}.
$$

System recall counts abstentions on positives as misses. False alerts per thousand are $1000\,FP/N_{\mathrm{known}}$. A hidden site already High can produce a false onset alert. Unknown outcomes remain separate. Empty denominators are undefined. F2 weights misses more heavily than F1.

For binary outcomes $y_i$, probabilities $p_i$ and ten equal-width bins $B_b$, Brier and calibration error are

$$
\mathrm{Brier}=\frac{1}{n}\sum_i(p_i-y_i)^2,\qquad
\mathrm{ECE}=\sum_{b:|B_b|>0}\frac{|B_b|}{n}|\bar p_b-\bar y_b|.
$$

Log loss penalizes confident mistakes. Average precision sums precision weighted by recall increments. ROC-AUC compares rankings. Report discrimination and calibration separately.

An episode is a contiguous High run bounded by known non-High readings. Ambiguous edges and missing boundaries are tracked separately. A qualifying origin must see that onset as its first High 5–30 minutes later with no intervening gap. Credit the earliest correct alert once. Additional hits count as duplicates. Score window outcomes with confirmed positives even if timing is uncertain, but omit uncertain exact lead times.

The [freeze](forecasting_model_freeze.md) binds model files, source, configuration and fitted parameters by SHA-256. The [final protocol](phase8a_evaluation_protocol.md) fixes targets, groups, schedules, metrics and comparisons. The [runner](phase8b_runner.md) checks target alignment and exact prediction reuse across conditions. See [Results](RESULTS.md) for failures as well as gains.
