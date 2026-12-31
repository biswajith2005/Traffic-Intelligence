[← Traffic Intelligence](../README.md)

# From three implementations to one application

The original question was how to anticipate congestion when a limited budget leaves parts of the network unobserved. Three contributions were needed. One measured vehicles in recordings, another predicted future traffic, and a third decided which inputs a deployment could afford. The integration challenge was to let those tools work together without inventing a relationship between unrelated roads and recordings.

The dates and short commit IDs below come from repository history. Inspect a milestone locally with `git show --stat 4e7c92c` or substitute another ID. A commit dates the recorded change. It does not establish when work first began.

## Original contributions

| Contributor | Evidence and scope before system integration |
| --- | --- |
| Mourya Eswar · Member 1 | Initial traffic project `a6ff151` on 28 October 2026. Video inspection `3518908` on 18 December. Speed and density `e856bb4`, lane queue deduplication `0fccaa0`, source registry `45c749b`, feature table `43e43c0`, validation report `513dc5a` and [video handover](member1_video_processing_handover.md) `7983c71` on 24 December. |
| Bathula Biswajith Yadav · Member 2 | The 16 December forecasting series established the data pipeline, model comparisons, missing-sensor improvements, forecasting freeze and integration example. The interface and geographic workspace followed on 25 December. |
| Venkata Darshini · Member 3 | Earlier analysis and visualization `0dd39b4` on 7 December and crossing work `fbf3e7b` on 15 December. Camera network, optimization and robustness work `d9a728a` on 26 December. See [network](member3_phase1_camera_network.md), [placement](member3_phase2_camera_placement.md) and [failure experiments](member3_phase3_robustness.md). |

### Forecasting milestones

The [forecasting log](forecasting.md) records tasks and development experiments in more detail than the commit boundaries.

| 16 December 2026 | What changed and why |
| --- | --- |
| `c31e195` | Preparation, historical and tree controls, recurrent speed forecasting, masked attention, severity and duration. Explicit target masks prevented a filled input from becoming a genuine label. |
| `1e56a84` | Calibrated onset probability and the first warning system. Its requirement for an observed current state limited use at hidden locations. |
| `90fb4b8` | Training with missing sensors addressed both dropout exposure and hidden-location forecasting. The original attention checkpoint remained a control. |
| `1f4c4d2` | Separate present-High and conditional-onset heads represented uncertainty about the current state. |
| `767f032` | A separate Medium-or-High classifier and duration estimator allowed conditional recovery estimates when the origin was hidden. |
| `3809635` | Reliability study compared warning rules and retained simple raw thresholding at 0.119. |
| `661d7d8` | [Forecasting freeze](forecasting_model_freeze.md) recorded the chosen stack, controls and hashes. The baseline commit recorded inside the freeze is the preceding model revision. |
| `06599c0` | [Member 3 handover](member3_forecasting_handover.md) exposed [FrozenStack](../examples/member3_forecasting.py), fixed sensor order, validation windows and externally supplied availability. |

The forecasting merge appears as `c225e5d` on 18 December. The freeze's references to pending placements and reserved evaluation reflect that point in time. The subsequent integration and final reports supply the later evidence.

### Interface and geographic workspace

On 25 December, `a85370c` recorded the Architectural Titanium [design system](../frontend/DESIGN_SYSTEM.md). Commit `8794b99` introduced the [interactive network](../frontend/NETWORK_MAP.md) with a genuine geographic basemap, sensor lookup and availability layers. At that stage the saved validation snapshot could illustrate missing inputs. Interactive replay and per-sensor inference required a backend.

## System integration

The team used `feature/system-integration` as the common branch. Git history establishes its integration work through the 29 December merges `071cf02` for Member 1 and `8f363f4` for Member 3. Git does not establish an exact branch creation time from these commits alone.

Bathula Biswajith Yadav implemented the integration work below using the original components. The distinction matters for reproducing the study. The [earlier report](FINAL_PROJECT_REPORT.md) describes a synthetic corridor and development evidence. Its 12 candidate sites and 14 road segments cannot be treated as the 207-location forecasting evaluation.

| Phase | Commit and date in December 2026 | Integration outcome |
| --- | --- | --- |
| 1 | `4592dee` · 29 | FastAPI, project-relative readiness checks, typed schemas, sensor metadata, frontend connectivity and proxy |
| 2 | `1c81d8b` · 29 | Chronological validation replay, 3,411 origins, masks and interactive map measurements |
| 3 | `c619539` · 29 | Frozen inference, serialization and caching, six leads, severity, risk, duration, warnings and exports |
| 4 | `542cf85` · 30 | Geographic point adapter, training-only congestion weights, equal simulated prices and shared placement context |
| 5 | `ecb8414` · 30 | Continuous camera failure schedules, bounded validation jobs, comparison groups, exports and replayable scenarios |
| 6 | `9f29ef3` · 30 | Recorded observations, playback and isolated tracking jobs beside the forecasting workflow |
| 7 | `1e573c1` · 30 | Eight connected pages, shared workspace, navigation, saved research views and demonstration workflow |
| 8A | `2e1b6e3` · 30 | Fixed [protocol](phase8a_evaluation_protocol.md), condition grid, denominators and application acceptance criteria |
| 8B | `d08fd70` and `06fe5fe` · 30 | [Offline runner](phase8b_runner.md), validation parity checks, resource bounds, checkpoint verification and [separate release adapter](phase8b_release.md) |
| Preservation | `4e7c92c` · 31 | Published verified held-out summaries, completion record and seal |

### Compatibility decisions

- **Legacy storage.** The HDF5 layout caused pandas compatibility problems. PyTables recovered the axes and matrix. Downstream adapters verify the same ordered IDs before exchanging arrays.
- **Training versus serving.** The historical Windows CUDA shutdown issue prompted separate checkpoint reload checks. Successful inference does not by itself explain an earlier process exit. The integrated server uses serialized CPU predictions and isolated model verification.
- **Synthetic versus geographic coverage.** The placement adapter reused Member 3's ranking and failure methods while giving each real sensor a single simulated point candidate. It did not transfer corridor fields of view to Los Angeles.
- **Video versus sensor speed.** The isolated worker retained Member 1's original files and uses job-local outputs. It reports pixel motion and recording-relative time. The separate environment protects forecasting pins, and the API keeps the measurement sources distinct.
- **Repeated evaluation cost.** Exact schedule reuse, bounded batches, continuous timelines and verifiable checkpoints made the full design executable without reducing the number of conditions.

## Application acceptance

The local completed `outputs/final_evaluation/acceptance.json` records **pass for A01–A10**. It is a local evidence file. Git includes the [template](../configs/evaluation/acceptance.template.json) and [criteria](phase8a_evaluation_protocol.md), not a portable copy of all machine-specific logs.

| Checks | Scope |
| --- | --- |
| A01–A03 | Freeze and startup, replay boundaries and missing history, video playback and processing |
| A04–A06 | Direct prediction and export parity, warning semantics, placement costs and masks |
| A07–A09 | Failure jobs and schedules, saved research, cross-page workflow and refresh |
| A10 | Accessibility, responsive layouts and performance |

The acceptance record covers 44 targeted tests, the TypeScript and production build, keyboard checks and Chrome at widths 360, 768, 1280 and 1440. The validation workflow recorded 61 request chains with no stale results or timeouts. Reference CPU performance was 8.10 seconds to start and 624.75 ms for the first forecast. For 30 distinct warm calls the median was 53.34 ms and p95 was 62.75 ms. For 30 cache hits these were 7.16 and 8.76 ms. These are local measurements, with no concurrency or production latency guarantee.

## Closing the evaluation

The final study preserved the specified models and decision thresholds. The release record and protocol describe the authorization boundary, while the later [completion record](../reports/final_evaluation/complete.json) records execution. Completion was recorded at **04:51:41 UTC on 31 December 2026**. The 230 logical conditions used 151 distinct schedules, 79 exact reuses and 270 paired comparisons.

To check the published chain from PowerShell at the repository root, read only the release and published reports.

```powershell
$folder = 'reports/final_evaluation'
$complete = Get-Content "$folder/complete.json" -Raw | ConvertFrom-Json
(Get-FileHash "$folder/complete.json" -Algorithm SHA256).Hash -eq (Get-Content "$folder/complete.seal" -Raw).Trim()
(Get-FileHash "$folder/summary.json" -Algorithm SHA256).Hash -eq $complete.results.summary
(Get-FileHash configs/evaluation/phase8b_release.json -Algorithm SHA256).Hash -eq $complete.results.release
```

Expect three true values with the documented checkout. This verifies the published links in the chain. The local per-cell workspace, acceptance logs and separate model bundle have different preservation requirements. The report digest alone cannot reproduce their contents. Use [Setup](SETUP.md) for restoration and [Results](RESULTS.md) for the findings. No further held-out run is required.
