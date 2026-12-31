[← Traffic Intelligence](../README.md)

# Using Traffic Intelligence

[Overview](#overview) · [Monitoring](#traffic-monitoring) · [Forecasting](#traffic-forecasting) · [Warnings](#early-warning-centre) · [Placement](#camera-placement) · [Lab](#robustness-lab) · [Research](#research-analytics) · [System](#system-information)

Start the [two local services](SETUP.md#start-and-stop) and open [the app](http://localhost:5173/). The left menu groups operating tools, simulations and research. Collapse it for map space. On a phone open the navigation menu. The header search finds pages. Map search finds sensors. The development build also exposes a design gallery.

## Reading the evidence

**Provenance** means where a number came from. Check the mode at the top before comparing values.

| Label or concept | How to read it |
| --- | --- |
| Historical replay | Recorded speeds in the METR-LA validation period. The clock belongs to the dataset. |
| Sensor | A fixed traffic measurement location. Its ID is a name, not a speed or rank. Latitude is north/south and longitude east/west in degrees. A negative longitude is west here. |
| Configured | The simulated plan enables this location. Its historical reading can still be missing. |
| Observed | The site is enabled, online and has a genuine reading at that time. |
| Hidden | The plan or a failure removes the input. Predictions may still be available. |
| Estimated | The model infers a value from information it can see. A dash or unavailable status means no usable answer. |
| Recorded video | A separate camera recording measured from the beginning of that clip. |
| Validation snapshot | Saved results for a particular experiment. Moving the replay clock does not recompute them. |

**Reproduce the examples.** Start with a fresh browser session or clear any active failure schedule, clear the plan and reset replay. Choose sensor `773869` and +5 minutes. Position 1 on the display is API index 0. Replay position, selected sensor, horizon, applied plan and Lab schedule can survive refresh in the same tab. Bookmarks persist separately in local browser storage.

## Overview

[Open `/`](http://localhost:5173/) · [Open detailed replay](http://localhost:5173/?mode=replay)

![Overview with historical clock, four network measures, sensor map, coverage instrument, selected sensor and recorded video](assets/readme/screenshots/dashboard.png)

Use this page to ask **what can we see now, and what might happen next?**

1. Press reset and pause at **2012-05-23 08:05**. This is the forecast origin, the last time the model is allowed to see. The opening cards show **202 of 207 observed**, their **43.7 mph** mean speed, **77** sites predicted High at +5 minutes and **32** new onset warnings over the next 30 minutes. The two counts answer different questions.
2. Read the dial. **202 ÷ 207 = 97.6%** observation coverage. All 207 are enabled here, but five lack current measurements. **Edit plan** opens the budget page. Check this distinction before blaming a failure.
3. Select a sensor from the list or map. Choose 5m through 30m to change the forecast horizon, meaning the time between now and the predicted reading. Compare the displayed observation with the future estimate. Follow **View forecast** or **View warnings** for detail.
4. Use **Demo guide** and the links under **Walk through a scenario** to move between tools. The recorded-video preview opens Monitoring. Its playback position has no effect on forecasts.

### Replay and map controls

![Detailed validation replay with a selected METR-LA sensor, geographic context and inspector](assets/readme/screenshots/replay.png)

- Use **Explore the map** for the detailed replay. Reset returns to the start. Previous and next move one five-minute step. Play advances automatically. Pause to compare pages. The rate selector offers 0.5×, 1×, 2× and 4×. At 1× the nominal interval is one second per frame, subject to loading. Drag the timeline to seek.
- The last origin is 4 June 2012 at 04:15. Each forecast needs 12 readings of history and six later timestamps. A loaded failure schedule restricts the simulation to its supported origins. Clear the schedule for unrestricted replay.
- Drag to pan, use the zoom controls, select a numbered cluster to separate nearby sites and use fit or reset to restore context. Fullscreen gives more room. **Browse sensors** also works when points overlap. Type `767541` and press Enter. The inspector identifies the site near 34.11621°, −118.23799°. Toggle the bookmark to keep it for later.
- Use the layers menu and the legend on the current map. Numbers on clusters count sites. Availability symbols describe inputs. On forecast and placement maps the outer arc can summarize High or selected share respectively. Read the text beside the map before interpreting colours. The basemap comes from OpenFreeMap, OpenMapTiles and OpenStreetMap contributors.
- An observation gap leaves speed blank. During a whole-history network outage the model uses a historical average for future speeds. Warnings and conditional estimates are unavailable. If the map fails, use the sensor list, check [map diagnostics](TROUBLESHOOTING.md#map-and-browser) and keep the replay clock visible.

<details>
<summary>Phone layout</summary>

![Mobile Overview with compact navigation, historical replay controls and coverage](assets/readme/screenshots/mobile.png)

Scroll to reach the map and shared controls. Use the menu to change pages and close it before inspecting a location.

</details>

## Traffic Monitoring

[Open `/monitoring`](http://localhost:5173/monitoring)

![Road_01 original footage beside its first recorded measurement window, class distribution and region controls](assets/readme/screenshots/monitoring.png)

This page answers **what passed through the camera image?** It has its own clock. No sensor in Los Angeles is assigned to this video.

1. Choose **Road_01** under **Video source** and **Original footage** under playback. Use the video player's play, pause, volume, timeline and fullscreen controls. The time below the video is elapsed clip time. The example opens near a useful traffic segment.
2. Select **0–60 s**. The metrics summarize the chosen window, even when the playhead is elsewhere. Change to the second window, about 60–88.49 seconds, to see 57 crossings instead of 56.
3. Read the first window as follows.

| Measure | Interpretation of the first Road_01 window |
| --- | --- |
| 1,799 frames | Analyzed images in this interval. A vehicle can appear in many images. |
| 56 crossings | Tracked passages across a counting line. Horizontal bar lengths count 39 cars, 6 motorcycles, 1 bus and 10 trucks. |
| 14.33 mean / 30 peak | Average and maximum simultaneous vehicle count per analyzed frame. These are different from the crossing total. |
| 15.53% occupancy | Estimated fraction of the selected image region covered by vehicle boxes. Perspective affects it. |
| 53.60 px/s mean | Average image displacement per second. The median is the middle measured speed. The sample count tells how many usable speed estimates contributed. These cannot be read as mph. |
| 9 queue observations | Times the queue heuristic found a queue. Peak estimates describe vehicle count and image length in pixels. These are approximate. |
| High | The most frequent heuristic category in this window. The coloured strip apportions frames to Low, Medium and High. A tie has no single winner. These classes use video occupancy, independent of sensor speed ratios. |

### Process a short clip

![Completed Road_01 job with annotated detections, processing results and downloadable files](assets/readme/screenshots/annotated.png)

1. Choose original footage. Enter **1170** as the zero-based start and **150** as the frame count. Alternatively pause and choose **Use playhead** to fill the start position.
2. The **region of interest** (ROI) is the image area in which traffic is measured. Keep the registered Road_01 road polygons for this example. Other sources can use the full image. For a custom rectangle, enter percentages from the left and top edges, for example left 5, top 20, right 95, bottom 95.
3. Press **Process clip**. Watch processed frames and the tracking/reporting stages. Choose **View annotated clip** or an annotated entry in the playback list. The saved 150-frame example counted six crossings. Different regions change the result.
4. Download the annotated MP4, frame features CSV or JSON report. **Back to source** returns to the original recording. Compare windows only when their lengths and regions make that meaningful.

Some files have no recorded feature windows. A missing queue or motion sample is unknown. The empty registry entry cannot be played. Road_01 has 2,647 decodable frames despite 2,652 in its header. Shorten a rejected clip, correct the rectangle or check [worker setup](SETUP.md#enable-video-processing) if a job fails.

## Traffic Forecasting

[Open `/forecasting`](http://localhost:5173/forecasting)

![Forecast map and six speed and severity predictions for sensor 773869 above calibrated risk and remaining duration](assets/readme/screenshots/forecasting.png)

Here you can ask **how fast might traffic move at one sensor?** Start at the first origin with no applied plan.

1. Choose `773869`. The current observation is 61.125 mph. Select any row to change the active lead. The forecast map updates its timestamp and predicted severity. Green means Low, amber Medium, red High. Unknown has no valid category. Text labels and the legend duplicate the colour meaning.
2. Read across the six rows. Lead is minutes ahead, time is the future dataset clock, mph is predicted speed, and severity is computed for that location. The first six estimates rounded to two decimals are approximately **63.72, 63.98, 64.02, 64.24, 64.27 and 64.18 mph**.
3. A location's **free-flow speed** is its 95th percentile of valid training speeds. Divide predicted speed by that reference. The first forecast's ratio is about 0.93, or 93% of free flow. At least 0.75 means Low, from 0.50 up to 0.75 means Medium, and below 0.50 means High. Thresholds are research choices.
4. Read the dark 30-minute decision and the two lower panels. **Review warning decisions** takes you to the whole network. Changing one lead does not shorten the warning interval.

| Panel | What it answers |
| --- | --- |
| Calibrated risk | **High now** measures present severity. **Onset if currently Low or Medium** asks about entering High within six steps under that condition. **Joint onset risk** accounts for uncertainty about being non-High now. At a known Low origin both onset numbers coincide, about 4.43% here. |
| Remaining duration | **Medium or High now** includes both active categories. The **conditional estimate** is minutes to Low assuming congestion is active. Recovery time adds that duration to the origin. It can exceed the speed forecast horizon. At the observed Low example it is inapplicable. For hidden sites inspect the active probability before using the estimate. |
| Decision | The raw score, about 0.04186 here, is below the 0.119 cutoff. Calibrated risk is presented separately. |

**CSV** gives 1,242 rows (207 sites × six leads). **JSON** preserves the nested fields per sensor. Both include the whole frame. Avoid counting one warning six times in the CSV. During complete loss of network history the title changes to Historical Average. If the request fails, check System Information and retry after restoring the service.

## Early Warning Centre

[Open `/warnings`](http://localhost:5173/warnings)

![Network decisions filtered to early warnings with sensor detail, raw cutoff, calibrated risk and recovery estimate](assets/readme/screenshots/warnings.png)

This page asks **which locations could newly become severe?**

1. Reset to 08:05 with all sites enabled. The four counts are **32 early warnings**, **75 already severe**, **100 no warning**, **0 insufficient data**. They sum to 207.
2. Use **Filter decisions** to isolate early warnings. The table sorts by status and then decreasing raw score. Select an ID or use the sensor dropdown. The side panel explains the basis. A filter with no matches can be cleared by choosing all sensors.
3. An observed Low or Medium state uses the raw conditional score. Missing or hidden current measurements use raw joint risk. A score **at or above 0.119** triggers a warning. Confirmed High is already severe. An estimate of present High at a hidden site does not establish an observed state.
4. In the pictured first warning the measured state is Medium. The conditional recovery estimate is about 154.7 minutes. Long estimates are particularly uncertain. Follow **Inspect six forecasts** to compare the six predicted speeds. CSV and JSON export the entire frame even when the table is filtered.

No warning means the score fell below the cutoff. Insufficient data means the system abstained. An alert is a prediction and can be wrong. Consecutive alerts may refer to one congestion episode. If the decision list fails to load, check the API before interpreting missing entries.

## Camera Placement

[Open `/placement`](http://localhost:5173/placement)

![Greedy plan at a budget of 5200 simulated units with selected sensor locations and weighted coverage bars](assets/readme/screenshots/placement.png)

Use this page to ask **which measurement locations fit a budget?** Each of the 207 real sensor coordinates is one simulated candidate. The map makes no claim about camera sightlines.

1. Set the first-year budget slider or number to **5,200**. Change the algorithm selector between greedy cost-benefit, uniform spatial and seeded random. A seed makes a random choice repeatable. The preview uses seed 42.
2. Each location costs 80 installation units plus 20 maintenance units. At this budget 52 locations use 4,160 + 1,040 units. Unspent is zero. Budget utilization is spend divided by budget, 100% here. The 52 selected locations represent only **25.12%** of all sites.
3. Zoom or search the candidate map. Filled and outlined markers show selection. Horizontal bars show the fraction of total training congestion weight captured, about **56.93% greedy**, **24.69% uniform**, **22.43% random** in this preview. Length represents weight, not prediction correctness.
4. Choose **Apply & forecast** to use the plan in replay, prediction and warnings. A new plan replaces the failure schedule. Clear the plan to enable all locations. Previewing a different algorithm alone does not change the active forecast.

A zero budget yields no selected sites and activates the historical fallback. At 20,700 all sites fit, though original observations may still be missing. If the candidates fail to load, check placement readiness and the training file. Simulated units have no currency conversion.

## Robustness Lab

[Open `/robustness`](http://localhost:5173/robustness)

![Completed four-origin validation run with configuration, comparisons by availability group, detailed score denominators and a replayable schedule](assets/readme/screenshots/robustness.png)

Test **what changes when deployed locations fail**. An experiment holds the genuine future targets fixed. It varies what the models can see.

1. Choose **Use replay settings** to copy relevant context or set budget 5,200, start index 0, four origins and seeds `42, 43`. The seeds repeat the selections and failure patterns. Choose **50% outage**, **100% outage** and **Intermittent**.
2. Other choices remove one site, multiple sites, an important site or a fixed share. Random dropout changes by time step. Intermittent loss lasts for bursts. Set the count, dropout percentage, burst start percentage and length in five-minute steps where relevant.
3. Press **Run experiment**. The three methods run two seeds across three failures plus intact, giving 24 runs. Wait for completion. Use **Result scenario**, **Location group** and **Result seed** to isolate a comparison. Visible means selected and online at the origin. Hidden includes failed and unselected locations. The overall row includes both.
4. Blue bars show scenario MAE, grey the matching intact plan. Length is error in mph. Shorter is better. Read the table with the notes below. Save CSV for flat scores or JSON for full schedules before restarting the API.
5. Under **Availability schedule**, choose a method and seed. Move the step slider, expand failed IDs and compare online, failed and unselected counts. The first 11 steps supply preceding history. **Replay this run** carries the plan and schedule into replay. **Clear schedule** keeps the placement.

| Table group | How to compare |
| --- | --- |
| Speed and severity | MAE is average absolute error. RMSE gives large errors more weight. Macro F1 balances three classes. High recall asks how much severe traffic was detected. |
| Alerts and episodes | Precision is the share of resolved alerts that were right. Recall is the share of positives detected. Check false alarms, unresolved outcomes, unique episodes, repeat warnings and minutes of advance notice. |
| Duration | MAE in minutes uses completed recoveries. Unknown or censored events have no exact recovery time. |
| Coverage and sample size | Prediction coverage asks whether an answer was produced on a relevant target. Read the target counts. A mean ± sample standard deviation summarizes seeds, and a dash indicates an unavailable statistic. |

The server permits one active experiment and at most 2,160 origin evaluations per request. Reduce windows or scenarios if rejected. Small samples can contain no High events. Complete loss can still produce a speed estimate while warnings abstain. See [limits](API.md#robustness-lab).

## Research Analytics

[Open `/analytics`](http://localhost:5173/analytics)

![Saved placement and failures validation results with method comparison bars, metric table and schedule replay](assets/readme/screenshots/research.png)

Use **Forecast models** to review saved validation results. Choose the simulated availability preset. For 0%, 25%, 50%, 75% and 100% nominal loss, 0, 52, 104, 155 and 207 locations are hidden respectively. The gauge counts enabled inputs. The map displays the saved seed-42 mask. Search and inspect a point as in Overview.

1. Compare full coverage with 50% loss. Read the four top figures as speed MAE and RMSE in mph, severity accuracy and High recall across all sites and horizons. In **Forecast error**, switch MAE/RMSE. The horizontal axis is minutes ahead and the vertical axis is error in mph. Blue shows dropout attention, graphite the original attention model and dashed taupe Historical Average. Click a horizon for exact values or toggle model rows to hide lines. **Reset chart** restores all models and aggregate values. At 100% loss read the Historical fallback label.
2. Switch to **Placement & failures**. The saved validation example uses 24 origins, three seeds and 90 runs. Use the same filters, MAE legend and schedule controls as in the Lab. **Replay this run** explicitly applies its settings. **Historical replay** returns to the interactive view.
3. Changing a preset reads a saved comparison. It never starts a new study. The page can use bundled coordinates when the API is unreachable. A saved metric cannot stand in for a missing sensor observation. For final held-out evidence use [Results](RESULTS.md).

## System Information

[Open `/system`](http://localhost:5173/system)

![System Information table showing the API version and nine integration checks](assets/readme/screenshots/system.png)

1. Look for API **1.5.0**, ready metadata, available validation replay, a loaded forecasting stack and available simulated placement.
2. Check **207** catalog locations and **72** files verified at startup. The freeze baseline `3809635` identifies the model source. It is older than the integrated application. The separate research freeze contains 234 files.
3. The last rows report the recorded feature table and synthetic corridor configuration. Presence alone does not prove a new processing job will work. This read-only page has no simulation controls.
4. If a row is unavailable, inspect [system issues](API.md#readiness), restore the named dependency and restart the backend. Refresh the page before returning to Overview. A disconnected backend offers no evidence about traffic conditions.

[Present this workflow](DEMONSTRATION.md) · [Resolve common problems](TROUBLESHOOTING.md)
