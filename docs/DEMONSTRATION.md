[← Traffic Intelligence](../README.md)

# A 12-minute demonstration

**Question for the audience** — if the budget pays for only 52 of 207 locations, which places should we observe, and what happens when some stop reporting?

[Full walkthrough](USER_GUIDE.md) · [API](API.md) · [Held-out evidence](RESULTS.md)

## Before presenting

- [ ] Complete [setup](SETUP.md), including the isolated worker and verified YOLO checkpoint. Keep the laptop connected to power.
- [ ] From the repository root in terminal 1 start the local backend.

```powershell
.\.venv\Scripts\python.exe -B -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

- [ ] After startup, open a second PowerShell terminal in the same folder.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health
npm.cmd --prefix frontend run dev
```

- [ ] Open [System Information](http://localhost:5173/system). Confirm 207 sites, 72 files, loaded forecasting and available placement. Check Road_01 playback, the map and one completed annotated example.
- [ ] Keep the [annotated clip screenshot](assets/readme/screenshots/annotated.png), [validation Lab](assets/readme/screenshots/robustness.png) and [final figures](RESULTS.md) available locally. Avoid starting another Lab or vision job before the presentation.
- [ ] Use a fresh tab session for the demo. Clear any previous schedule and plan, reset to the first origin, pause and choose `773869` at +5 minutes. Keep the same tab for navigation.

## 0–2 minutes · Establish the clock and evidence

Choose **Overview**. Point to the date, coverage gauge and video preview. Open **Explore the map**, search for `767541`, inspect its coordinates and return to `773869`. Step forward once and reset.

> “We are looking at the morning of 23 May 2012. All 207 locations are enabled. Only 202 have measurements right now. The other five are gaps in the original record.”

Introduce each contributor. Mourya Eswar developed the original detection, tracking and video measurements. Venkata Darshini developed the placement and failure experiments. Bathula Biswajith Yadav developed the forecasting and warning models, built the interface, integrated the three contributions and performed application and research evaluation.

## 2–4 minutes · Process a recording

Choose **Traffic Monitoring → Road_01 → Original footage**. Select **0–60 s**. Show 56 crossings, mean 14.33 vehicles per frame and about 53.60 pixels per second. Explain the difference between a passage count and the number visible at once.

Enter start frame **1170** and **150** frames. Keep **Registered road polygons**. Select **Process clip**. Point to progress. Once completed, open **View annotated clip**, pause on tracked vehicles and show the download options. If processing is still running, continue through the next section and return afterward.

> “The worker tracks vehicles inside the road region. This is an independent recording. Converting image movement to road speed would require calibration and a verified location match.”

## 4–6 minutes · Explain a forecast and a warning

Choose **Traffic Forecasting** at the first origin. Select `773869`. Compare observed 61.125 mph with the +5 forecast of 63.72 mph. Click +30 and back. Show the CSV and JSON controls.

Choose **Early Warning Centre**. Read 32 warnings and 75 already severe. Filter to **Early warning**, click the first row and compare the raw decision score with the calibrated panel.

> “We predict six future readings. The warning asks whether a new High state may begin anywhere in that half hour. The decision cutoff is 0.119 on the raw score. Recovery time answers a separate question, conditional on congestion being active.”

## 6–8 minutes · Spend a simulated budget

Open **Camera Placement**. Set **5,200** units. Compare the three algorithms. Choose **Greedy cost-benefit** and show installation 4,160 and maintenance 1,040. Point out 52 selected, 155 unselected and 56.93% weighted coverage. Click **Apply & forecast**. Inspect a hidden sensor and read its estimated state.

> “A quarter of the locations account for over half the training congestion weight. That does not tell us the error on unobserved roads. We have to measure it.”

## 8–10 minutes · Break the plan

Open **Robustness Lab**. Set budget 5,200, start 0, four origins, seeds `42, 43`. Choose **50% outage**, **100% outage** and **Intermittent**. Submit. The 24 runs include matching intact deployments.

1. Select 50% loss and greedy. Half the 52 selected locations leaves 26 online before genuine gaps. Compare the blue scenario bars with grey intact bars. Switch overall, visible and hidden groups.
2. Select 100% loss and **Replay this run**. Check Historical Average in Forecasting and insufficient data in Warnings. Explain why speed estimates can remain available.
3. Clear the schedule and then the plan. If time allows, export the Lab JSON before stopping the API.

> “We hide historical inputs and keep the original future outcomes. When every location disappears the system falls back to historical speed patterns and abstains from issuing warnings.”

## 10–12 minutes · Separate the demo from the study

Open **Research Analytics**. Toggle a forecast outage preset and show **Placement & failures**. Point at the validation label. Then switch to the [published results](RESULTS.md), outside the application.

> “This screen is a development snapshot. The final study covered 230 conditions. Original attention was slightly better with all sites enabled. With half hidden, dropout training reduced error at hidden sites from 5.41 to 3.75 mph.”

Show the [budget comparison](assets/readme/results/budget.png). At 5,200 units uniform had lower speed error, while greedy detected more episodes. End with the false alarm trade-off. At full configured coverage the proposed system detected 95.2% of evaluable episodes but only 46.1% of resolved alert windows were correct.

> “The most accurate placement depends on what we value. Before field use we would need better warning precision, verified camera alignment and evaluation in other locations.”

## If something fails

| Problem | Continue the presentation |
| --- | --- |
| No internet or street tiles | Use the ID selector and local replay. Open the [captured geographic view](assets/readme/screenshots/replay.png) for spatial context. Identify it as a screenshot. |
| Slow or unavailable video worker | Play an existing completed annotation or show the saved clip image and recorded features. Say which one you are using. |
| Lab still busy | Show the saved Analytics comparison. Its 24 origins and three seeds differ from the four-origin demonstration. |
| Backend unavailable | Use the eight [page captures](USER_GUIDE.md) and local research charts. State clearly that this is a recorded walkthrough. |

After questions, finish active jobs, save downloads and press **Ctrl+C** in both service terminals. No training or final study commands belong in this demonstration.
