[← Traffic Intelligence](../README.md)

# Architecture and data contracts

[System overview](../README.md#architecture) · [API contracts](API.md) · [Methods](METHODOLOGY.md)

Trace a request from the browser before changing an interface. There are three distinct kinds of time in this repository. The browser replays historical sensor data, the video worker counts frames in a recording, and the offline evaluation scores a fixed chronological period.

## Application boundary

```mermaid
flowchart LR
    User["Browser"] --> UI["React routes"]
    UI --> Client["Typed fetch services"]
    Client --> Proxy["Vite /api proxy"]
    Proxy --> API["FastAPI routes"]
    API --> Replay["Validation replay"]
    API --> Forecast["Forecast service"]
    API --> Plan["Placement service"]
    API --> Lab["Lab worker"]
    API --> Vision["Video registry and worker"]
    Saved["Saved validation assets"] --> UI
    Tiles["OpenFreeMap tiles"] --> Map["MapLibre"]
    UI --> Map
```

[React services](../frontend/src/services/) make relative requests. The [client](../frontend/src/services/api.ts) preserves response status and error detail. [FastAPI](../backend/app/main.py) validates typed inputs, rejects out-of-range or incompatible requests and returns JSON or attachments. The development proxy keeps application calls on the browser's origin. Map tile traffic goes separately to the provider. The UI can still present sensor details without a street backdrop.

At startup [readiness checks](../backend/app/readiness.py) verify the known manifest digest, artifact bytes and canonical catalog. The lifespan builds the replay when required files are usable, loads the stack once when its inputs pass, then prepares placement when the full runtime inventory passes. A service can be unavailable while status and other routes still respond. Repair the reported path and restart to refresh the readiness snapshot.

## Browser state and navigation

```mermaid
flowchart TD
    Session["Tab session storage"] -->|Validate on load| State["Shared workspace"]
    State -->|Save changes| Session
    Plan["Applied placement"] --> State
    Schedule["Replay a Lab run"] --> State
    State -->|Index, ID, horizon and simulation| Views["Overview, forecast and warning pages"]
    Views -->|Change selection or time| State
    State -->|Current history mask| Fetch["Frame and forecast requests"]
    Fetch --> Views
    Browser["Local bookmarks"] <--> Map["Map and inspector"]
    Views --> Map
```

[Workspace state](../frontend/src/hooks/workspace.ts) uses `traffic.workspace.v1` in session storage and a shared in-memory reference. It checks positions, IDs, lengths, schedule bits and the saved job before reuse. Invalid session data falls back to the starting state. A plan preview stays local until applied. A Lab schedule keeps its plan and start index. Restoring a remembered ID cannot bring an evicted job back.

The [research screen](../frontend/src/pages/ResearchAnalytics.tsx) reads the [forecast snapshot](../frontend/src/data/validation.json) and [saved Lab report](../outputs/system_integration/phase5/validation.json). Its preset switch changes the displayed study. Explicit schedule replay transfers a configuration to the workspace. Neither playback nor the camera selector synchronizes those studies with a video.

## Replay and masks

```mermaid
flowchart LR
    A["Validation arrays and scaler"] --> B["ForecastSequences"]
    C["207 ordered sensor IDs"] --> B
    B -->|Window index| D["Twelve rows ending at origin"]
    D --> E["Original mph and genuine masks"]
    P["Placement or schedule"] --> F["Effective visibility"]
    E --> F
    F --> G["Neural inputs"]
    E --> H["Replay frame"]
    P -->|Placement only on API| H
    H --> I["Browser applies schedule to display"]
```

[Replay](../backend/app/replay.py) exposes 3,411 windows. It indexes historical values and masks in canonical order. The [browser verifier](../frontend/src/services/replay.ts) checks metadata, sensor order, five-minute spacing, dimensions and agreement between nulls and observation flags. The frame endpoint masks unselected sites. For failures the client additionally hides affected rows before display. The forecast request sends the effective external schedule to the server, which intersects it with the original observation mask independently.

| Boundary | Representation |
| --- | --- |
| Catalog | 207 ordered string identifiers, index, latitude and longitude. Geographic points passed to MapLibre use longitude first. |
| Browser request | Index plus optional placement, or forecast-only availability of shape `[207]` or `[12,207]` |
| Inference | Batch of `[B,12,207]` speeds in mph and genuine mask, origin vector, ordered IDs and external availability |
| Prediction | `[B,6,207]` mph, severity arrays, `[B,6]` future timestamps and per-origin sensor records |
| HTTP result | 207 nested sensor objects with six speeds each, risk, conditional duration and operational status |

## Forecast execution

```mermaid
flowchart TD
    A["Forecast request"] --> B["Index and packed external mask"]
    B --> C{"Cached response?"}
    C -->|Yes| R["Typed response"]
    C -->|No| L["Serialized FrozenStack call"]
    L --> V{"Usable history anywhere?"}
    V -->|Yes| G["Dropout-trained GRU and attention"]
    V -->|No| H["Historical Average"]
    H --> S["Speed and severity"]
    G --> S
    G --> F["Frozen context and causal features"]
    F --> P["State and onset heads"]
    F --> D["Active state and duration heads"]
    P -->|Sigmoid calibration| K["Displayed risk"]
    P -->|Raw score| W["Warning policy"]
    V -->|No| U["Abstain on risk, duration and alerts"]
    S --> R
    D --> R
    K --> R
    W --> R
    U --> R
```

The [service](../backend/app/forecasting.py) wraps the [handover interface](../examples/member3_forecasting.py). A lock protects temporary PyTorch hooks and the 16-entry least-recently-used response cache. Keys combine replay index and the full packed external history mask. Plans resolving to the same mask can reuse a prediction. The route attaches the requested plan to a copy. Experiment batches use the lock without filling the interactive cache.

Raw and calibrated probability records have different consumers. The duration head reuses the representation and estimates whether Medium **or** High is active. It never takes a High probability as a substitute. Responses check sensor identity, timestamp, horizon and agreement of availability flags. [Schemas](../backend/app/forecast_schemas.py) carry prediction validity, uncertainty and source. Export flattens each origin-level estimate into each horizon row for CSV or preserves the nested JSON structure.

## Placement and failure schedules

```mermaid
flowchart TD
    T["Valid training labels"] --> W["Location importance"]
    G["Sensor coordinates"] --> C["Point candidates"]
    W --> C
    C --> P["Greedy, uniform and seeded random"]
    B["Simulated budget"] --> P
    P --> A["Selected IDs and ordered mask"]
    A --> I["Intact deployment"]
    A --> M["Member 3 failure functions"]
    M --> S["Continuous online schedule"]
    I --> F["Matched validation inference"]
    S --> F
    Y["Unmodified validation truth"] --> E["Group and episode scoring"]
    F --> E
    E --> O["Downloadable report and replayable schedule"]
```

The [placement adapter](../backend/app/placement.py) supplies the original algorithms with equal-price point candidates. The [Lab](../backend/app/robustness.py) compares intact and failed versions over common origins. A schedule for W origins contains W + 11 time rows. Each bit string follows the same 207 IDs. Adjacent forecasts share 11 time rows. Scoring preserves hidden-location truth.

The [Lab queue](../backend/app/robustness_api.py) has one worker, rejects concurrent submissions and retains up to four jobs in memory. A 202 starts polling. Export requires completion. An expired ID needs a fresh run. A failed job is distinct from a successful experiment with no evaluable events.

## Recorded video path

```mermaid
flowchart LR
    R["Registry"] --> API["Vision API"]
    T["Saved feature table"] --> API
    API -->|Clip and ROI| J["Isolated job directory"]
    V["Registered MP4"] --> X["Child Python worker"]
    J --> X
    X --> Y["YOLO11n and ByteTrack"]
    Y --> A["Crossings, motion, occupancy and queues"]
    A --> F["MP4, CSV and JSON"]
    F --> API
    API --> UI["Video player and metrics"]
```

[Video routes](../backend/app/vision_api.py) restrict playback to registered local files and validate decodable frame limits and rectangle dimensions. The [worker](../backend/app/vision_worker.py) loads its dependency overlay in a separate process. The parent tracks progress, errors and saved results. One job runs at a time. Each gets a private `outputs/vision_jobs/<id>/` directory. Completed files remain available across service restarts.

The [camera.v1 contract](../backend/app/vision.py) carries video-relative boundaries, recorded or processed provenance, class counts, pixel measurements and nullable estimates. To supply compatible forecasting data, future research would need verified site IDs, clock alignment, camera calibration, a measured speed conversion and independent validation. There is no edge from this worker to FrozenStack.

## Offline research boundary

```mermaid
flowchart LR
    A["Frozen protocol and model hashes"] --> R["Verified offline runner"]
    D["Authorized historical evaluation inputs"] --> R
    M["Continuous schedules"] --> R
    R --> U["Exact reuse or batched prediction"]
    U --> S["Streaming scoring against common targets"]
    S --> C["Verified checkpoints"]
    C --> O["Published summaries and completion seal"]
    O --> P["Research tables and figures"]
```

This diagram describes the completed research run. The application never offers a held-out split selector. The [release procedure](phase8b_release.md) governs offline authorization and verification. The [published summaries](../reports/final_evaluation/) suffice to audit the figures in [Results](RESULTS.md).
