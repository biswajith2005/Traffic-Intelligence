# Traffic Intelligence · Phase 2

Run `npm.cmd ci --include=optional` in frontend on a fresh checkout. Start `npm.cmd run dev` and visit http://localhost:5173/design-system. With that server running on 5173 and Google Chrome installed, run `node capture.mjs` in another terminal. The checks replace the six PNGs under screenshots. Run `npm.cmd run build` for TypeScript and production compilation. The gallery is lazy and development-only.

## Component index

Use named imports from src/components/ui. The exported TypeScript props are authoritative. All interactive selections are controlled by the caller. Use genuine measurements or explicitly labelled fixtures. Never infer observation status from the presence of a number.

| Module | Component | Props and behaviour |
| --- | --- | --- |
| Controls | Button | Native button props plus primary and magnetic. Opt in only on noncritical actions. |
| Controls | IconButton | Native button props plus required accessible label and icon children. |
| Controls | Toggle | label, boolean value, onChange, optional disabled. Native keyboard button with switch semantics. |
| Controls | SegmentedControl | label, string options, value, onChange, optional disabled. Arrow keys change the native radio selection. |
| Controls | Slider | label, min, max, numeric value, onChange, optional disabled. |
| Controls | BookmarkButton | label, boolean value, onChange, optional disabled. Parent owns persistence. |
| Controls | DecorativeTile | children. Mouse-only tilt for demonstration surfaces. Keep away from charts, maps and warnings. |
| Display | Panel | Section attributes, className and children. |
| Display | SectionHeader | title, optional note and action children. |
| Display | MetricCard | label, value and optional unit. Supply an em dash for an unavailable measurement. |
| Display | StatusBadge | children. Use for interface state. |
| Display | DataProvenanceBadge | mode accepts observed, estimated, historical replay, simulated, unavailable or placeholder. Historical replay cannot establish live status. |
| Display | SeverityIndicator | level accepts Low, Medium or Severe. Use unavailable provenance for unknown severity. |
| Display | DataTable | caption, rows, rowKey function and columns with label and cell(row). Include units in the heading or cell. |
| Feedback | ProgressButton | label, state (idle, working, success, failure), onStart and optional percent. Omit percent for unknown progress. |
| Feedback | HoldToConfirm | label, onConfirm and optional duration in milliseconds (1200 default). Release early, move away or press Escape to cancel. Keyboard activation twice confirms. |
| Feedback | Skeleton | loading and children. Keep the final layout mounted with empty fields to reserve space. |
| Overlays | Tooltip | text and one focusable child accepting aria-describedby. Give the trigger its own accessible name. |
| Overlays | DropdownMenu | label and items with label and action. Arrows, Home, End, Enter and Escape operate the menu. |
| Overlays | SearchField | optional label and items with label and action. Local substring search, Enter for first result and Escape to dismiss. |
| States | EmptyState | message and optional title. |
| States | ErrorState | message and optional retry function. |
| States | LoadingState | optional message. |

## Integration notes

Brand text and groups live in src/data/navigation.ts. The mark lives in AppShell and public/mark.svg. Theme variables live in src/styles/theme.css. The bundled Latin fonts ship with their original licenses. The desktop preference uses localStorage key traffic.sidebar.compact. Channel selection, simulation state and monitoring bookmarks have no backend persistence here.

Keep separate provenance for independent data sources. Never imply that camera clips and METR-LA observations are synchronized. All sample controls affect only component state. The forecast horizon is a control setting. The gallery contains no model output, live status or price data.
## Overview preview

Overview displays a static validation snapshot. The network uses MapLibre with OpenFreeMap Positron. The sensor directory includes every sensor ID, including overlapping sites. Bookmarks persist in browser storage when available. See [Geographic workspace](NETWORK_MAP.md) for the integration and provider requirements.

The bundled src/data/validation.json is a read-only extract of these existing files. The application needs no filesystem access at runtime. The geographic background requires a network connection.

- data/metr_la/graph_sensor_locations.csv supplies ordered IDs and coordinates.
- outputs/forecasting/gru_attention_dropout/availability.csv supplies the five sensor visibility columns for seed 42.
- In the same report directory, task8_comparison.csv supplies aggregate values and horizons.csv supplies the six speed error points per curve. Both use seed 42 and the all-location group.

The 25% hidden scenario is the initial demonstration setting. The dial uses the exact share of selected locations. The outage labels are nominal. A visible input can still have a missing reading. This preview does not assess camera placement or run any forecasting model.

The summary always covers all horizons for dropout-trained attention with historical fallback. The chart selector changes only the error metric in the chart and its model comparison. Select a time to inspect a particular horizon. Model rows toggle series visibility. Reset restores all curves and the aggregated comparison. These are development results from a single mask per coverage level.
