# Geographic network workspace

## Run and verify

From the frontend directory run `npm.cmd ci --include=optional` after restoring a clean checkout, then `npm.cmd run dev`. Open http://localhost:5173/ in a modern WebGL 2 browser. No credentials or backend are needed. Run these checks in another terminal with Chrome installed.

```powershell
npm.cmd run build
node capture.mjs
node verify-network.mjs
```

The geographic checks compare the packaged coordinates and masks with the repository's graph_sensor_locations.csv and gru_attention_dropout/availability.csv. Keep those files at their original paths for verification. They are unnecessary at runtime. The script exercises the local UI against the public basemap and separately supplies an invalid vector tile via Playwright interception. Screenshots go to screenshots/. Use `node verify-network.mjs --mobile-only` to repeat just the touch and failure checks.

## Data and interactions

- The snapshot has 207 unique METR-LA IDs in metadata order. Longitude ranges from −118.53680 to −118.18290 and latitude from 34.04301 to 34.22164. MapLibre projects geographic [longitude, latitude] pairs with its Mercator camera. Sites represent traffic sensors and simulated camera candidates. No camera installation, connection between roads, synchronized video, current speed or individual forecast is inferred.
- Seed 42 configured masks are exactly the five visible_42_* columns from the saved validation experiment. The nominal 0%, 25%, 50%, 75% and 100% outage presets enable 207, 155, 103, 52 and 0 inputs. A location can be enabled and still lack an observation. Changing a preset only switches stored masks and aggregate results. Layer filters change the display only. They never change target masks, model inputs or the performance snapshot.
- Blue dots denote enabled inputs. Hollow circles indicate simulated unavailable inputs. Numbered clusters count sites and their blue arc represents the enabled fraction. The selection ring marks the inspected site, and a bookmark marks a saved site or a group containing one. Clusters are screen-space groups. Their centroids are display anchors only. Click to zoom and then choose an ID for very close sites. A nearby list opens for unresolved clusters at zoom 16 or above.
- Search exposes all locations regardless of filters. Enter selects the first matching ID. Tab reaches the controls and the directory buttons. On the map canvas, arrow keys pan and plus/minus zoom. Fit returns to the network extent. Reset also clears map filters. Fullscreen fills the browser viewport. Escape dismisses an open panel first and then exits fullscreen. Bookmarks use the localStorage key traffic.metr-la.bookmarks and remain in memory if browser storage is blocked.
- NetworkMap takes a Site[] from its host. SensorMap adapts the validation snapshot. Another workspace can supply the same site contract. Keep ID, latitude and longitude stable. Only pass optional congestion or placement when the corresponding upstream data exists and has been aligned by ID and, where relevant, time. The current snapshot has no such data. The inspector intentionally marks readings and forecasts unavailable. The layer menu documents the disconnected sources.
- The renderer loads once per mount. Switching presets, bookmarks, the inspector or filters updates projected markers without replacing the map. The map requires WebGL 2. Failed style or tile loads and a 45-second initial timeout switch to a neutral, coordinate-only background. Retry reinitializes the renderer. Without WebGL, use the sensor directory. No offline basemap is bundled.

## Licensing and network requirements

[MapLibre GL JS](https://github.com/maplibre/maplibre-gl-js) 5.16.0 is a BSD-3-Clause dependency. Its license is copied to public/MapLibre-LICENSE.txt. The JS renderer is dynamically imported.

The public [OpenFreeMap](https://openfreemap.org/) Positron style is served over HTTPS from tiles.openfreemap.org along with the TileJSON, vector tiles, sprites and glyphs. Attribution is always visible inside the viewport, including fullscreen. Retain links to [OpenFreeMap](https://openfreemap.org/), [© OpenMapTiles](https://openmaptiles.org/) and [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) in the map and exported views. OSM data is under ODbL. The local rendering lightly desaturates Positron and skips route shields where the route length is missing.

[OpenFreeMap terms](https://openfreemap.org/tos/) and [provider guidance](https://openfreemap.org/quick_start/) apply. The public service currently needs no key, signup or payment for ordinary interactive use. There is no guaranteed uptime or contractual capacity. The integrator must meet the provider's age and authorization requirements. Do not scrape, disrupt the service or assume future availability. The browser sends normal requests for visible map areas, including a referrer. Sensor IDs, bookmarks and validation results are never sent as API payloads. No bulk collection or offline download is implemented. Separate offline use has explicit provider limits on tile count, bytes, parallel requests and identification. Recheck terms before changing usage or deploying at scale.