# Member 3 — Phase 2: Cost-Aware Camera Placement Optimization

> **Simulation Notice:** All results in this phase evaluate geometric segment coverage, bottleneck coverage, and simulated `baseline_traffic_weight` priors on `configs/camera_network_simulated.json`. They do **not** represent real-world road measurements or forecasting model accuracy.

## 1. Optimization Formulation (`src/optimize_camera_placement.py`)

Given candidate camera sites $V$, road segments $E$, per-site lifecycle cost $c_i$ (`installation_cost + cost_horizon_years * annual_maintenance_cost`), coverage quality matrix $q_{i,e} \in [0, 1]$, traffic weight $w_e \in [0, 1]$, and budget $B$:

$$\max_{S \subseteq V} \quad F(S) = \frac{\sum_{e \in E} w_e \max_{i \in S} q_{i,e}}{\sum_{e \in E} w_e} \quad \text{subject to} \quad \sum_{i \in S} c_i \le B$$

This objective (`quality_weighted_coverage`) is monotone submodular and matches the evaluation metric in `CameraNetwork.evaluate_selection()`.

## 2. Implemented Selection Algorithms

1. **`greedy_cost_benefit_selection`**: Iteratively adds the affordable site maximizing marginal objective gain per unit cost ($\Delta F(S \cup \{i\}) / c_i$), safeguarded against the best single affordable site.
2. **`random_selection` / `random_baseline_summary`**: Packs a seeded random permutation of sites under the budget (evaluated across `30` seeds for mean/std reporting).
3. **`high_traffic_selection`**: Ranks sites in descending order of $\sum_e w_e q_{i,e}$ and packs within budget.
4. **`centrality_selection`**: Computes normalized directed `betweenness_centrality` and `degree_centrality` on `network.to_road_graph()`, scores each site by $\sum_e \text{centrality}(e) \cdot q_{i,e}$, and packs within budget.
5. **`uniform_spatial_selection`**: Farthest-point Euclidean spread over candidate `(x, y)` coordinates starting from the affordable site nearest the geometric centroid.
6. **`exhaustive_optimal_selection`**: Exact subset search over all $2^{|V|}$ combinations for small candidate sets ($|V| \le 18$), with deterministic tie-breaking (`quality_weighted_coverage`, `traffic_weighted_coverage`, `coverage_ratio`, `bottleneck_coverage_ratio`, `-total_cost`).

## 3. How to Run

```powershell
# Run Phase 2 optimization and generate CSV/JSON/PNG outputs
python src/optimize_camera_placement.py

# Run all Phase 1 & Phase 2 unit tests
python -m unittest discover -s tests -p "test_*.py" -v
```

## 4. Outputs Generated under `outputs/`

- `outputs/camera_placement_comparison_18000.csv`
- `outputs/camera_placement_random_trials_18000.csv`
- `outputs/camera_placement_budget_sweep.csv`
- `outputs/camera_placement_comparison.png`
- `outputs/camera_placement_budget_sweep.png`
- `outputs/camera_placement_map_18000.png`
- `outputs/camera_placement_summary.json`
