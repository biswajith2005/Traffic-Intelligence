"""One simulated site per METR-LA sensor, independent of the corridor experiment."""
import sys
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from src import camera_network
from src.forecasting.preprocess import load_split
from src.forecasting.targets import FreeFlow, severity_labels

from .config import TRAIN
from .schemas import Candidate, Candidates, PlacementMetrics, PlacementPlan, PlacementSpec, SensorCatalog

# The original CLI imports its sibling by its top-level name.
previous = sys.modules.get("camera_network")
sys.modules.setdefault("camera_network", camera_network)
try:
    from src import camera_failure_simulation as failures
    from src.optimize_camera_placement import (
        greedy_cost_benefit_selection, random_selection, uniform_spatial_selection,
    )
finally:
    if previous is None:
        del sys.modules["camera_network"]

INSTALLATION = 80
MAINTENANCE = 20
PRICE = INSTALLATION + MAINTENANCE


def training_candidates(root: Path, catalog: SensorCatalog) -> Candidates:
    directory = (root / TRAIN).parent
    flow = FreeFlow.load(directory / "free_flow.npz")
    speeds, mask = load_split("train", directory)
    ids = [s.sensor_id for s in catalog.sensors]
    if (speeds.columns.tolist() != ids or flow.sensor_ids.tolist() != ids
            or not speeds.columns.equals(mask.columns) or not speeds.index.equals(mask.index)):
        raise ValueError("Misaligned training inputs")
    labels = severity_labels(speeds.to_numpy(), mask.to_numpy(), flow)
    counts = (labels >= 0).sum(axis=0)
    if not counts.all():
        raise ValueError("Missing training history")
    weights = ((labels == 1).sum(axis=0) + 2 * (labels == 2).sum(axis=0)) / (2 * counts)
    return Candidates(installation=INSTALLATION, maintenance=MAINTENANCE, candidates=[
        Candidate(**s.model_dump(), training_observations=counts[i], importance=weights[i])
        for i, s in enumerate(catalog.sensors)
    ])


class Point(NamedTuple):
    x: float
    y: float
    baseline_traffic_weight: float


class PointNetwork:
    """Member 3 selection protocol with identity coverage and local distances in km."""

    def __init__(self, points):
        self.sites = self.segments = dict(points)
        self.site_ids = self.segment_ids = list(self.sites)
        self.total_weight = sum(p.baseline_traffic_weight for p in self.sites.values())

    def site_cost(self, sid):
        return PRICE

    def coverage_matrix(self, binary=False):
        return pd.DataFrame(np.eye(len(self.sites)), index=self.site_ids, columns=self.segment_ids)

    def evaluate_selection(self, selected, budget):
        weight = sum(self.sites[sid].baseline_traffic_weight for sid in selected)
        count = len(selected)
        return dict(count=count, installation=count * INSTALLATION, maintenance=count * MAINTENANCE,
                    total=count * PRICE, remaining=budget - count * PRICE,
                    coverage=count / len(self.sites), weighted_coverage=weight / self.total_weight)


@lru_cache(maxsize=1)
def rankings(points):
    network = PointNetwork(points)
    budget = PRICE * len(points)
    greedy = greedy_cost_benefit_selection(network, budget).selected_sites
    uniform = uniform_spatial_selection(network, budget).selected_sites
    if any(sorted(order) != sorted(network.site_ids) for order in (greedy, uniform)):
        raise ValueError("Incomplete site ranking")
    return greedy, uniform


class PlacementService:
    def __init__(self, root: Path, catalog: SensorCatalog):
        self.catalog = training_candidates(root, catalog)
        sites = self.catalog.candidates
        lat, lon = np.radians([(s.latitude, s.longitude) for s in sites]).T
        x = 6371 * (lon - lon.mean()) * np.cos(lat.mean())
        y = 6371 * (lat - lat.mean())
        points = tuple((s.sensor_id, Point(x[i], y[i], s.importance)) for i, s in enumerate(sites))
        self.network = PointNetwork(points)
        self.greedy, self.uniform = rankings(points)

    def plan(self, spec: PlacementSpec) -> PlacementPlan:
        # Equal costs and disjoint coverage make every affordable solution a prefix.
        count = spec.budget // PRICE
        random = random_selection(self.network, len(self.network.sites) * PRICE, spec.seed)
        orders = dict(greedy=self.greedy, uniform=self.uniform, random=random.selected_sites)
        comparison = []
        selections = {}
        for algorithm, order in orders.items():
            chosen = set(order[:count])
            ids = [sid for sid in self.network.site_ids if sid in chosen]
            selections[algorithm] = ids
            metrics = self.network.evaluate_selection(ids, spec.budget)
            comparison.append(PlacementMetrics(algorithm=algorithm, **metrics))
        selected = selections[spec.algorithm]
        enabled = set(selected)
        return PlacementPlan(spec=spec, selected_ids=selected, comparison=comparison,
                             availability=[sid in enabled for sid in self.network.site_ids])
