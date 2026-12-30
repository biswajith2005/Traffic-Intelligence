import asyncio
import csv
import io

import httpx
import numpy as np
import pytest

from backend.app import placement
from backend.app.config import ROOT, TRAIN
from backend.app.main import create_app
from backend.app.readiness import inspect_artifacts
from backend.app.schemas import PlacementSpec


@pytest.fixture(scope="module")
def service():
    _, catalog = inspect_artifacts(ROOT)
    return placement.PlacementService(ROOT, catalog)


def test_training_weights_and_canonical_mapping(service, monkeypatch):
    _, catalog = inspect_artifacts(ROOT)
    directory = (ROOT / TRAIN).parent
    speeds, mask = placement.load_split("train", directory)
    flow = placement.FreeFlow.load(directory / "free_flow.npz")
    assert speeds.shape == mask.shape == (23990, 207)
    for sensor, site in zip(catalog.sensors, service.catalog.candidates, strict=True):
        assert sensor.model_dump() == site.model_dump(include=set(sensor.model_fields_set))
        i = site.index
        observed = speeds.iloc[:, i][mask.iloc[:, i] == 1].to_numpy()
        ratio = observed / flow.mph[i]
        assert site.training_observations == len(observed)
        assert site.importance == pytest.approx(((ratio < .75).mean() + (ratio < .50).mean()) / 2)
    def modified(split, path):
        assert split == "train" and path == directory
        return speeds.where(mask == 1, 1), mask
    monkeypatch.setattr(placement, "load_split", modified)
    assert placement.training_candidates(ROOT, catalog) == service.catalog
    catalog.sensors.reverse()
    with pytest.raises(ValueError, match="Misaligned"):
        placement.training_candidates(ROOT, catalog)


@pytest.mark.parametrize("algorithm,method", [
    ("greedy", placement.greedy_cost_benefit_selection),
    ("uniform", placement.uniform_spatial_selection),
    ("random", placement.random_selection),
])
def test_same_budget_and_member3_parity(service, algorithm, method):
    ids = service.network.site_ids
    for budget in (0, 1, 99, 100, 5275, 20699, 20700, 25000):
        spec = PlacementSpec(algorithm=algorithm, budget=budget)
        plan = service.plan(spec)
        assert plan == service.plan(spec)
        assert plan.selected_ids == [sid for sid, chosen in zip(ids, plan.availability) if chosen]
        count = min(207, budget // 100)
        assert len(plan.selected_ids) == count
        for row in plan.comparison:
            assert row.count == count and row.coverage == count / 207
            assert row.total == row.installation + row.maintenance == count * 100 <= budget
            assert row.remaining == budget - row.total
            if count in (0, 207):
                assert row.weighted_coverage == row.coverage
        if budget == 5275:
            direct = method(service.network, budget)
            assert set(plan.selected_ids) == set(direct.selected_sites)
            if algorithm == "random":
                assert plan.selected_ids != service.plan(PlacementSpec(algorithm=algorithm, budget=budget, seed=11)).selected_ids


def test_placement_api_replay_forecast_and_export(monkeypatch):
    async def exercise(client, state):
        candidates = (await client.get("placement/candidates")).json()
        sensors = (await client.get("sensors")).json()["sensors"]
        assert len(candidates["candidates"]) == 207
        assert all(site.items() <= candidate.items()
                   for site, candidate in zip(sensors, candidates["candidates"], strict=True))
        spec = dict(algorithm="greedy", budget=5200, seed=42)
        for invalid in (dict(budget=-1), dict(budget=True), dict(budget=1.5), dict(seed=-1),
                        dict(algorithm="unknown"), dict(importance=[1])):
            assert (await client.post("placement/optimize", json=spec | invalid)).status_code == 422
        body = dict(window_index=0, placement=spec)
        result = (await client.post("placement/optimize", json=spec)).json()
        print("Placement comparison", result["comparison"])
        enabled = np.array(result["availability"])
        original = (await client.post("replay/frame", json=dict(window_index=0))).json()
        frame = (await client.post("replay/frame", json=body)).json()
        assert frame["sensor_ids"] == [s["sensor_id"] for s in sensors]
        np.testing.assert_array_equal(frame["observation_mask"], np.array(original["observation_mask"]) & enabled)
        assert np.array_equal(frame["speeds_mph"], np.where(enabled, original["speeds_mph"], None))
        assert (await client.post("forecast", json=body | dict(availability=enabled.tolist()))).status_code == 422
        prediction = (await client.post("forecast", json=body)).json()
        rows = prediction["sensors"]
        assert prediction["placement"] == spec and not prediction["fallback"]
        assert [s["sensor_id"] for s in rows] == frame["sensor_ids"]
        assert [s["availability"] != "hidden" for s in rows] == enabled.tolist()
        assert [s["observed_mph"] for s in rows] == frame["speeds_mph"][-1]
        print("Origin", frame["origin"], "observed", sum(frame["observation_mask"][-1]),
              "warnings", sum(s["raw_warning"]["warning_status"] == "early_warning" for s in rows))
        for kind in ("csv", "json"):
            response = await client.post("forecast/export/" + kind, json=body)
            if kind == "json":
                assert response.json() == prediction
            else:
                exported = list(csv.DictReader(io.StringIO(response.text)))
                assert len(exported) == 1242
                assert all(r["placement_algorithm"] == "greedy" and r["placement_budget"] == "5200"
                           and r["placement_seed"] == "42" for r in exported)
        direct = (await client.post("forecast", json=dict(window_index=0, availability=enabled.tolist()))).json()
        assert direct["placement"] is None and direct | dict(placement=spec) == prediction
        for budget in (0, 20700):
            response = (await client.post("forecast", json=dict(window_index=0, placement=spec | dict(budget=budget)))).json()
            assert response["fallback"] == (budget == 0)
            if not budget:
                assert all(s["raw_warning"]["warning_status"] == "insufficient_data" for s in response["sensors"])
            else:
                full = (await client.post("forecast", json=dict(window_index=0))).json()
                assert full["sensors"] == response["sensors"]
        changed = state.replay.data.mph.copy()
        changed[:12, ~enabled] = 987
        monkeypatch.setattr(state.replay.data, "mph", changed)
        state.forecasting._cache.clear()
        assert (await client.post("forecast", json=body)).json() == prediction
        assert (await client.post("replay/frame", json=body)).json() == frame
        state.placement = None
        for path in ("forecast", "replay/frame"):
            assert (await client.post(path, json=body)).status_code == 503

    async def run():
        app = create_app()
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                         base_url="http://local/api/") as client:
                await exercise(client, app.state)
    asyncio.run(run())
