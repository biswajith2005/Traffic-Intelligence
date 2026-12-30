import asyncio
import csv
import io
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from pydantic import ValidationError

from backend.app.main import create_app
from backend.app.robustness import Experiment, ValidationTargets, evaluate, infer, schedule
from backend.app.schemas import PlacementSpec
from src.forecasting.targets import FreeFlow


def experiment(**kwargs):
    values = dict(budget=5200, seeds=[42, 43], start=0, windows=3, scenarios=["fixed50"])
    return Experiment(**(values | kwargs))


@pytest.fixture(scope="module")
def state():
    app = create_app()
    context = app.router.lifespan_context(app)
    asyncio.run(context.__aenter__())
    yield app.state
    asyncio.run(context.__aexit__(None, None, None))


@pytest.mark.parametrize("invalid", [
    {"start": 3409}, {"seeds": [1, 1]}, {"seeds": [42]}, {"budget": -1}, {"split": "test"},
    {"scenarios": ["dropout", "dropout"]}, {"scenarios": ["invalid"]},
    {"windows": 72, "seeds": [1,2,3,4,5], "scenarios": ["single", "important"]},
])
def test_experiment_limits(invalid):
    with pytest.raises(ValidationError):
        experiment(**invalid)


def test_schedule_alignment(state):
    service = state.placement
    spec = experiment(windows=24)
    for algo in ("greedy", "uniform", "random"):
        plan = service.plan(PlacementSpec(algorithm=algo, budget=spec.budget))
        deployed = np.asarray(plan.availability)
        for scenario, count in {"intact":52, "single":51, "multiple":50, "important":51,
                                "fixed25":39, "fixed50":26, "fixed75":13, "fixed100":0,
                                "dropout":None, "intermittent":None}.items():
            online = schedule(service.network, plan, spec, scenario)
            assert online.shape == (35, 207) and not online[:, ~deployed].any()
            assert np.array_equal(online, schedule(service.network, plan, spec, scenario))
            if count is not None:
                assert np.all(online.sum(1) == count) and (online[0] == online).all()
            else:
                assert (online[1:] != online[:-1]).any()
                other = plan.model_copy(update={"spec":plan.spec.model_copy(update={"seed":11})})
                assert not np.array_equal(online, schedule(service.network, other, spec, scenario))
            if scenario == "important":
                highest = max(np.flatnonzero(deployed), key=lambda i:service.catalog.candidates[i].importance)
                assert not online[:, highest].any()
    for budget in (0, 100):
        plan = service.plan(PlacementSpec(algorithm="random", budget=budget))
        assert not schedule(service.network, plan, spec, "multiple").any()


def test_masking_and_batch_reproducibility(state, monkeypatch):
    spec = experiment(windows=10, start=4)
    plan = state.placement.plan(PlacementSpec(algorithm="greedy", budget=5200))
    online = schedule(state.placement.network, plan, spec, "dropout")
    service, data = state.forecasting, state.replay.data
    t = np.arange(15,25)
    fallback, prediction = infer(service, t, online)
    assert fallback == 0
    mph = data.mph.copy()
    mph[4:25][~online | (data.mask[4:25] == 0)] = 999
    mph[25:] = 777
    monkeypatch.setattr(data, "mph", mph)
    rerun = infer(service, t, online)
    for a, b in zip(prediction, rerun[1], strict=True):
        np.testing.assert_array_equal(a, b)
    assert infer(service, np.array([2641]), np.ones((12,207), bool))[0] == 1


def test_synthetic_metrics_and_distinct_episodes():
    mph = np.full((21, 2), 100.)
    mph[13:15, 0] = 25
    mph[11:14, 1] = 60
    data = SimpleNamespace(mph=mph, mask=np.ones_like(mph), starts=range(4))
    truth = ValidationTargets(data, FreeFlow(np.array(["a","b"]), np.array([100.,100.])), experiment())
    decision = np.array([[1,0],[1,0],[1,0]])
    online = np.array([[True,True],[False,True],[False,True]])
    overall, visible, hidden = truth.score(online, truth.speed+1, truth.labels, decision, truth.minutes+2)
    assert overall.mae_mph == overall.rmse_mph == 1
    assert overall.high_recall == overall.warning_recall == 1
    assert overall.warning_precision == pytest.approx(2/3)
    assert overall.false_already_high == overall.false_alarms == 1
    assert overall.episodes == overall.detected == hidden.detected == overall.duplicates == 1
    assert overall.mean_lead_minutes == 10 and visible.episodes == 0
    assert overall.duration_mae_minutes == 2
    data.mask[12,0] = 0
    uncertain = ValidationTargets(data, FreeFlow(np.array(["a","b"]), np.array([100.,100.])), experiment())
    assert uncertain.score(online, truth.speed, truth.labels, decision, truth.minutes)[0].episodes == 0


def test_experiment_preserves_targets_and_outage(state):
    spec = experiment(start=3409, windows=2, scenarios=["fixed100","intermittent"])
    result = evaluate(spec, state.placement, state.forecasting)
    assert result == evaluate(spec, state.placement, state.forecasting)
    assert result.last_origin == state.replay.metadata.last_origin
    target = result.runs[0].scores[0]
    for run in result.runs:
        overall, visible, hidden = run.scores
        for field in ("sensor_origins", "speed_targets", "high_targets", "known_outcomes",
                      "positive_events", "episodes", "completed", "censored"):
            assert getattr(overall, field) == getattr(target, field)
            assert getattr(visible, field) + getattr(hidden, field) == getattr(target, field)
        if run.scenario == "fixed100":
            assert run.fallback_windows == spec.windows and overall.speed_coverage == 1
            assert visible.speed_targets == 0 and visible.mae_mph is None
            assert overall.warning_predictions == overall.duration_predictions == overall.hits == 0
            assert overall.warning_precision is None and overall.duration_mae_minutes is None


def test_job_api_and_downloads():
    async def run():
        app = create_app()
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as client:
                path = "/api/robustness/jobs"
                body = experiment(windows=2).model_dump()
                assert (await client.post(path, json=body | {"start":3410})).status_code == 422
                response = await client.post(path, json=body)
                assert response.status_code == 202
                url = path + "/" + response.json()["id"]
                assert (await client.post(path, json=body)).status_code == 409
                for _ in range(600):
                    job = (await client.get(url)).json()
                    if job["state"] != "running":
                        break
                    await asyncio.sleep(.1)
                assert job["state"] == "completed" and job["completed"] == job["total"] == 12
                report = (await client.get(url + "/export/json")).json()
                assert report == job["report"] and len(report["sensor_ids"]) == 207
                rows = list(csv.DictReader(io.StringIO((await client.get(url + "/export/csv")).text)))
                assert len(rows) == 36 and rows[0]["mae_mph"] == str(report["runs"][0]["scores"][0]["mae_mph"])
                assert (await client.get(path + "/expired")).status_code == 404
    asyncio.run(run())
