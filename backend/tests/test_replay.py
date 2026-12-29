import asyncio
from datetime import datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pytest

from backend.app.config import ROOT, SCALER, VALIDATION
from backend.app.main import create_app
from backend.app.readiness import inspect_artifacts
from backend.app.replay import Replay


def test_history_alignment_every_window(monkeypatch):
    loaded = []
    load = np.load

    def validation_only(path, **kwargs):
        assert Path(path) in (ROOT / SCALER, ROOT / VALIDATION)
        loaded.append(Path(path))
        return load(path, **kwargs)

    monkeypatch.setattr(np, "load", validation_only)
    _, catalog = inspect_artifacts(ROOT)
    engine = Replay(ROOT, catalog)
    assert loaded == [ROOT / SCALER, ROOT / VALIDATION]
    assert engine.metadata.window_count == 3411
    assert engine.metadata.sensor_ids == [sensor.sensor_id for sensor in catalog.sensors]
    start = datetime(2012, 5, 23, 7, 10)
    step = timedelta(minutes=5)
    data = engine.data
    expected = np.where(data.mask, data.mph, None).tolist()
    mask = data.mask.astype(bool).tolist()
    for i in range(3411):
        frame = engine.frame(i)
        assert frame.window_index == i
        assert frame.sensor_ids == engine.metadata.sensor_ids
        assert frame.timestamps == [start + step * j for j in range(i, i + 12)]
        assert frame.origin == frame.timestamps[-1]
        assert frame.observation_mask == mask[i:i + 12]
        assert frame.speeds_mph == expected[i:i + 12]


def test_no_imputation_or_future_leakage(monkeypatch):
    _, catalog = inspect_artifacts(ROOT)
    engine = Replay(ROOT, catalog)
    original = engine.frame(0)
    speeds = engine.data.mph.copy()
    speeds[12:] += 500
    speeds[engine.data.mask == 0] = 999
    monkeypatch.setattr(engine.data, "mph", speeds)
    assert engine.frame(0) == original
    assert sum(original.observation_mask[-1]) == 202
    assert original.speeds_mph[-1].count(None) == 5
    with pytest.raises(IndexError):
        engine.frame(-1)


def test_api_contract():
    async def run():
        app = create_app()
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                         base_url="http://local/api/") as client:
                metadata = (await client.get("replay/metadata")).json()
                assert metadata["first_origin"] == "2012-05-23T08:05:00"
                assert metadata["last_origin"] == "2012-06-04T04:15:00"
                assert metadata["split"] == "validation"
                assert metadata["sensor_ids"] == [
                    s["sensor_id"] for s in (await client.get("sensors")).json()["sensors"]]
                for i in (3410, 0, 2630):
                    result = await client.post("replay/frame", json={"window_index": i})
                    assert result.status_code == 200
                    frame = result.json()
                    assert set(frame) == {"window_index", "timestamps", "origin", "sensor_ids",
                                          "speeds_mph", "observation_mask"}
                    assert frame["sensor_ids"] == metadata["sensor_ids"]
                    assert frame["timestamps"][-1] == frame["origin"]
                    assert frame["window_index"] == i
                    if i == 2630:
                        assert frame["observation_mask"] == [[False] * 207] * 12
                        assert frame["speeds_mph"] == [[None] * 207] * 12
                invalid = [{"window_index": value} for value in (-1, 3411, "0", True, 1.2, None)]
                for body in [*invalid, {}, {"window_index": 0, "split": "other"}]:
                    assert (await client.post("replay/frame", json=body)).status_code == 422

    asyncio.run(run())


def test_unavailable_replay(tmp_path):
    async def run():
        app = create_app(tmp_path)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                         base_url="http://local/api/") as client:
                assert (await client.get("system")).json()["mode"] == "metadata_only"
                assert (await client.get("replay/metadata")).status_code == 503
                assert (await client.post("replay/frame", json={"window_index": 0})).status_code == 503

    asyncio.run(run())
