import asyncio
import csv
import io
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter, sleep

import httpx
import numpy as np
import pandas as pd

from backend.app import forecasting
from backend.app.forecast_schemas import ForecastRequest
from backend.app.main import create_app
from examples.member3_forecasting import FrozenStack


def run(test, app=None):
    async def exercise():
        api = app or create_app()
        async with api.router.lifespan_context(api):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api),
                                         base_url="http://local/api/") as client:
                await test(client, api.state.forecasting)

    asyncio.run(exercise())


def compare_records(sensor, direct, i):
    for name, key in (("probability", "calibrated"), ("duration", "duration"),
                      ("warning", "raw_warning")):
        row = direct[name].iloc[i]
        assert row.sensor_id == sensor["sensor_id"]
        assert row.availability == sensor["availability"]
        for field, value in row.drop(["sensor_id", "origin", "availability"]).items():
            expected = None if pd.isna(value) else value
            if isinstance(expected, pd.Timestamp):
                expected = expected.isoformat()
            assert sensor[key][field] == expected, (i, name, field)


def test_direct_stack_api_parity_and_exports():
    async def exercise(client, service):
        direct_stack = FrozenStack()
        data = service.replay.data
        for index, enabled in ((0, np.ones(207, bool)), (2500, np.arange(207) % 2 == 0),
                               (2630, np.ones(207, bool)), (3410, np.zeros(207, bool))):
            body = {"window_index": index, "availability": enabled.tolist()}
            res = await client.post("forecast", json=body)
            assert res.status_code == 200
            result = res.json()
            history = slice(index, index + 12)
            origin = data.times[index + 11]
            direct = direct_stack.predict(data.mph[None, history], data.mask[None, history],
                                          data.sensor_ids, np.array([origin]), enabled)
            assert np.datetime64(result["origin"]) == origin
            assert result["warning_cutoff"] == .119
            assert result["fallback"] == direct["fallback"][0] == (index in (2630, 3410))
            assert [s["sensor_id"] for s in result["sensors"]] == data.sensor_ids.tolist()
            labels = direct["severity"].names[0]
            for i, sensor in enumerate(result["sensors"]):
                compare_records(sensor, direct, i)
                seen = enabled[i] and data.mask[index + 11, i]
                assert sensor["observed_mph"] == (data.mph[index + 11, i] if seen else None)
                for h, speed in enumerate(sensor["speeds"]):
                    assert speed["horizon_minutes"] == (h + 1) * 5
                    assert np.datetime64(speed["timestamp"]) == direct["times"][0, h]
                    assert speed["mph"] == direct["mph"][0, h, i]
                    assert speed["severity"] == labels[h, i]
                    assert speed["severity_code"] == direct["severity"].labels[0, h, i]
                    assert speed["speed_ratio"] == direct["severity"].ratios[0, h, i]
                warning = sensor["raw_warning"]
                if warning["threshold"] is not None:
                    assert (warning["warning_score"] >= .119) == (warning["warning_status"] == "early_warning")
                if result["fallback"]:
                    assert result["speed_source"] == "historical_average"
                    assert warning["warning_status"] == "insufficient_data"
                    assert sensor["duration"]["conditional_minutes"] is None
                    assert sensor["calibrated"]["joint_onset_probability"] is None
            if result["fallback"]:
                expected = direct_stack.speed.fallback.predict(direct["times"], data.sensor_ids)
                np.testing.assert_array_equal(direct["mph"], expected)
            export = await client.post("forecast/export/json", json=body)
            assert export.json() == result
            assert export.headers["content-disposition"].endswith(f'{index}.json"')
            export = await client.post("forecast/export/csv", json=body)
            assert export.headers["content-type"].startswith("text/csv")
            rows = list(csv.DictReader(io.StringIO(export.text)))
            assert len(rows) == 1242
            for n, row in enumerate(rows):
                sensor = result["sensors"][n // 6]
                assert row["origin"] == result["origin"] and row["sensor_id"] == sensor["sensor_id"]
                assert float(row["mph"]) == sensor["speeds"][n % 6]["mph"]
                for group in ("raw_warning", "duration", "calibrated"):
                    for key, value in sensor[group].items():
                        assert row[group + "_" + key] == ("" if value is None else str(value))

    run(exercise)


def test_masks_no_history_or_future_leakage(monkeypatch):
    async def exercise(client, service):
        data = service.replay.data
        enabled = np.ones((12, 207), bool)
        enabled[:, ::2] = False
        enabled[6:, 1] = False
        body = {"window_index": 0, "availability": enabled.tolist()}
        first = (await client.post("forecast", json=body)).json()
        assert first["sensors"][0]["availability"] == "hidden"
        assert first["sensors"][0]["raw_warning"]["source"] == "joint"
        assert not first["sensors"][0]["observed_mph"]
        changed = data.mph.copy()
        changed[:12][~enabled | (data.mask[:12] == 0)] = 9999
        changed[12:] = 8888
        monkeypatch.setattr(data, "mph", changed)
        service._cache.clear()
        assert (await client.post("forecast", json=body)).json() == first
        for invalid in [{"window_index": 3411}, {"window_index": 0, "split": "other"},
                        {"window_index": 0, "availability": [1] * 207},
                        {"window_index": 0, "availability": [True] * 206}]:
            assert (await client.post("forecast", json=invalid)).status_code == 422

    run(exercise)


def test_serial_cache_and_latency(monkeypatch):
    async def exercise(client, service):
        active = calls = 0
        predict = service.stack.predict

        def counted(*args):
            nonlocal active, calls
            assert active == 0
            active += 1
            calls += 1
            sleep(.005)
            try:
                return predict(*args)
            finally:
                active -= 1

        with monkeypatch.context() as patch:
            patch.setattr(forecasting, "FORECAST_CACHE_SIZE", 2)
            patch.setattr(service.stack, "predict", counted)
            first = ForecastRequest(window_index=0)
            hidden = ForecastRequest(window_index=0, availability=[False] * 207)
            with ThreadPoolExecutor(4) as pool:
                results = list(pool.map(service.predict, [first, hidden, first, hidden]))
            assert [r.fallback for r in results] == [False, True, False, True]
            assert calls == 2 and results[0] is results[2]
            service.predict(first)
            service.predict(ForecastRequest(window_index=1))
            assert len(service._cache) == 2
            service.predict(hidden)
            assert calls == 4
        for label, indices in (("uncached", range(10, 30)), ("cached", [29] * 20)):
            elapsed = []
            for index in indices:
                start = perf_counter()
                response = await client.post("forecast", json={"window_index": index})
                elapsed.append((perf_counter() - start) * 1000)
                assert response.status_code == 200
            print(label, "ASGI ms p50/p95", np.percentile(elapsed, [50, 95]).round(2))
        assert len(service._cache) == forecasting.FORECAST_CACHE_SIZE

    run(exercise)


def test_forecasting_unavailable(tmp_path):
    async def exercise(client, service):
        assert service is None
        for path in ("forecast", "forecast/export/csv"):
            assert (await client.post(path, json={"window_index": 0})).status_code == 503

    run(exercise, create_app(tmp_path))
