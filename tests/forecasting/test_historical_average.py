from types import SimpleNamespace

import numpy as np
import pytest

from src.forecasting.config import WindowConfig
from src.forecasting.historical_average import HistoricalAverage, persistence


def training(directory):
    times = np.array(["2024-01-01T00:00", "2024-01-01T00:05", "2024-01-02T00:00",
                      "2024-01-08T00:00", "2024-01-15T00:00"], dtype="datetime64[m]")
    np.savez(directory / "train.npz", timestamps=times, sensor_ids=["52", "03"],
             inputs=[[10., 0], [60, 20], [40, 20], [30, 20], [999, 20]],
             mask=[[1, 0], [1, 1], [1, 1], [1, 1], [0, 0]])
    return HistoricalAverage().fit(directory)


def test_calendar_and_fallbacks(tmp_path):
    model = training(tmp_path)
    times = np.array(["2024-01-22T00:00", "2024-01-23T00:00", "2024-01-24T00:00",
                      "2024-01-22T00:05", "2024-01-22T00:10"], dtype="datetime64[m]")
    pred, levels = model.predict(times, ["52", "03"], return_levels=True)
    np.testing.assert_allclose(pred[:, 0], [20, 40, 80/3, 60, 35])
    assert levels[:, 0].tolist() == [0, 0, 1, 0, 2]
    strict = HistoricalAverage(4).fit(tmp_path)
    pred, levels = strict.predict(times, return_levels=True)
    assert levels[0].tolist() == [2, 3]
    np.testing.assert_allclose(pred[0], [35, 200/7])
    with pytest.raises(ValueError, match="order"):
        model.predict(times, ["03", "52"])
    with pytest.raises(ValueError, match="grid"):
        model.predict(times + np.timedelta64(1, "m"))


def test_train_only_reload_and_batch(tmp_path):
    model = training(tmp_path)
    for name in ("validation", "test"):
        np.savez(tmp_path / f"{name}.npz", inputs=[[10000., 99999.]])
    path = tmp_path / "model.npz"
    HistoricalAverage().fit(tmp_path).save(path)
    restored = HistoricalAverage.load(path)
    np.testing.assert_array_equal(model.table, restored.table)
    np.testing.assert_array_equal(model.level, restored.level)
    times = np.datetime64("2024-01-21T23:55") + np.arange(12).reshape(2, 6) * np.timedelta64(5, "m")
    pred = restored.predict(times)
    assert pred.shape == (2, 6, 2)
    assert pred[0, 1, 0] == 20 and pred[0, 2, 0] == 60
    np.testing.assert_array_equal(pred[1], model.predict(times[1]))


def test_persistence_visibility_and_causality(tmp_path):
    model = training(tmp_path)
    data = SimpleNamespace(sensor_ids=model.sensor_ids, times=np.arange(6), starts=range(2),
                           config=WindowConfig(history=3, horizon=2),
                           mph=np.array([[9, 11], [12, 22], [12, 33], [10, 44], [99, 55], [99, 66]]),
                           mask=np.array([[1, 1], [1, 1], [0, 1], [1, 1], [1, 1], [1, 1]]))
    available = np.ones_like(data.mask)
    available[1, 0] = 0
    available[:, 1] = 0
    pred = persistence(data, model, available)
    np.testing.assert_array_equal(pred, [[[9, 20], [9, 20]], [[10, 20], [10, 20]]])
    data.mph[1:3, 0] = 888
    data.mph[3:] = 999
    np.testing.assert_array_equal(pred[0], persistence(data, model, available)[0])
    np.testing.assert_array_equal(persistence(data, model, [False, False])[:, 0], [[35, 20], [35, 20]])
    assert persistence(data, model, available)[1, 0, 0] == 999
