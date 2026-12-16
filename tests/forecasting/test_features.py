from types import SimpleNamespace

import numpy as np
import pytest

from src.forecasting.config import WindowConfig
from src.forecasting.features import FEATURES, FeatureBuilder


@pytest.fixture
def data():
    times = np.datetime64("2024-01-07T23:00") + np.arange(20) * np.timedelta64(5, "m")
    return SimpleNamespace(config=WindowConfig(), starts=range(3), times=times,
                           sensor_ids=np.array(["52", "03"]), mask=np.ones((20, 2), np.uint8),
                           mph=np.arange(1, 41, dtype=float).reshape(20, 2))


def test_feature_layout_and_calendar(data):
    rows = FeatureBuilder(data).rows([0, 0], [0, 5], [0, 1])
    assert rows.shape == (2, 47) and rows.dtype == np.float32
    assert len(set(FEATURES)) == 47
    np.testing.assert_array_equal(rows[0, :12], data.mph[11::-1, 0])
    np.testing.assert_array_equal(rows[0, 12:24], np.ones(12))
    row = dict(zip(FEATURES, rows[0]))
    assert [row[k] for k in ("latest_mph", "visible_count", "age_minutes")] == [23, 12, 0]
    assert [row[k] for k in ("mean_3", "min_3", "max_3")] == [21, 19, 23]
    assert row["std_3"] == pytest.approx(np.std([19, 21, 23]))
    np.testing.assert_allclose(rows[0, -8:], [2, 6, 0, 0, 1, 0, 1, 5])
    assert rows[1, -1] == 30 and rows[1, -6] == 1


def test_missing_hidden_and_future(data):
    data.mask[11, 0] = 0
    visible = np.ones_like(data.mask)
    visible[10, 0] = 0
    visible[:, 1] = 0
    def features():
        return FeatureBuilder(data, visible).rows([0, 0], [0, 5], [0, 1])
    before = features()
    data.mph[10:, 0] = 999
    data.mph[:, 1] = 888
    data.mask[12:] = 0
    np.testing.assert_array_equal(before, features())
    row = dict(zip(FEATURES, before[0]))
    assert row["age_minutes"] == 10 and row["latest_mph"] == row["mean_3"] == 19
    assert np.isnan(row["change_5m"]) and np.isnan(row["change_15m"])
    assert before[1, 25] == 0 and np.isnan(before[1, 26:41]).all()
    assert np.all(before[1, 12:24] == 0)
    with pytest.raises(ValueError):
        FeatureBuilder(data, [1])
