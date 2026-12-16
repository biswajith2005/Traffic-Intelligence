from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.forecasting.congestion_duration import (DurationModel, FreeFlow, METHODS,
    forecast_recovery, historical_table, split_targets, target_counts)
from src.forecasting.evaluate_duration import duration_metrics, predict_split, recovery_metrics


def test_alignment_gaps_and_boundary(tmp_path):
    speeds = np.full((23, 3), 30.)
    speeds[11] = [15, 30, 30]
    speeds[14, 0] = 45
    speeds[15, 1] = 60
    mask = np.ones_like(speeds)
    mask[13, 1] = 0
    flow = FreeFlow(np.array(["53", "06", "12"]), np.full(3, 60.))
    np.savez(tmp_path / "train.npz", inputs=speeds, mask=mask, sensor_ids=flow.sensor_ids,
             timestamps=pd.date_range("2020", periods=23, freq="5min").to_numpy())
    _, _, origins, state, y, c = split_targets("train", flow, tmp_path)
    assert origins.tolist() == list(range(11, 17))
    np.testing.assert_allclose(y[:4, 0], [15, 10, 5, np.nan])
    assert np.isnan(y[0, 1]) and not c[0, 1]
    assert c[:, 2].all() and np.isnan(y[:, 2]).all()
    counts = target_counts(state[origins], y, c)
    assert counts["unknown_gap"] == 2 and counts["completed"] == 4
    assert counts["low"] == 2 and counts["unknown_origin"] == 1


def test_historical_fallbacks():
    state = np.array([[1, 1, 2], [1, 2, 2]])
    y = np.array([[10., np.nan, 45.], [20., 25., np.nan]])
    np.testing.assert_allclose(historical_table(state, y), [[15, 15, 15], [35, 25, 45]])
    y[state == 2] = np.nan
    np.testing.assert_allclose(historical_table(state, y), 15)


def test_forecast_recovery_rules():
    origin = np.array([[1, 2, 1, 0, -1, 2]])
    future = np.ones((1, 6, 6), dtype=int)
    future[0, 5, 0] = 0
    future[0, 1, 2] = -1
    future[0, 2, 2] = 0
    future[0, 0, 3:] = 0
    minutes, beyond = forecast_recovery(origin, future)
    np.testing.assert_allclose(minutes[0], [30, np.nan, np.nan, np.nan, np.nan, 5])
    assert beyond.tolist() == [[False, True, False, False, False, False]]


@pytest.fixture
def trained(tmp_path):
    ids = np.array(["80", "03"])
    flow = FreeFlow(ids, np.full(2, 60.))
    speeds = np.tile(np.array([[60, 15], [30, 25], [25, 35], [15, 55]]), (30, 1))
    np.savez(tmp_path / "train.npz", inputs=speeds, mask=np.ones_like(speeds), sensor_ids=ids,
             timestamps=pd.date_range("2020", periods=len(speeds), freq="5min").to_numpy())
    return DurationModel(flow, n_estimators=4, n_jobs=1, min_child_weight=1).fit(tmp_path)


def test_train_only_and_reload(trained, tmp_path):
    for name in ("validation", "test"):
        np.savez(tmp_path / f"{name}.npz", inputs=np.full((10, 2), 999.))
    other = DurationModel(trained.flow, **trained.params).fit(tmp_path)
    np.testing.assert_array_equal(other.table, trained.table)
    trained.save(tmp_path)
    loaded = DurationModel.load(tmp_path, trained.flow)
    x = np.full((2, 12, 2), 25.)
    args = x, np.ones_like(x), trained.flow.sensor_ids, pd.date_range("2024", periods=2, freq="5min")
    result = trained.predict(*args)
    pd.testing.assert_frame_equal(loaded.predict(*args), result)
    pd.testing.assert_frame_equal(other.predict(*args), result)
    assert result.point_valid.all() and (result.minutes >= 5).all()
    assert np.isfinite(result.minutes).all()
    assert ((result.recovery-result.origin).dt.total_seconds() == np.rint(result.minutes*60)).all()
    with pytest.raises(ValueError, match="order"):
        trained.predict(x, args[1], args[2][::-1], args[3])


def test_hidden_current_and_history(trained):
    class Forecast:
        def predict_severity(self, history, mask, ids, times, flow):
            assert mask[0, -1, 0] == 0
            assert (history[~mask] == 0).all()
            labels = np.ones((1, 6, 2), dtype=int)
            labels[0, 2, 1] = 0
            return SimpleNamespace(labels=labels)

    x = np.full((1, 12, 2), 35.)
    original = np.ones_like(x)
    original[0, 9, 1] = 0
    availability = np.ones_like(x)
    availability[..., 0] = 0
    availability[0, 8, 1] = 0
    args = original, trained.flow.sensor_ids, ["2024-01-01T08:00"], availability, Forecast()
    before = trained.predict(x, *args)
    x[(availability == 0) | (original == 0)] = 999
    pd.testing.assert_frame_equal(before, trained.predict(x, *args))
    hidden = before[before.sensor_id == "80"]
    assert (hidden.status == "unknown").all() and (hidden.state_source == "unknown").all()
    assert hidden.minutes.isna().all() and hidden.recovery.isna().all()
    assert not hidden.prediction_valid.any()
    row = before[(before.sensor_id == "03") & (before.model == METHODS[1])].iloc[0]
    assert row.recovery == pd.Timestamp("2024-01-01T08:15")
    assert original.sum() == 23
    x[0, -1, 1] = 60
    assert (trained.predict(x, *args).query("sensor_id == '03'").status == "not_applicable").all()


def test_future_perturbation(trained):
    data = pd.DataFrame(30., index=pd.date_range("2024", periods=24, freq="5min"),
                        columns=trained.flow.sensor_ids)
    mask = data > 0
    origins = np.array([11, 12])
    available = np.array([True, True])
    before = predict_split(trained, None, data, mask, origins, available)
    data.iloc[12:] = 60.
    mask.iloc[13:] = False
    after = predict_split(trained, None, data, mask, origins, available)
    for name in (METHODS[0], METHODS[2]):
        np.testing.assert_array_equal(before[name][0][0], after[name][0][0])
        assert np.isnan(after[name][0][1]).all()


def test_metrics():
    y = np.array([5, 35, 50, 90, np.nan])
    p = np.array([10, 25, np.nan, np.nan, 15])
    beyond = np.array([0, 0, 1, 0, 0], dtype=bool)
    r = duration_metrics(y, p, beyond)
    assert r["coverage"] == .5 and r["unknown_rate"] == .25 and r["beyond_only"] == 1
    assert r["mae"] == r["median_ae"] == 7.5
    assert r["rmse"] == pytest.approx(np.sqrt(62.5))
    r = recovery_metrics(y <= 30, np.isfinite(y), p, beyond)
    assert r["valid_count"] == 3 and r["tp"] == r["fp"] == r["tn"] == 1
    assert r["accuracy"] == pytest.approx(2/3)
    assert np.isnan(duration_metrics(y, p*np.nan, beyond)["mae"])
