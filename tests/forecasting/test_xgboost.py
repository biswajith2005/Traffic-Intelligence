import numpy as np
import pandas as pd
import pytest

from src.forecasting.evaluate_xgboost import evaluate
from src.forecasting.metrics import masked_metrics
from src.forecasting.preprocess import save_splits
from src.forecasting.scaler import SensorScaler
from src.forecasting.sequences import ForecastSequences
from src.forecasting.xgboost_model import XGBoostForecast, sample_training


@pytest.fixture
def synthetic(tmp_path):
    times = pd.date_range("2020-01-01", periods=400, freq="5min")
    speeds = np.random.default_rng(8).uniform(10, 65, (400, 3))
    speeds[::5, 0] = 0
    save_splits(pd.DataFrame(speeds, index=times, columns=["52", "03", "07"]), tmp_path)
    scaler = SensorScaler.fit_training(tmp_path)
    scaler.save(tmp_path / "sequences" / "scaler.npz")
    return tmp_path, scaler


def test_sampling(synthetic):
    path, scaler = synthetic
    train = ForecastSequences("train", scaler, directory=path)
    coords, eligible = sample_training(train, 15)
    np.testing.assert_array_equal(coords, sample_training(train, 15)[0])
    assert eligible == sum(int(w.target_mask.sum()) for w in train)
    assert len(np.unique(coords, axis=0)) == 15 * 6 * 3
    assert all(train[i].target_mask[h, s] for i, h, s in coords)


def test_model_and_evaluation(synthetic):
    path, scaler = synthetic
    data = ForecastSequences("validation", scaler, directory=path)
    model = XGBoostForecast(per_group=24, n_estimators=6, max_depth=3, n_jobs=1).fit(path)
    expected = model.predict(data, batch_size=7)
    assert expected.shape == (len(data), 6, 3)
    assert np.isfinite(expected).all()
    model.save(path)
    restored = XGBoostForecast.load(path)
    np.testing.assert_array_equal(expected, restored.predict(data))
    pooled, scores, _, _ = evaluate(restored, data, batch_size=4)
    truth = np.stack([w.targets_mph for w in data])
    mask = np.stack([w.target_mask for w in data])
    for k, v in masked_metrics(truth, expected, mask).items():
        assert pooled[k] == pytest.approx(v)
    for h, score in enumerate(scores):
        assert score["minutes"] == (h+1)*5
        assert score["valid_count"] == mask[:, h].sum()
        assert data[0].target_times[h] == data[0].origin + np.timedelta64(score["minutes"], "m")
    available = np.ones_like(data.mask)
    available[:, 1] = 0
    available[::3, 0] = 0
    before = restored.predict(data, available)
    data.mph = data.mph.copy()
    data.mph[(available == 0) | (data.mask == 0)] = 2000
    np.testing.assert_array_equal(before, restored.predict(data, available))
    data.mph[12:] = 1000
    np.testing.assert_array_equal(before[0], restored.predict(data, available)[0])
    np.testing.assert_array_equal(mask, np.stack([w.target_mask for w in data]))
    data.sensor_ids = data.sensor_ids[::-1]
    with pytest.raises(ValueError, match="order"):
        restored.predict(data)
