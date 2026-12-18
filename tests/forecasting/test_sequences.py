import numpy as np
import pytest

from src.forecasting.config import WindowConfig
from src.forecasting.data_loader import load_metr_la
from src.forecasting.preprocess import save_splits
from src.forecasting.scaler import SensorScaler
from src.forecasting.sequences import ForecastSequences


@pytest.fixture
def sample(tmp_path):
    speeds = np.array([[0, 7], [2, 7], [2, 7], [4, 7], [6, 7], [6, 7]], dtype=float)
    mask = np.array([[0, 1], [1, 1], [0, 1], [1, 1], [1, 1], [0, 1]], dtype="uint8")
    times = np.datetime64("2020-01-01T00:00") + np.arange(6) * np.timedelta64(5, "m")
    np.savez(tmp_path / "train.npz", inputs=speeds, mask=mask, timestamps=times,
             sensor_ids=["52", "03"])
    return tmp_path


def test_only_observed_training_values_fit_scaler(sample):
    scaler = SensorScaler.fit_training(sample)
    np.testing.assert_allclose(scaler.mean, [4, 7])
    np.testing.assert_allclose(scaler.scale, [np.sqrt(8 / 3), 1])
    with np.load(sample / "train.npz") as train:
        for split in ("validation", "test"):
            np.savez(sample / f"{split}.npz", **{**train, "inputs": train["inputs"] + 1000})
    other = SensorScaler.fit_training(sample)
    np.testing.assert_array_equal(other.mean, scaler.mean)
    np.testing.assert_array_equal(other.scale, scaler.scale)
    path = sample / "scaler.npz"
    scaler.save(path)
    restored = SensorScaler.load(path)
    values = np.array([[2, 7], [4, 7], [6, 7]])
    z = restored.transform(values)
    np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-6)
    np.testing.assert_allclose(z.std(axis=0), [1, 0], atol=1e-6)
    np.testing.assert_allclose(restored.inverse_transform(z), values)
    assert restored.sensor_ids.tolist() == ["52", "03"]


def test_exact_windows(sample):
    scaler = SensorScaler.fit_training(sample)
    data = ForecastSequences("train", scaler, WindowConfig(2, 2, stride=2), sample)
    assert len(data) == 2
    first, last = data
    assert first.sensor_ids.tolist() == ["52", "03"]
    assert first.input_mask.tolist() == [[0, 1], [1, 1]]
    assert first.target_mask.tolist() == [[0, 1], [1, 1]]
    assert first.targets_mph.tolist() == [[2, 7], [4, 7]]
    assert last.target_mask.tolist() == [[1, 1], [0, 1]]
    assert last.targets_mph.tolist() == [[6, 7], [6, 7]]
    np.testing.assert_allclose(scaler.inverse_transform(first.inputs), [[0, 7], [2, 7]], atol=1e-6)
    np.testing.assert_allclose(scaler.inverse_transform(last.targets), last.targets_mph)
    assert first.origin == np.datetime64("2020-01-01T00:05")
    np.testing.assert_array_equal(first.target_times, last.input_times)
    assert last.target_times[-1] == np.datetime64("2020-01-01T00:25")
    assert np.shares_memory(first.targets, last.inputs)
    assert not first.targets.flags.writeable


def test_short_and_exact_length(sample):
    scaler = SensorScaler.fit_training(sample)
    short = ForecastSequences("train", scaler, directory=sample)
    assert len(short) == 0
    with pytest.raises(IndexError):
        short[0]
    assert len(ForecastSequences("train", scaler, WindowConfig(4, 2), sample)) == 1


def test_invalid_configuration_and_order(sample):
    scaler = SensorScaler.fit_training(sample)
    with pytest.raises(ValueError):
        WindowConfig(stride=0)
    with pytest.raises(ValueError, match="interval"):
        ForecastSequences("train", scaler, WindowConfig(interval_minutes=10), sample)
    reversed_ids = SensorScaler(scaler.sensor_ids[::-1], scaler.mean, scaler.scale)
    with pytest.raises(ValueError, match="order"):
        ForecastSequences("train", reversed_ids, directory=sample)


def test_metr_la_windows(tmp_path):
    raw = load_metr_la()
    save_splits(raw, tmp_path)
    scaler = SensorScaler.fit_training(tmp_path)
    train = raw.iloc[:23990].where(raw.iloc[:23990] > 0)
    np.testing.assert_allclose(scaler.mean, train.mean())
    np.testing.assert_allclose(scaler.scale, train.std(ddof=0))
    previous_end = None
    offset = 0
    for split, count in [("train", 23973), ("validation", 3411), ("test", 6837)]:
        data = ForecastSequences(split, scaler, directory=tmp_path)
        assert len(data) == count
        assert data.sensor_ids.tolist() == list(raw.columns)
        source = raw.iloc[offset:offset + count + 17]
        np.testing.assert_array_equal(data.times, source.index.to_numpy())
        np.testing.assert_array_equal(data.mask, source.to_numpy() > 0)
        assert data.values.dtype == np.float32 and data.mask.dtype == np.uint8
        assert np.isfinite(data.values).all()
        if previous_end is not None:
            assert data[0].target_times[0] > previous_end
        previous_end = data[-1].target_times[-1]
        assert previous_end == data.times[-1]
        for i, window in enumerate(data):
            assert window.inputs.shape == window.input_mask.shape == (12, 207)
            assert window.targets.shape == window.target_mask.shape == (6, 207)
            assert window.origin == window.input_times[-1] < window.target_times[0]
            assert np.array_equal(window.input_times, data.times[i:i+12])
            assert np.array_equal(window.target_times, data.times[i+12:i+18])
            assert np.array_equal(window.input_mask, data.mask[i:i+12])
            assert np.array_equal(window.target_mask, data.mask[i+12:i+18])
        offset += len(source)
    assert offset == len(raw)
