import numpy as np
import pytest

from src.forecasting.config import TargetConfig, WindowConfig
from src.forecasting.scaler import SensorScaler
from src.forecasting.sequences import ForecastSequences
from src.forecasting.targets import (FreeFlow, TargetSequences, remaining_duration,
                                     severity_labels, warning_labels)


def write_split(directory, split, values, mask, start=0):
    times = np.datetime64("2020-01-01T00:00") + np.arange(start, start + len(values)) * np.timedelta64(5, "m")
    np.savez(directory / f"{split}.npz", inputs=np.asarray(values, float),
             mask=np.asarray(mask, np.uint8), timestamps=times, sensor_ids=["52", "03"])


def test_training_reference(tmp_path):
    write_split(tmp_path, "train", [[20, 60], [40, 0], [1000, 40]], [[1, 1], [1, 0], [0, 1]])
    reference = FreeFlow.fit_training(tmp_path)
    np.testing.assert_allclose(reference.mph, [39, 59])
    for split in ("validation", "test"):
        write_split(tmp_path, split, [[999, 999]], [[1, 1]])
    np.testing.assert_array_equal(FreeFlow.fit_training(tmp_path).mph, reference.mph)
    config = TargetConfig(.5, .8, .4)
    flow = FreeFlow.fit_training(tmp_path, config)
    path = tmp_path / "flow.npz"
    flow.save(path)
    loaded = FreeFlow.load(path)
    assert loaded.config == config
    assert loaded.sensor_ids.tolist() == ["52", "03"]
    np.testing.assert_array_equal(loaded.mph, [30, 50])


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf])
def test_invalid_reference(value):
    with pytest.raises(ValueError):
        FreeFlow(np.array(["a"]), np.array([value]))


def test_boundaries_and_imputation():
    flow = FreeFlow(np.array(["a"]), np.array([60.]))
    speeds = np.array([45, 44.99, 30, 29.99, 10, np.nan, 0, np.inf, -1])[:, None]
    mask = np.ones_like(speeds)
    mask[4] = 0
    assert severity_labels(speeds, mask, flow).ravel().tolist() == [0, 1, 1, 2, -1, -1, -1, -1, -1]


def test_recovery_gaps_and_censoring():
    states = np.array([1, 2, 1, 0, 1, 2, -1, 0, 2, 1])[:, None]
    minutes, censored = remaining_duration(states, 5)
    np.testing.assert_allclose(minutes[:3, 0], [15, 10, 5])
    assert np.isnan(minutes[3:]).all()
    assert censored[:, 0].tolist() == [False]*8 + [True, True]


def test_onset_evidence():
    origins = np.array([0, 1, 2, -1, 0, 1])
    future = np.array([[-1, 0, 0, 0, 1, 2], [2, 1, 2, 2, -1, -1]])
    event, valid, eligible = warning_labels(origins, future)
    assert eligible.tolist() == [True, True, False, False, True, True]
    assert event.tolist() == [1, 0, -1, -1, -1, 1]
    assert valid.tolist() == [True, True, False, False, False, True]


def test_split_boundary_and_alignment(tmp_path):
    speeds = np.tile([36, 60], (20, 1))
    speeds[12, 1] = 10
    speeds[13, 1] = 10
    speeds[19, 0] = 60
    mask = np.ones_like(speeds)
    mask[12, 1] = 0
    write_split(tmp_path, "train", speeds, mask)
    write_split(tmp_path, "validation", [[60, 60]], [[1, 1]], 20)
    flow = FreeFlow(np.array(["52", "03"]), np.array([60., 60.]))
    scaler = SensorScaler.fit_training(tmp_path)
    plain = ForecastSequences("train", scaler, directory=tmp_path)
    data = TargetSequences("train", scaler, flow, directory=tmp_path)
    assert len(data) == len(plain) == 3
    for key, values in vars(plain[0]).items():
        np.testing.assert_array_equal(getattr(data[0], key), values)
    sample = data[0]
    assert sample.severity.shape == (6, 2)
    assert sample.severity[:, 1].tolist() == [-1, 2, 0, 0, 0, 0]
    np.testing.assert_array_equal(sample.severity_valid, sample.target_mask)
    assert sample.duration_minutes[0] == 40
    assert sample.duration_valid.tolist() == [True, False]
    assert sample.warning.tolist() == [0, 1]
    assert data[-1].origin_severity.tolist() == [1, 2]
    assert not data[-1].warning_eligible[1]
    assert np.shares_memory(sample.severity, data[1].severity)
    hidden = sample.inputs.copy()
    hidden[:, 0] = 0
    assert data[0].duration_minutes[0] == 40
    speeds[19, 0] = 36
    write_split(tmp_path, "train", speeds, mask)
    end = TargetSequences("train", scaler, flow, WindowConfig(), tmp_path)[-1]
    assert end.duration_censored[0] and not end.duration_valid[0]
    assert np.isnan(end.duration_minutes[0])
    with pytest.raises(ValueError, match="order"):
        TargetSequences("train", scaler, FreeFlow(flow.sensor_ids[::-1], flow.mph), directory=tmp_path)
