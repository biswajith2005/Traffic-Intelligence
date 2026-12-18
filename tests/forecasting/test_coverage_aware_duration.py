import numpy as np
import pandas as pd
import pytest
import torch

from src.forecasting.coverage_aware_duration import CHECKPOINT, CoverageDuration, conditional
from src.forecasting.evaluate_coverage_aware_duration import recovery_truth, classification
from src.forecasting.train_coverage_aware_duration import (dev_masks, duration_block, regression_loss)
from src.forecasting.targets import FreeFlow, remaining_duration


def test_active_is_medium_or_high():
    state = np.array([[0, 1, 2, -1]])
    live = np.ones_like(state, bool)
    q, minutes = conditional(state, live, np.full(state.shape, .1), np.full(state.shape, 15.))
    np.testing.assert_allclose(q, [[0, 1, 1, .1]])
    np.testing.assert_allclose(minutes, [[np.nan, 15, 15, 15]])
    assert classification(state, q)["actual_active"] == 2
    with pytest.raises(ValueError):
        conditional(state, live, q, np.zeros_like(minutes))


def test_censor_gaps_and_horizon():
    states = np.ones((10, 4), int)
    states[1, 0] = 2
    states[6, 0] = 0
    states[3, 1] = -1
    states[8, 3] = -1
    y, censored = remaining_duration(states, 5)
    assert y[0, 0] == 30 and np.isnan(y[0, 1:]).all()
    assert censored[0].tolist() == [False, False, True, False]
    event, known = recovery_truth(states, np.array([0]), y[:1])
    assert event.tolist() == [[True, False, False, False]]
    assert known.tolist() == [[True, False, True, True]]
    cut, flags = remaining_duration(states[:6], 5)
    assert np.isnan(cut[0, 0]) and flags[0, 0]


def test_censor_likelihood():
    y = torch.tensor([90.])
    censored = torch.tensor([True])
    out = torch.zeros(1, 2, requires_grad=True)
    regression_loss(out, y, censored, "lognormal").backward()
    assert torch.isfinite(out.grad).all() and out.grad[0, 0] < 0
    with pytest.raises(ValueError):
        regression_loss(out, y, censored, "mae")


def test_duration_blocks():
    flow = FreeFlow.load()
    previous = None
    for name in ("fit", "selection", "calibration", "assessment"):
        data, _, t, _, minutes, censored, report = duration_block(name, flow)
        if previous is not None:
            assert previous < data.index[t[0]-11]
        assert t[-1]+6 == len(data)-1
        assert np.isnan(minutes[censored]).all()
        assert np.all(np.nan_to_num(minutes) <= (len(data)-1-t[:, None])*5)
        assert report["active"] == sum(report[k] for k in ("completed","right_censored","unknown_gap"))
        previous = data.index[-1]
    assert (~dev_masks(4, flow.sensor_ids, 403)).sum(axis=1).tolist() == [0, 52, 104, 155]


@pytest.fixture(scope="module")
def model():
    if not CHECKPOINT.exists():
        pytest.skip("Needs the trained duration checkpoint")
    return CoverageDuration.load()


def test_hidden_input_current_and_future_invariance(model):
    ids = model.flow.sensor_ids
    x = np.tile(model.flow.mph, (2, 18, 1))
    x[:, 11, :3] *= [.3, .6, .3]
    observed = np.ones_like(x[:, :12])
    observed[:, 4, 4] = 0
    available = np.ones_like(observed)
    available[:, :, 0] = 0
    available[:, 4:7, 3] = 0
    times = pd.date_range("2012", periods=2, freq="5min")
    args = observed, ids, times, available
    result = model.predict(x[:, :12], *args)
    x[:, 12:] = 1
    x[:, :12][(available == 0) | (observed == 0)] = 1000
    pd.testing.assert_frame_equal(result, model.predict(x[:, :12], *args))
    assert result.observed_severity.iloc[:4].tolist() == ["Unknown","Medium","High","Low"]
    assert result.congestion_status[0].startswith("estimated")
    assert result.congestion_probability.iloc[1:4].tolist() == [1., 1., 0.]
    assert result.prediction_valid.iloc[:4].tolist() == [True, True, True, False]
    valid = result[result.prediction_valid]
    assert np.isfinite(valid.conditional_minutes).all() and valid.conditional_minutes.ge(5).all()
    assert result.conditional_recovery[0] == times[0]+pd.Timedelta(
        seconds=round(result.conditional_minutes[0]*60))
    assert pd.isna(result.conditional_recovery[3])
    assert not any(p.requires_grad for p in model.extractor.encoder.parameters())


def test_outage_and_reload(model, tmp_path):
    ids = model.flow.sensor_ids
    x = np.full((2, 12, len(ids)), 25.)
    args = x, np.ones_like(x), ids, pd.date_range("2012", periods=2, freq="5min")
    available = np.ones_like(x)
    available[0] = 0
    expected = model.predict(*args, available)
    empty = expected.iloc[:len(ids)]
    assert empty[["conditional_minutes", "conditional_recovery", "congestion_probability"]].isna().all().all()
    assert empty.source.eq("no_visible_history").all() and not empty.prediction_valid.any()
    assert not model.predict(x, np.zeros_like(x), ids, args[-1]).state_valid.any()
    path = tmp_path/"duration.pt"
    model.save(path)
    restored = CoverageDuration.load(path)
    pd.testing.assert_frame_equal(expected, restored.predict(*args, available))
    keep = np.arange(len(ids)) % 2 == 0
    pd.testing.assert_frame_equal(restored.predict(*args, keep),
                                  restored.predict(*args, np.broadcast_to(keep, x.shape[1:])))
    with pytest.raises(ValueError):
        restored.predict(x, args[1], ids[::-1], args[-1])
