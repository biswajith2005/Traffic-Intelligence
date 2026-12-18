import numpy as np
import pandas as pd
import pytest
import torch

from src.forecasting.coverage_aware_probability import CHECKPOINT, CoverageProbability, combine
from src.forecasting.evaluate_coverage_aware_probability import masks, populations
from src.forecasting.severe_probability import BLOCKS, block, event_rows
from src.forecasting.targets import FreeFlow
from src.forecasting.train_coverage_aware_probability import calibrate


def test_conditional_and_joint():
    state = np.array([[0, 1, 2, -1]])
    q, c, joint = combine(state, .75, .4, np.ones_like(state, bool))
    np.testing.assert_allclose(q, [[0, 0, 1, .75]])
    np.testing.assert_allclose(c, [[.4, .4, np.nan, .4]])
    np.testing.assert_allclose(joint, [[.4, .4, 0, .1]])
    with pytest.raises(ValueError):
        combine(state, 1.1, .3, np.ones_like(state, bool))


def test_target_populations():
    states = np.zeros((18, 5), int)
    states[11] = [2, -1, 0, 1, 0]
    states[12, 2:4] = -1
    states[17, 3] = 2
    t, y = event_rows(states)
    known = populations(states[t], y)
    assert known["state"].tolist() == [[1, -1, 0, 0, 0]]
    assert known["conditional"].tolist() == [[-1, -1, -1, 1, 0]]
    assert known["joint"].tolist() == [[0, -1, -1, 1, 0]]


def test_chronology():
    previous = None
    flow = FreeFlow.load()
    for name in ("fit", "selection", "calibration", "assessment"):
        assert BLOCKS[name][0] in {"train", "validation"}
        data, _, t, *_ = block(name, flow)
        if previous is not None:
            assert previous < data.index[t[0]-11]
        previous = data.index[t[-1]+6]
        assert previous == data.index[-1]


def test_sigmoid_groups():
    class Dummy:
        heads = dict(state=torch.nn.Identity(), onset=torch.nn.Identity())
        calibration = {}
    data = dict(x=torch.tensor([[-1.], [1.], [-1.], [1.], [-1.], [1.]]),
                hidden=torch.tensor([False, False, True, True, True, True]),
                state=torch.tensor([-1, -1, 0, 1, 0, 1]), onset=torch.tensor([0, 1, 1, 0, -1, -1]))
    model = Dummy()
    counts = calibrate(model, data)
    assert [row["n"] for row in counts] == [4, 2, 2]
    assert model.calibration["observed"][0] > 0 > model.calibration["estimated"][0]


@pytest.fixture(scope="module")
def model():
    if not CHECKPOINT.exists():
        pytest.skip("Requires Improvement 3 artifacts")
    return CoverageProbability.load()


@pytest.fixture
def inputs(model):
    ids = model.flow.sensor_ids
    x = np.full((2, 12, len(ids)), 60.)
    x[:, -1, :2] = 1.
    mask = np.ones_like(x)
    mask[0, -1, 3] = 0
    return x, mask, ids, pd.date_range("2012-06-01", periods=2, freq="5min")


def test_inference_without_hidden_truth(model, inputs):
    x, mask, ids, dates = inputs
    ext = np.ones_like(x)
    ext[:, :, 0] = 0
    ext[0, 4:8, 2] = 0
    before = model.predict(*inputs, ext)
    x[(ext == 0) | (mask == 0)] = 1000
    after = model.predict(x, mask, ids, dates, ext)
    pd.testing.assert_frame_equal(before, after)
    assert before.loc[0, "current_state"] == "Unknown"
    assert before.loc[0, "state_source"] == "estimated"
    assert before.loc[1, "current_state"] == "High"
    assert before.loc[1, "joint_onset_probability"] == 0
    assert not before.loc[1, "conditional_valid"]
    assert before.loc[3, "availability"] == "missing"
    for col in before.filter(like="probability"):
        assert before[col].dropna().between(0, 1).all()
    assert before.sensor_id.tolist() == list(ids)*2
    assert before.origin.tolist() == list(dates.repeat(len(ids)))
    assert not any(param.requires_grad for param in model.encoder.parameters())


def test_abstention_and_mask_shapes(model, inputs):
    x, mask, ids, dates = inputs
    unavailable = np.zeros_like(x)
    unavailable[1] = 1
    result = model.predict(*inputs, unavailable)
    abstain = result.iloc[:len(ids)]
    assert abstain.filter(like="probability").isna().all().all()
    assert not abstain.prediction_valid.any()
    assert abstain.source.eq("no_visible_history").all()
    natural = model.predict(x, np.zeros_like(mask), ids, dates)
    assert not natural.prediction_valid.any()
    configs = list(masks(ids))
    assert len(configs) == 20
    fixed = configs[2][-1]
    pd.testing.assert_frame_equal(model.predict(*inputs, fixed),
                                  model.predict(*inputs, np.broadcast_to(fixed, x.shape[1:])))
    with pytest.raises(ValueError):
        model.predict(x, mask, ids[::-1], dates)


def test_reload_and_frozen_forecast(model, inputs, tmp_path):
    path = tmp_path/"heads.pt"
    model.save(path)
    copy = CoverageProbability.load(path)
    pd.testing.assert_frame_equal(copy.predict(*inputs), model.predict(*inputs))
    x, mask, ids, _ = inputs
    available = np.arange(len(ids)) % 2 == 0
    _, _, _, _, mph, times = model.features(*inputs, available)
    expected = model.forecast.predict(x, mask, ids, times, available)
    np.testing.assert_allclose(mph, expected, atol=1e-5)
