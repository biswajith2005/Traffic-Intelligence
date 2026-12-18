import numpy as np
import pandas as pd
import pytest

from src.forecasting import severe_probability as onset
from src.forecasting.evaluate_probability import matched_events, scores


def test_event_boundaries_and_gaps():
    states = np.zeros((19, 6), int)
    states[11] = [0, 1, 2, -1, 0, 0]
    states[12, :2] = -1
    states[17, 0] = 2
    states[18, 4] = 2
    t, y = onset.event_rows(states)
    assert list(t) == [11, 12]
    assert list(y[0]) == [1, -1, -1, -1, 0, 0]
    assert y[1, 4] == 1


def test_smoothing_and_unknown():
    base, table = onset.frequencies(np.zeros(3, int), np.zeros(3, int),
                                    np.array([1, 2, 1]), np.array([1, 0, -1]), 2)
    assert base == .5
    assert table[0, 0, 1] == pytest.approx(26/51)
    assert table[1, 1, 2] == .5


@pytest.fixture
def fitted(tmp_path, monkeypatch):
    flow = onset.FreeFlow(np.array(["12", "05", "30"]), np.full(3, 60.))
    for i, name in enumerate(("train", "validation")):
        times = pd.date_range("2020", periods=240, freq="5min") + pd.Timedelta(days=i)
        x = np.full((240, 3), 60.)
        x[::13 if i else 23] = 15.
        np.savez(tmp_path / (name+".npz"), inputs=x, mask=np.ones_like(x),
                 sensor_ids=flow.sensor_ids, timestamps=times.to_numpy())
    for key, (split, start, end) in onset.BLOCKS.items():
        monkeypatch.setitem(onset.BLOCKS, key, (split, 0, 120) if start == 0 else (split, 120, None))
    return onset.OnsetModel(flow, n_estimators=4, n_jobs=1).fit(tmp_path)


def test_separation_and_training_prior(fitted):
    blocks = fitted.report["blocks"]
    for left, right in zip(blocks, blocks[1:]):
        assert pd.Timestamp(left["last_origin"]) + pd.Timedelta(minutes=30) < pd.Timestamp(right["start"])
    assert fitted.base == blocks[0]["prevalence"] != blocks[2]["prevalence"]


def test_history_only_and_reload(fitted, tmp_path):
    x = np.full((2, 18, 3), 55.)
    x[:, 11, 1] = 15
    mask = np.ones_like(x)
    mask[:, 11, 2] = 0
    ids = fitted.flow.sensor_ids
    origins = pd.date_range("2020", periods=2, freq="5min")

    def predict(model):
        return model.predict(x[:, :12], mask[:, :12], ids, origins)

    result = predict(fitted)
    assert result.eligibility.tolist() == ["eligible", "already_severe", "unknown"]*2
    assert result.probability.isna().tolist() == [False, True, True]*2
    assert result.probability.dropna().between(0, 1).all()
    assert result.sensor_id.tolist() == list(ids)*2
    assert list(result.origin) == list(origins.repeat(3))
    fitted.save(tmp_path)
    x[:, 12:] = 1
    pd.testing.assert_frame_equal(result, predict(onset.OnsetModel.load(tmp_path)))
    with pytest.raises(ValueError):
        fitted.predict(x[:, :12], mask[:, :12], ids[::-1], origins)


def test_hidden_history(fitted):
    x = np.full((2, 12, 3), 60.)
    mask = np.ones_like(x)
    mask[:, 8] = 0
    external = np.ones_like(x)
    external[:, :, 0] = 0
    external[:, 7, 1] = 0
    args = (mask, fitted.flow.sensor_ids, pd.date_range("2020", periods=2, freq="5min"))
    before = fitted.predict(x, *args, external)
    x[(external == 0) | (mask == 0)] = 12
    pd.testing.assert_frame_equal(before, fitted.predict(x, *args, external))
    assert before.prediction_valid.tolist() == [False, True, True]*2
    assert not fitted.predict(x, *args, np.zeros(3)).prediction_valid.any()
    assert mask.sum() == 66


def test_scores():
    result, curve = scores([0, 1], [.1, .9])
    assert result["ap"] == result["roc_auc"] == 1
    assert result["brier"] == pytest.approx(.01)
    assert result["log_loss"] == pytest.approx(-np.log(.9))
    assert result["ece"] == pytest.approx(.1)
    assert curve["count"].sum() == 2
    with pytest.raises(ValueError):
        scores([-1, 1], [.2, .8])


def test_equal_detection_count():
    result = matched_events(np.array([0, 1, 1]), np.array([.1, .7, .9]), np.array([1, 1, 0]))
    assert list(result.detected) == [2, 2]
    assert list(result.tp) == [1, 2]
