import numpy as np
import pytest
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_recall_fscore_support)

from src.forecasting.congestion_severity import predict_severity
from src.forecasting.evaluate_severity import confusion, metrics
from src.forecasting.gru_attention_model import AttentionForecast, AttentionGRU
from src.forecasting.scaler import SensorScaler
from src.forecasting.targets import FreeFlow, severity_labels


def test_boundaries_order_and_task4():
    ids = np.array(["52", "03"])
    flow = FreeFlow(ids, np.array([60., 40.]))
    speeds = np.array([[45, 30], [30, 20], [29.99, 19.99], [32, 32]])
    result = predict_severity(speeds, ids, flow)
    assert result.labels.tolist() == [[0, 0], [1, 1], [2, 2], [1, 0]]
    np.testing.assert_array_equal(result.labels, severity_labels(speeds, np.ones_like(speeds), flow))
    np.testing.assert_allclose(result.ratios, speeds/flow.mph)
    assert result.names[-1].tolist() == ["Medium", "Low"]
    with pytest.raises(ValueError, match="order"):
        predict_severity(speeds, ids[::-1], flow)
    with pytest.raises(ValueError, match="timestamps"):
        predict_severity(speeds, ids, flow, np.arange(3))


def test_invalid_and_negative_predictions():
    ids = np.array(["01"])
    flow = FreeFlow(ids, np.array([40.]))
    x = np.array([np.nan, np.inf, -np.inf, -5, 0, 20])[:, None]
    result = predict_severity(x, ids, flow)
    assert result.labels.ravel().tolist() == [-1, -1, -1, 2, 2, 1]
    assert result.valid.ravel().tolist() == [False]*3 + [True]*3
    assert result.clipped.sum() == 1 and result.ratios[3, 0] == 0
    assert np.isnan(result.ratios[:3]).all() and result.names[0, 0] == "Unknown"
    assert x[3, 0] == -5


def test_classification_counts_and_metrics():
    y = np.array([0, 0, 0, 1, 1, 2, 2, 2, -1])
    p = np.array([0, 1, 0, 2, 1, 1, 2, 0, 0])
    matrix = confusion(y, p)
    assert matrix.tolist() == [[2, 1, 0, 0], [0, 1, 1, 0], [1, 1, 1, 0]]
    scores, classes = metrics(matrix)
    y, p = y[:-1], p[:-1]
    assert scores["valid_count"] == len(y)
    assert scores["accuracy"] == pytest.approx(accuracy_score(y, p))
    assert scores["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y, p))
    for name in ("macro", "weighted"):
        assert scores[name+"_f1"] == pytest.approx(f1_score(y, p, average=name))
    for name, expected in zip(("precision", "recall", "f1", "support"),
                              precision_recall_fscore_support(y, p, average=None)):
        np.testing.assert_allclose([row[name] for row in classes], expected)
    p[0] = -1
    scores, _ = metrics(confusion(y, p))
    assert scores["invalid_predictions"] == 1 and scores["accuracy"] == 3/8
    assert np.isnan(metrics(confusion(y*0-1, p))[0]["macro_f1"])


def test_batched_attention_masking_without_future_truth():
    ids = np.arange(207).astype(str)
    flow = FreeFlow(ids, np.full(207, 60.))
    scaler = SensorScaler(ids, np.full(207, 40.), np.ones(207))

    class Fallback:
        def predict(self, times, sensor_ids):
            return np.full((*times.shape, len(sensor_ids)), 30.)

    model = AttentionForecast(AttentionGRU(207), scaler, Fallback())
    history = np.full((2, 12, 207), 42.)
    original = np.ones_like(history)
    times = np.datetime64("2020-01-01T00:00") + np.arange(12).reshape(2, 6)*np.timedelta64(5, "m")
    visible = np.ones_like(original)
    visible[0] = 0
    visible[1, :, 2] = 0
    def infer():
        return model.predict_severity(history, original, ids, times, flow, visible)
    result = infer()
    assert result.labels.shape == result.valid.shape == result.names.shape == (2, 6, 207)
    assert result.valid.all() and (result.labels[0] == 1).all()
    np.testing.assert_array_equal(result.forecast_times, times)
    np.testing.assert_array_equal(result.sensor_ids, ids)
    history[visible == 0] = 999
    np.testing.assert_array_equal(infer().ratios, result.ratios)
    assert original.all()
