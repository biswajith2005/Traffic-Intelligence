"""Run from the restored root with python -m examples.member3_forecasting."""
import json

import numpy as np
import torch

from src.forecasting.congestion_severity import predict_severity
from src.forecasting.coverage_aware_duration import CoverageDuration
from src.forecasting.coverage_aware_early_warning import CoverageWarning
from src.forecasting.coverage_aware_probability import CoverageProbability
from src.forecasting.gru_attention_model import AttentionForecast
from src.forecasting.metrics import masked_metrics
from src.forecasting.scaler import SensorScaler
from src.forecasting.sequences import ForecastSequences
from src.forecasting.targets import FreeFlow
from src.forecasting.train_gru_attention_dropout import CHECKPOINT


class FrozenStack:
    def __init__(self):
        self.speed = AttentionForecast.load(path=CHECKPOINT, device="cpu")
        self.flow = FreeFlow.load()
        self.risk = CoverageProbability.load(device="cpu")
        self.duration = CoverageDuration.load(device="cpu")
        self.warning = CoverageWarning.load(device="cpu")

    def predict(self, history_mph, observed, ids, origins, availability):
        times = np.asarray(origins)[:, None] + np.arange(1, 7) * np.timedelta64(5, "m")
        mph, fallback = self.speed.predict(history_mph, observed, ids, times,
                                           availability, return_fallback=True)
        args = history_mph, observed, ids, origins, availability
        return dict(mph=mph, fallback=fallback, times=times, sensor_ids=ids,
                    severity=predict_severity(mph, ids, self.flow, times),
                    probability=self.risk.predict(*args),
                    duration=self.duration.predict(*args),
                    warning=self.warning.predict(*args))


def demonstrate(index=2500):
    data = ForecastSequences("validation", SensorScaler.load())
    window = data[index]
    start = data.starts[index]
    history = data.mph[None, start:start + 12]
    stack = FrozenStack()
    full = np.ones(207, dtype=bool)
    partial = full.copy()
    partial[np.random.default_rng(42).permutation(207)[:104]] = False
    results = {}
    for name, enabled in (("full", full), ("partial", partial), ("zero", ~full)):
        result = stack.predict(history, window.input_mask[None], data.sensor_ids,
                               np.array([window.origin]), enabled)
        np.testing.assert_array_equal(result["times"][0], window.target_times)
        assert result["mph"].shape == result["severity"].labels.shape == (1, 6, 207)
        assert np.isfinite(result["mph"]).all()
        for key in ("probability", "duration", "warning"):
            table = result[key]
            np.testing.assert_array_equal(table.sensor_id.astype(str), data.sensor_ids)
            assert (table.origin == window.origin).all()
            if not enabled.any():
                assert not table.prediction_valid.any()
        if not enabled.any():
            assert result["fallback"][0]
            assert (result["warning"].warning_status == "insufficient_data").all()
        # Score the same genuine future readings under every input mask.
        metrics = masked_metrics(window.targets_mph, result["mph"][0], window.target_mask)
        print(json.dumps(dict(scenario=name, origin=str(window.origin),
                              enabled=int(enabled.sum()), fallback=bool(result["fallback"][0]),
                              warnings=result["warning"].warning_status.value_counts().to_dict(),
                              probability_valid=int(result["probability"].prediction_valid.sum()),
                              duration_valid=int(result["duration"].prediction_valid.sum()),
                              **metrics)))
        results[name] = dict(availability=enabled, metrics=metrics, **result)
    return results


if __name__ == "__main__":
    torch.set_num_threads(1)
    demonstrate()
