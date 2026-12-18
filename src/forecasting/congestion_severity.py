"""Convert speed forecasts into Task 4 severity classes without future observations."""
from dataclasses import dataclass

import numpy as np

from .targets import classify_ratios

CLASSES = ("Low", "Medium", "High")


@dataclass(frozen=True)
class SeverityPrediction:
    labels: np.ndarray
    ratios: np.ndarray
    valid: np.ndarray
    clipped: np.ndarray
    sensor_ids: np.ndarray
    forecast_times: np.ndarray | None

    @property
    def names(self):
        return np.asarray((*CLASSES, "Unknown"))[self.labels]


def predict_severity(predicted_mph, sensor_ids, flow, forecast_times=None):
    speeds = np.asarray(predicted_mph, dtype=float)
    ids = np.asarray(sensor_ids)
    if not np.array_equal(ids, flow.sensor_ids) or speeds.shape[-1:] != ids.shape:
        raise ValueError("Forecast sensor order or dimensions differ from free-flow references")
    times = None
    if forecast_times is not None:
        times = np.asarray(forecast_times, dtype="datetime64[ns]")
        if times.shape != speeds.shape[:-1] or np.isnat(times).any():
            raise ValueError("Forecast timestamps must align with the non-sensor axes")
    valid = np.isfinite(speeds)
    clipped = valid & (speeds < 0)
    # Zero is a physical forecast here. The raw dataset's zero sentinel applies only to truth.
    ratios = np.where(valid, np.maximum(speeds, 0.), np.nan) / flow.mph
    labels = classify_ratios(ratios, valid, flow.config)
    return SeverityPrediction(labels, ratios, valid, clipped, ids, times)
