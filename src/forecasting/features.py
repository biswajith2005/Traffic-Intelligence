"""One float32 row per (window, horizon, sensor), in original mph."""
import numpy as np
import pandas as pd

from .config import WindowConfig

HISTORY = WindowConfig().history
PERIODS = (3, 6, 12)
FEATURES = (
    [f"speed_lag_{lag}" for lag in range(HISTORY)]
    + [f"visible_lag_{lag}" for lag in range(HISTORY)]
    + ["latest_mph", "visible_count", "age_minutes"]
    + [f"{stat}_{period}" for period in PERIODS for stat in ("mean", "min", "max", "std")]
    + ["change_5m", "change_15m", "sensor_index", "hour_sin", "hour_cos",
       "weekday_sin", "weekday_cos", "horizon_minutes"]
)


class FeatureBuilder:
    def __init__(self, data, availability=None):
        if data.config.history != HISTORY or data.config.interval_minutes != 5:
            raise ValueError("Expected twelve five-minute history steps")
        self.data = data
        self.origins = np.asarray(data.starts, dtype=int) + HISTORY - 1
        self.visible = data.mask == 1
        if availability is not None:
            external = np.asarray(availability)
            if external.shape not in (data.mask.shape, data.sensor_ids.shape):
                raise ValueError("Expected a sensor or timestamp-by-sensor availability mask")
            self.visible &= external == 1
        times = pd.DatetimeIndex(data.times)
        clock = (times.hour * 60 + times.minute) * (2 * np.pi / 1440)
        day = times.day_of_week * (2 * np.pi / 7)
        self.calendar = np.column_stack((np.sin(clock), np.cos(clock),
                                         np.sin(day), np.cos(day))).astype(np.float32)

    def rows(self, windows, steps, sensors):
        """Zero-based parallel index vectors. Step zero means five minutes ahead."""
        windows, steps, sensors = map(np.asarray, (windows, steps, sensors))
        if windows.ndim != 1 or windows.shape != steps.shape or steps.shape != sensors.shape:
            raise ValueError("Expected equal-length index vectors")
        for indices, limit in ((windows, len(self.origins)), (steps, self.data.config.horizon),
                               (sensors, len(self.data.sensor_ids))):
            if np.any((indices < 0) | (indices >= limit)):
                raise IndexError("Invalid forecast coordinate")
        origins = self.origins[windows]
        past = origins[:, None] - np.arange(HISTORY)
        visible = self.visible[past, sensors[:, None]]
        history = self.data.mph[past, sensors[:, None]]
        parts = self.history_parts(history, visible, sensors, self.calendar[origins + steps + 1])
        parts.append((steps + 1) * 5)
        return np.concatenate([v.reshape(len(history), -1) for v in parts], axis=1,
                              dtype=np.float32, casting="unsafe")

    @staticmethod
    def history_parts(history, visible, sensors, clock):
        """Shared speed and duration features in newest-first order."""
        history = history.astype(np.float32, copy=True)
        history[~visible] = np.nan
        age = visible.argmax(axis=1)
        latest = history[np.arange(len(age)), age]
        count = visible.sum(axis=1)
        parts = [history, visible, latest, count, np.where(count, age * 5, np.nan)]
        for period in PERIODS:
            values = history[:, :period]
            n = visible[:, :period].sum(axis=1)
            mean = np.nansum(values, axis=1) / np.maximum(n, 1)
            mean[n == 0] = np.nan
            spread = np.nansum((values - mean[:, None]) ** 2, axis=1)
            std = np.sqrt(spread / np.maximum(n, 1))
            std[n == 0] = np.nan
            parts.extend([mean, np.fmin.reduce(values, axis=1),
                          np.fmax.reduce(values, axis=1), std])
        parts.extend([history[:, 0] - history[:, 1], history[:, 0] - history[:, 3],
                      sensors, clock])
        return parts
