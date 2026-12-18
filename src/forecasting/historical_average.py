"""Calendar forecasts and a causal last-observation reference in mph."""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import WindowConfig
from .data_loader import ROOT
from .preprocess import PROCESSED, load_split

MODEL = ROOT / "models" / "forecasting" / "historical_average.npz"
INTERVAL = WindowConfig().interval_minutes
SLOTS = 1440 // INTERVAL


def weekly_slot(times):
    stamps = pd.DatetimeIndex(np.asarray(times).reshape(-1))
    if stamps.hasnans or not stamps.equals(stamps.floor(f"{INTERVAL}min")):
        raise ValueError("Expected timestamps on the five-minute grid")
    minutes = stamps.hour * 60 + stamps.minute
    return (stamps.day_of_week * SLOTS + minutes // INTERVAL).to_numpy()


def group_means(values, groups, size, minimum):
    grouped = values.groupby(groups)
    means = grouped.mean().where(grouped.count() >= minimum)
    return means.reindex(range(size)).to_numpy()


class HistoricalAverage:
    def __init__(self, min_count=1):
        if type(min_count) is not int or min_count < 1:
            raise ValueError("min_count must be a positive integer")
        self.min_count = min_count

    def fit(self, directory=PROCESSED):
        speeds, mask = load_split("train", directory)
        valid = (mask == 1) & np.isfinite(speeds) & (speeds > 0)
        observed = speeds.where(valid)
        if not valid.any().any():
            raise ValueError("No valid training observations")
        self.sensor_ids = np.asarray(speeds.columns, dtype=str)
        slots = weekly_slot(speeds.index)
        weekly = group_means(observed, slots, 7 * SLOTS, self.min_count)
        daily = group_means(observed, slots % SLOTS, SLOTS, self.min_count)
        sensor = observed.mean().where(observed.count() >= self.min_count).to_numpy()
        global_mean = np.nanmean(observed.to_numpy())
        self.fallback = np.where(np.isfinite(sensor), sensor, global_mean)
        self.fallback_level = np.where(np.isfinite(sensor), 2, 3).astype(np.uint8)
        daily = daily[np.arange(7 * SLOTS) % SLOTS]
        self.table = np.where(np.isfinite(weekly), weekly,
                              np.where(np.isfinite(daily), daily, self.fallback))
        self.level = np.where(np.isfinite(weekly), 0,
                              np.where(np.isfinite(daily), 1, self.fallback_level))
        return self

    def predict(self, target_times, sensor_ids=None, *, return_levels=False):
        """Append a sensor axis to any array of target timestamps."""
        if sensor_ids is not None and not np.array_equal(self.sensor_ids, sensor_ids):
            raise ValueError("Sensor order differs from training")
        slots = weekly_slot(target_times).reshape(np.shape(target_times))
        predictions = self.table[slots]
        return (predictions, self.level[slots]) if return_levels else predictions

    def save(self, path=MODEL):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **vars(self))

    @classmethod
    def load(cls, path=MODEL):
        with np.load(path, allow_pickle=False) as saved:
            model = cls(int(saved["min_count"].item()))
            for key in ("sensor_ids", "table", "level", "fallback", "fallback_level"):
                setattr(model, key, saved[key])
        return model


def persistence(data, model, availability=None, *, return_levels=False):
    """One prediction per origin and sensor, shared across all horizons."""
    if not np.array_equal(data.sensor_ids, model.sensor_ids):
        raise ValueError("Sensor order differs from training")
    visible = data.mask == 1
    if availability is not None:
        available = np.asarray(availability)
        if available.shape not in (visible.shape, model.sensor_ids.shape):
            raise ValueError("Availability must be sensor-wise or timestamp by sensor")
        visible &= available == 1
    visible &= np.isfinite(data.mph) & (data.mph > 0)
    indices = np.arange(len(data.times), dtype=np.int32)[:, None]
    last_seen = np.maximum.accumulate(np.where(visible, indices, -1), axis=0)
    starts = np.asarray(data.starts, dtype=int)[:, None]
    last = last_seen[(starts + data.config.history - 1).ravel()]
    usable = last >= starts
    speeds = np.take_along_axis(data.mph, last.clip(min=0), axis=0)
    values = np.where(usable, speeds, model.fallback)
    levels = np.where(usable, 0, model.fallback_level)
    result = np.broadcast_to(values[:, None, :], (len(starts), data.config.horizon, len(data.sensor_ids)))
    return (result, levels) if return_levels else result
