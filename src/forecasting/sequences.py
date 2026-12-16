"""Indexed forecasting windows, one chronological split at a time."""
from dataclasses import dataclass

import numpy as np

from .config import WindowConfig
from .preprocess import PROCESSED, load_split
from .scaler import SensorScaler


@dataclass(frozen=True)
class Window:
    inputs: np.ndarray
    input_mask: np.ndarray
    targets: np.ndarray
    target_mask: np.ndarray
    targets_mph: np.ndarray
    input_times: np.ndarray
    origin: np.datetime64
    target_times: np.ndarray
    sensor_ids: np.ndarray


class ForecastSequences:
    """Read-only windows. Score only cells where target_mask equals one."""

    def __init__(self, split, scaler, config=WindowConfig(), directory=PROCESSED):
        if split not in ("train", "validation", "test"):
            raise ValueError("Unknown split")
        speeds, mask = load_split(split, directory)
        self.sensor_ids = np.asarray(speeds.columns, dtype=str)
        if not np.array_equal(self.sensor_ids, scaler.sensor_ids):
            raise ValueError("Sensor order differs from training")
        self.times = speeds.index.to_numpy(dtype="datetime64[ns]")
        if not np.all(np.diff(self.times) == np.timedelta64(config.interval_minutes, "m")):
            raise ValueError("Unexpected sampling interval")
        self.mph = speeds.to_numpy()
        self.values = scaler.transform(self.mph)
        self.mask = mask.to_numpy(dtype=np.uint8)
        for array in (self.sensor_ids, self.times, self.mph, self.values, self.mask):
            array.setflags(write=False)
        self.config = config
        self.starts = range(0, len(speeds) - config.history - config.horizon + 1, config.stride)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = self.starts[index]
        boundary = start + self.config.history
        past = slice(start, boundary)
        future = slice(boundary, boundary + self.config.horizon)
        return Window(self.values[past], self.mask[past], self.values[future],
                      self.mask[future], self.mph[future], self.times[past],
                      self.times[boundary - 1], self.times[future], self.sensor_ids)


def main():
    SensorScaler.fit_training().save()
    scaler = SensorScaler.load()
    for split in ("train", "validation", "test"):
        windows = ForecastSequences(split, scaler)
        print(split, len(windows), "windows")
        if len(windows):
            first = windows[0]
            print("inputs", first.inputs.shape, "targets", first.targets.shape,
                  "first origin", first.origin, "last target", windows[-1].target_times[-1])


if __name__ == "__main__":
    main()
