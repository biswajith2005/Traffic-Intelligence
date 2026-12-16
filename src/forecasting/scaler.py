"""Per-sensor standardization from observed training speeds."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import SEQUENCES
from .preprocess import PROCESSED, load_split

SCALER_PATH = SEQUENCES / "scaler.npz"


@dataclass(frozen=True)
class SensorScaler:
    sensor_ids: np.ndarray
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit_training(cls, directory=PROCESSED):
        speeds, mask = load_split("train", directory)
        observed = speeds.where(mask.eq(1))
        mean = observed.mean().to_numpy()
        std = observed.std(ddof=0).to_numpy()
        if not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ValueError("Every sensor needs finite observed training data")
        return cls(np.asarray(speeds.columns, dtype=str), mean, np.where(std == 0, 1., std))

    def _check(self, values):
        values = np.asarray(values)
        if values.shape[-1:] != self.mean.shape:
            raise ValueError("Expected all sensors on the last axis")
        return values

    def transform(self, values):
        return ((self._check(values) - self.mean) / self.scale).astype(np.float32)

    def inverse_transform(self, values):
        return self._check(values) * self.scale + self.mean

    def save(self, path=SCALER_PATH):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, sensor_ids=self.sensor_ids, mean=self.mean, scale=self.scale)

    @classmethod
    def load(cls, path=SCALER_PATH):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["sensor_ids"], data["mean"], data["scale"])
