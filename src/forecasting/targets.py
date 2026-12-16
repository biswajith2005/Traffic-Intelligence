"""METR-LA ground truth independent of any camera or model input masks."""
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .config import TargetConfig, WindowConfig
from .preprocess import PROCESSED, load_split
from .sequences import ForecastSequences, Window

FLOW_PATH = PROCESSED / "free_flow.npz"
UNKNOWN, LOW, MEDIUM, HIGH = -1, 0, 1, 2


@dataclass(frozen=True)
class FreeFlow:
    sensor_ids: np.ndarray
    mph: np.ndarray
    config: TargetConfig = TargetConfig()

    def __post_init__(self):
        if self.mph.ndim != 1 or self.sensor_ids.shape != self.mph.shape:
            raise ValueError("Expected one speed per sensor")
        if not np.all(np.isfinite(self.mph) & (self.mph > 0)):
            raise ValueError("Every sensor needs a finite positive training reference")

    @classmethod
    def fit_training(cls, directory=PROCESSED, config=TargetConfig()):
        speeds, mask = load_split("train", directory)
        observed = speeds.where(mask.eq(1) & np.isfinite(speeds) & speeds.gt(0))
        reference = observed.quantile(config.free_flow_quantile)
        return cls(np.asarray(speeds.columns, dtype=str), reference.to_numpy(), config)

    def save(self, path=FLOW_PATH):
        np.savez(path, sensor_ids=self.sensor_ids, mph=self.mph, **asdict(self.config))

    @classmethod
    def load(cls, path=FLOW_PATH):
        with np.load(path, allow_pickle=False) as data:
            config = TargetConfig(**{k: data[k].item() for k in asdict(TargetConfig())})
            return cls(data["sensor_ids"], data["mph"], config)


def severity_labels(mph, mask, flow):
    if mph.shape != mask.shape or mph.shape[-1:] != flow.mph.shape:
        raise ValueError("Speed, mask and reference dimensions disagree")
    valid = (mask == 1) & np.isfinite(mph) & (mph > 0)
    return classify_ratios(mph / flow.mph, valid, flow.config)


def classify_ratios(ratio, valid, config):
    labels = np.full(ratio.shape, UNKNOWN, dtype=np.int8)
    labels[valid] = HIGH
    labels[valid & (ratio >= config.medium_ratio)] = MEDIUM
    labels[valid & (ratio >= config.low_ratio)] = LOW
    return labels


def remaining_duration(states, interval_minutes):
    """Scan one split backwards. Missing readings break recovery evidence."""
    minutes = np.full(states.shape, np.nan, dtype=np.float32)
    censored = np.zeros(states.shape, dtype=bool)
    if len(states):
        censored[-1] = states[-1] >= MEDIUM
    for i in range(len(states) - 2, -1, -1):
        active = states[i] >= MEDIUM
        censored[i] = active & censored[i + 1]
        next_minutes = np.where(states[i + 1] == LOW, 0, minutes[i + 1])
        minutes[i, active] = next_minutes[active] + interval_minutes
    return minutes, censored


def warning_labels(origin, future):
    """Future has time on axis zero. Other axes match origin."""
    eligible = (origin == LOW) | (origin == MEDIUM)
    confirmed = (future == HIGH).any(axis=0)
    valid = eligible & (confirmed | (future != UNKNOWN).all(axis=0))
    return np.where(valid, confirmed, UNKNOWN).astype(np.int8), valid, eligible


@dataclass(frozen=True)
class TargetWindow(Window):
    origin_severity: np.ndarray
    severity: np.ndarray
    severity_valid: np.ndarray
    duration_minutes: np.ndarray
    duration_valid: np.ndarray
    duration_censored: np.ndarray
    warning: np.ndarray
    warning_valid: np.ndarray
    warning_eligible: np.ndarray


class TargetSequences(ForecastSequences):
    def __init__(self, split, scaler, flow, config=WindowConfig(), directory=PROCESSED):
        super().__init__(split, scaler, config, directory)
        if not np.array_equal(self.sensor_ids, flow.sensor_ids):
            raise ValueError("Free-flow sensor order differs from split")
        self.states = severity_labels(self.mph, self.mask, flow)
        self.minutes, self.censored = remaining_duration(self.states, config.interval_minutes)
        for array in (self.states, self.minutes, self.censored):
            array.setflags(write=False)

    def __getitem__(self, index):
        window = super().__getitem__(index)
        t = self.starts[index] + self.config.history - 1
        future = self.states[t + 1:t + 1 + self.config.horizon]
        warning, valid, eligible = warning_labels(self.states[t], future)
        return TargetWindow(**vars(window), origin_severity=self.states[t],
                            severity=future, severity_valid=future != UNKNOWN,
                            duration_minutes=self.minutes[t], duration_valid=np.isfinite(self.minutes[t]),
                            duration_censored=self.censored[t], warning=warning,
                            warning_valid=valid, warning_eligible=eligible)
