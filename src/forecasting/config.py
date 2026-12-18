from dataclasses import dataclass

from .preprocess import PROCESSED

SEQUENCES = PROCESSED / "sequences"
RANDOM_SEED = 42


@dataclass(frozen=True)
class TargetConfig:
    free_flow_quantile: float = 0.95
    low_ratio: float = 0.75
    medium_ratio: float = 0.50

    def __post_init__(self):
        if not 0 < self.free_flow_quantile <= 1:
            raise ValueError("Invalid free-flow quantile")
        if not 0 < self.medium_ratio < self.low_ratio <= 1:
            raise ValueError("Expected increasing positive speed ratio thresholds up to one")


@dataclass(frozen=True)
class WindowConfig:
    history: int = 12
    horizon: int = 6
    interval_minutes: int = 5
    stride: int = 1

    def __post_init__(self):
        for value in (self.history, self.horizon, self.interval_minutes, self.stride):
            if type(value) is not int or value < 1:
                raise ValueError("Window parameters must be positive integers")
