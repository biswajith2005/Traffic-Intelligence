from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .schemas import Algorithm

Failure = Literal["single", "multiple", "important", "fixed25", "fixed50", "fixed75",
                  "fixed100", "dropout", "intermittent"]
Group = Literal["overall", "visible", "hidden"]
Seed = Annotated[int, Field(ge=0, le=2**32 - 1, strict=True)]


class Experiment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    budget: int = Field(ge=0, le=20700)
    start: int = Field(ge=0, le=3410)
    windows: int = Field(ge=1, le=72)
    seeds: list[Seed] = Field(min_length=2, max_length=5)
    scenarios: list[Failure] = Field(min_length=1, max_length=9)
    multiple: int = Field(default=2, ge=2, le=207)
    dropout_pct: int = Field(default=25, ge=1, le=99)
    burst_pct: int = Field(default=4, ge=1, le=99)
    burst_steps: int = Field(default=8, ge=1, le=24)

    @property
    def runs(self):
        return 3 * len(self.seeds) * (1 + len(self.scenarios))

    @model_validator(mode="after")
    def limits(self):
        if self.start + self.windows > 3411 or self.windows * self.runs > 2160:
            raise ValueError("Outside validation or over 2160 origin evaluations")
        if len(set(self.seeds)) != len(self.seeds) or len(set(self.scenarios)) != len(self.scenarios):
            raise ValueError("Use distinct seeds and scenarios")
        return self


class Scores(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    group: Group
    sensor_origins: int
    observed_origins: int
    speed_targets: int
    speed_predictions: int
    speed_coverage: float | None
    mae_mph: float | None
    rmse_mph: float | None
    severity_macro_f1: float | None
    high_targets: int
    high_recall: float | None
    known_outcomes: int
    positive_events: int
    warning_predictions: int
    warning_coverage: float | None
    warning_precision: float | None
    warning_recall: float | None
    hits: int
    false_alarms: int
    false_already_high: int
    unresolved_alerts: int
    false_per_1000: float | None
    episodes: int
    detected: int
    episode_recall: float | None
    mean_lead_minutes: float | None
    median_lead_minutes: float | None
    duplicates: int
    completed: int
    censored: int
    unknown_duration: int
    duration_predictions: int
    duration_coverage: float | None
    duration_mae_minutes: float | None


class Run(BaseModel):
    algorithm: Algorithm
    scenario: Failure | Literal["intact"]
    seed: Seed
    selected_ids: list[str]
    online_bits: list[str]
    failed_site_steps: int
    fallback_windows: int
    scores: list[Scores]


class Report(BaseModel):
    dataset: Literal["METR-LA validation"] = "METR-LA validation"
    experiment: Experiment
    sensor_ids: list[str]
    first_history: datetime
    first_origin: datetime
    last_origin: datetime
    last_speed_target: datetime
    interval_minutes: int = 5
    horizons: int = 6
    runs: list[Run]


class Job(BaseModel):
    id: str
    state: Literal["running", "completed", "failed"] = "running"
    total: int
    completed: int = 0
    report: Report | None = None
