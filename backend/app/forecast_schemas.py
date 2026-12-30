from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field, FiniteFloat, StrictBool

from .config import SENSOR_COUNT
from .schemas import FrameRequest, PlacementSpec

Visibility = Annotated[list[StrictBool], Field(min_length=SENSOR_COUNT, max_length=SENSOR_COUNT)]
Schedule = Annotated[list[Visibility], Field(min_length=12, max_length=12)]
Probability = Annotated[float, Field(ge=0, le=1)]
Severity = Literal["Low", "Medium", "High", "Unknown"]


class ForecastRequest(FrameRequest):
    availability: Visibility | Schedule | None = None


class SpeedPrediction(BaseModel):
    horizon_minutes: Literal[5, 10, 15, 20, 25, 30]
    timestamp: datetime
    mph: FiniteFloat | None
    severity: Severity
    severity_code: Literal[-1, 0, 1, 2]
    speed_ratio: FiniteFloat | None
    severity_valid: bool
    clipped_for_severity: bool


class Estimate(BaseModel):
    prediction_valid: bool
    source: str
    uncertainty: str


class Onset(Estimate):
    horizon_minutes: Literal[30]
    state_source: Literal["observed", "estimated", "unknown"]
    current_state: str
    current_high_probability: Probability | None
    conditional_onset_probability: Probability | None
    joint_onset_probability: Probability | None


class CalibratedProbability(Onset):
    conditional_valid: bool


class RawWarning(Onset):
    variant: Literal["raw"]
    warning_score: Probability | None
    threshold: Probability | None
    warning_status: Literal["early_warning", "already_severe", "no_warning", "insufficient_data"]


class Duration(Estimate):
    observed_severity: Severity
    congestion_status: Literal["observed_low", "observed_active", "estimated_active",
                               "estimated_inactive", "unknown"]
    congestion_probability: Probability | None
    conditional_minutes: Annotated[FiniteFloat, Field(ge=0)] | None
    conditional_recovery: datetime | None
    state_valid: bool


class SensorForecast(BaseModel):
    sensor_id: str
    availability: Literal["observed", "missing", "hidden"]
    observed_mph: FiniteFloat | None
    speeds: list[SpeedPrediction] = Field(min_length=6, max_length=6)
    calibrated: CalibratedProbability
    duration: Duration
    raw_warning: RawWarning


class ForecastResponse(BaseModel):
    placement: PlacementSpec | None = None
    dataset: Literal["METR-LA"] = "METR-LA"
    split: Literal["validation"] = "validation"
    window_index: int
    origin: datetime
    speed_source: Literal["gru_attention_dropout", "historical_average"]
    fallback: bool
    warning_cutoff: Literal[0.119]
    sensors: list[SensorForecast] = Field(min_length=SENSOR_COUNT, max_length=SENSOR_COUNT)
