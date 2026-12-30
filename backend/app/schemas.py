from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .config import SENSOR_COUNT


class Sensor(BaseModel):
    index: int = Field(ge=0, lt=SENSOR_COUNT)
    sensor_id: str = Field(pattern=r"^[0-9]+$")
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)


class SensorCatalog(BaseModel):
    dataset: Literal["METR-LA"] = "METR-LA"
    count: int = Field(default=SENSOR_COUNT, ge=SENSOR_COUNT, le=SENSOR_COUNT)
    sensors: list[Sensor] = Field(min_length=SENSOR_COUNT, max_length=SENSOR_COUNT)


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    sensors_ready: bool
    artifacts_ready: bool


class ArtifactIssue(BaseModel):
    path: str
    reason: Literal["missing", "unreadable", "checksum_mismatch", "invalid_metadata"]


class SystemInfo(BaseModel):
    api_version: str
    mode: Literal["metadata_only", "historical_replay"] = "metadata_only"
    dataset: Literal["METR-LA"] = "METR-LA"
    sensor_count: int
    freeze_commit: str | None
    verified_files: int
    issues: list[ArtifactIssue]
    video_features_present: bool
    simulated_network_present: bool
    forecasting_ready: bool = False
    placement_ready: bool = False

    def health(self) -> Health:
        return Health(status="degraded" if self.issues else "ok",
                      sensors_ready=self.sensor_count == SENSOR_COUNT,
                      artifacts_ready=not self.issues)


class ReplayMetadata(BaseModel):
    dataset: Literal["METR-LA"] = "METR-LA"
    split: Literal["validation"] = "validation"
    clock: Literal["dataset"] = "dataset"
    speed_unit: Literal["mph"] = "mph"
    window_count: int
    history_steps: int
    interval_minutes: int
    first_origin: datetime
    last_origin: datetime
    sensor_ids: list[str] = Field(min_length=SENSOR_COUNT, max_length=SENSOR_COUNT)


Algorithm = Literal["greedy", "uniform", "random"]


class PlacementSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    budget: int = Field(ge=0, le=2**31 - 1, strict=True)
    algorithm: Algorithm
    seed: int = Field(default=42, ge=0, le=2**32 - 1, strict=True)


class Candidate(Sensor):
    training_observations: int = Field(gt=0)
    importance: float = Field(ge=0, le=1)


class Candidates(BaseModel):
    costs: Literal["simulated_first_year_units"] = "simulated_first_year_units"
    installation: int
    maintenance: int
    candidates: list[Candidate] = Field(min_length=SENSOR_COUNT, max_length=SENSOR_COUNT)


class PlacementMetrics(BaseModel):
    algorithm: Algorithm
    count: int
    installation: int
    maintenance: int
    total: int
    remaining: int = Field(ge=0)
    coverage: float = Field(ge=0, le=1)
    weighted_coverage: float = Field(ge=0, le=1)


class PlacementPlan(BaseModel):
    spec: PlacementSpec
    selected_ids: list[str]
    availability: list[bool] = Field(min_length=SENSOR_COUNT, max_length=SENSOR_COUNT)
    comparison: list[PlacementMetrics]


class FrameRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    window_index: int = Field(ge=0, strict=True)
    placement: PlacementSpec | None = None


Speed = Annotated[float, Field(gt=0, allow_inf_nan=False)]
SpeedRow = Annotated[list[Speed | None], Field(min_length=SENSOR_COUNT, max_length=SENSOR_COUNT)]
MaskRow = Annotated[list[bool], Field(min_length=SENSOR_COUNT, max_length=SENSOR_COUNT)]


class ReplayFrame(BaseModel):
    window_index: int
    origin: datetime
    sensor_ids: list[str] = Field(min_length=SENSOR_COUNT, max_length=SENSOR_COUNT)
    timestamps: list[datetime]
    speeds_mph: list[SpeedRow]
    observation_mask: list[MaskRow]
