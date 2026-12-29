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


class FrameRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    window_index: int = Field(ge=0, strict=True)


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
