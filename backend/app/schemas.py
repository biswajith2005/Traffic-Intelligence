from typing import Literal

from pydantic import BaseModel, Field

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
    mode: Literal["metadata_only"] = "metadata_only"
    dataset: Literal["METR-LA"] = "METR-LA"
    sensor_count: int
    freeze_commit: str | None
    verified_files: int
    issues: list[ArtifactIssue]
    video_features_present: bool
    simulated_network_present: bool

    def health(self) -> Health:
        return Health(status="degraded" if self.issues else "ok",
                      sensors_ready=self.sensor_count == SENSOR_COUNT,
                      artifacts_ready=not self.issues)
