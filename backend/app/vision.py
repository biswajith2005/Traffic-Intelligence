"""Video-relative observations. No sensor mapping or physical speed conversion."""
import csv
import hashlib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

WEIGHTS = "models/vision/yolo11n.pt"
WEIGHT_HASH = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
ROAD_HASH = "491eaa968a8c2fa8df016b02d3973301ff201ba87bdb5a3539504cc7cf7ac071"
CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


class Rectangle(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    left: int = Field(ge=0, le=95)
    top: int = Field(ge=0, le=95)
    right: int = Field(ge=5, le=100)
    bottom: int = Field(ge=5, le=100)

    @model_validator(mode="after")
    def validate_area(self):
        if self.right - self.left < 5 or self.bottom - self.top < 5:
            raise ValueError("Select at least 5% of each image dimension")
        return self


class VideoRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    camera_id: str = Field(pattern=r"^Road_[0-9]{2}$")
    start_frame: int = Field(ge=0, le=1000000)
    frame_count: int = Field(ge=1, le=3000)
    roi: Rectangle | None = None


class VideoSource(BaseModel):
    camera_id: str | None
    filename: str
    fps: float | None
    frames: int | None
    decodable_frames: int | None
    duration_seconds: float | None
    width: int | None
    height: int | None
    status: Literal["available", "invalid", "missing"]


class CameraObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    schema_version: Literal["camera.v1"] = "camera.v1"
    camera_id: str
    video_filename: str
    provenance: Literal["recorded", "processed"]
    clock: Literal["video_seconds"] = "video_seconds"
    start_seconds: float
    end_seconds: float
    frames: int
    mean_vehicles: float
    peak_vehicles: int
    crossings: dict[str, int]
    total_crossings: int
    occupancy_estimate_pct: float
    speed_samples: int
    mean_speed_px_s: float | None
    median_speed_px_s: float | None
    motion_compensated: bool
    queue_observations: int | None
    max_queue_vehicles: int | None
    max_queue_pixels: float | None
    congestion_frames: dict[str, int]
    heuristic_congestion: Literal["Low", "Medium", "High", "Tie"]


class VideoJob(BaseModel):
    id: str
    request: VideoRequest
    state: Literal["starting", "tracking", "reporting", "completed", "failed"] = "starting"
    processed: int = 0
    error: str | None = None
    observation: CameraObservation | None = None


def video_path(root: Path, name: str):
    directory = (root / "data/videos").resolve()
    path = directory / name
    if (not name or name != path.name or path.suffix.lower() != ".mp4"
            or path.resolve().parent != directory or path.is_symlink()):
        raise ValueError("Invalid registered video path")
    return path


def registry(root):
    with (root / "outputs/camera_registry.csv").open(encoding="utf-8-sig", newline="") as stream:
        sources = []
        for row in csv.DictReader(stream):
            path = video_path(root, row["video_filename"])
            valid = row["status"] == "READABLE" and bool(row["camera_id"])
            status = "available" if valid else "invalid"
            if valid and (not path.is_file() or not path.stat().st_size):
                status = "missing"
            decodable = int(row["total_frames"]) if status == "available" else None
            if status == "available" and row["camera_id"] == "Road_01":
                # Sequential OpenCV decode verified 2,647 frames for this exact file.
                with path.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != ROAD_HASH:
                        status, decodable = "invalid", None
                    else:
                        decodable = min(decodable, 2647)
            sources.append(VideoSource(camera_id=row["camera_id"] or None, filename=path.name,
                decodable_frames=decodable,
                fps=row["fps"] or None, frames=row["total_frames"] or None,
                duration_seconds=row["duration_seconds"] or None, width=row["width"] or None,
                height=row["height"] or None, status=status))
        return sources


def recorded(root, source):
    observations = []
    with (root / "outputs/final_traffic_feature_table.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["camera_id"] != source.camera_id or row["video_filename"] != source.filename:
                continue
            counts = {k: int(row[k + "_upward"]) + int(row[k + "_downward"]) for k in CLASSES.values()}
            if sum(counts.values()) != int(row["total_crossings"]):
                raise ValueError("Recorded crossings disagree")
            observations.append(CameraObservation(
                camera_id=source.camera_id, video_filename=source.filename, provenance="recorded",
                start_seconds=row["window_start_seconds"], end_seconds=row["window_end_seconds"],
                frames=row["frames_analyzed"], mean_vehicles=row["average_total_vehicles"],
                peak_vehicles=row["maximum_total_vehicles"], crossings=counts, total_crossings=row["total_crossings"],
                occupancy_estimate_pct=row["average_occupancy_percent"], speed_samples=row["speed_estimate_count"],
                mean_speed_px_s=row["average_speed_pixels_per_second"] or None,
                median_speed_px_s=row["median_speed_pixels_per_second"] or None,
                motion_compensated=True, queue_observations=row["queue_observation_count"] or None,
                max_queue_vehicles=row["maximum_queue_vehicle_count"] or None,
                max_queue_pixels=row["maximum_queue_length_pixels"] or None,
                congestion_frames={k: int(row[k.lower() + "_congestion_frames"]) for k in ("Low","Medium","High")},
                heuristic_congestion=row["dominant_congestion_level"]))
    return observations
