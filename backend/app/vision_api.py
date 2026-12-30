import json
import logging
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from .vision import WEIGHTS, CameraObservation, VideoJob, VideoRequest, VideoSource, recorded, registry, video_path

router = APIRouter(prefix="/api/vision", tags=["Recorded traffic video"])
FILES = {"annotated": ("annotated.mp4", "video/mp4"),
         "features": ("outputs/traffic_congestion_classified.csv", "text/csv"),
         "report": ("report.json", "application/json")}


class VisionService:
    def __init__(self, root: Path):
        self.root = root
        self.directory = root / "outputs/vision_jobs"
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video")
        self.lock = Lock()
        self.active = None

    def sources(self):
        try:
            return registry(self.root)
        except (OSError, KeyError, ValueError) as exc:
            raise HTTPException(503, "Video registry unavailable") from exc

    def source(self, camera_id, playable=True):
        item = next((s for s in self.sources() if s.camera_id == camera_id), None)
        if item is None:
            raise HTTPException(404, "Unknown video source")
        if playable and item.status != "available":
            raise HTTPException(409, "Registered footage unavailable")
        return item

    def submit(self, body):
        source = self.source(body.camera_id)
        if body.start_frame + body.frame_count > source.decodable_frames:
            raise HTTPException(422, "Clip exceeds decodable frame count")
        if not (self.root / WEIGHTS).is_file() or not (self.root / "backend/.vision/ultralytics").is_dir():
            raise HTTPException(503, "Install the isolated vision dependencies and verified YOLO11n weights")
        with self.lock:
            if self.active:
                raise HTTPException(409, "A video job is already running")
            job = VideoJob(id=uuid4().hex, request=body)
            folder = self.directory / job.id
            try:
                folder.mkdir(parents=True)
                (folder / "request.json").write_text(body.model_dump_json(), encoding="utf8")
            except OSError as exc:
                raise HTTPException(503, "Cannot create job directory") from exc
            self.active = job
            self.worker.submit(self.run, job, folder)
            return job.model_copy()

    def run(self, job, folder):
        failure = "Video worker failed. Check the job's worker.log for details."
        try:
            with (folder / "worker.log").open("wb") as log:
                command = [sys.executable, "-B", "-I", "-u", str(self.root / "backend/app/vision_worker.py")]
                with subprocess.Popen(command, cwd=folder, stdout=log, stderr=subprocess.STDOUT,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as child:
                    started = monotonic()
                    try:
                        while child.poll() is None:
                            if monotonic() - started > 1800:
                                failure = "Processing exceeded 30 minutes. Choose a shorter clip."
                                raise TimeoutError(failure)
                            try:
                                child.wait(timeout=.4)
                            except subprocess.TimeoutExpired:
                                progress = folder / "progress"
                                if progress.is_file():
                                    count = int(progress.read_text(encoding="ascii"))
                                    with self.lock:
                                        job.processed = count
                                        job.state = "reporting" if count == job.request.frame_count else "tracking"
                    finally:
                        if child.poll() is None:
                            child.kill()
                    if child.returncode:
                        raise RuntimeError(f"Worker exited with code {child.returncode}")
            result = json.loads((folder / "report.json").read_text(encoding="utf8"))
            observation = CameraObservation.model_validate(result["observation"])
            if (observation.frames != job.request.frame_count or result["request"] != job.request.model_dump()
                    or observation.camera_id != job.request.camera_id
                    or not all((folder / name).stat().st_size for name, _ in FILES.values())):
                raise ValueError("Incomplete video report")
            final = job.model_copy(update=dict(state="completed", processed=observation.frames, observation=observation))
        except Exception:
            logging.getLogger(__name__).exception("Vision job %s failed", job.id)
            final = job.model_copy(update=dict(state="failed", error=failure))
        with self.lock:
            try:
                (folder / "job.json").write_text(final.model_dump_json(), encoding="utf8")
            finally:
                self.active = None

    def get(self, key):
        if len(key) != 32 or any(c not in "0123456789abcdef" for c in key):
            raise HTTPException(404, "Unknown video job")
        with self.lock:
            if self.active and self.active.id == key:
                return self.active.model_copy()
            path = self.directory / key / "job.json"
            if not path.is_file():
                raise HTTPException(404, "Unknown video job")
            return VideoJob.model_validate_json(path.read_bytes())


@router.get("/sources")
def sources(request: Request) -> list[VideoSource]:
    return request.app.state.vision.sources()


@router.get("/sources/{camera_id}/video", response_class=FileResponse, responses={200: {"content": {"video/mp4": {}}}})
def video(camera_id: str, request: Request):
    service = request.app.state.vision
    source = service.source(camera_id)
    return FileResponse(video_path(service.root, source.filename), media_type="video/mp4")


@router.get("/sources/{camera_id}/observations")
def observations(camera_id: str, request: Request) -> list[CameraObservation]:
    service = request.app.state.vision
    try:
        return recorded(service.root, service.source(camera_id, playable=False))
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(503, "Recorded observations unavailable") from exc


@router.post("/jobs", status_code=202)
def start_video(body: VideoRequest, request: Request) -> VideoJob:
    return request.app.state.vision.submit(body)


@router.get("/jobs")
def recent(request: Request) -> list[VideoJob]:
    service = request.app.state.vision
    with service.lock:
        jobs = [service.active.model_copy()] if service.active else []
        paths = sorted(service.directory.glob("*/job.json"), key=lambda path: path.stat().st_mtime, reverse=True)
        for path in paths[:12]:
            try:
                jobs.append(VideoJob.model_validate_json(path.read_bytes()))
            except (ValueError, OSError):
                logging.getLogger(__name__).warning("Skipped unreadable video job %s", path.parent.name)
        return jobs


@router.get("/jobs/{job_id}")
def status(job_id: str, request: Request) -> VideoJob:
    return request.app.state.vision.get(job_id)


@router.get("/jobs/{job_id}/files/{kind}", response_class=FileResponse, responses={
    200: {"content": {"video/mp4": {}, "application/json": {}, "text/csv": {}}}})
def file(job_id: str, kind: Literal["annotated", "features", "report"], request: Request, download: bool = False):
    service = request.app.state.vision
    job = service.get(job_id)
    if job.state != "completed":
        raise HTTPException(409, "Video job has no completed outputs")
    name, mime = FILES[kind]
    path = service.directory / job_id / name
    if not path.is_file():
        raise HTTPException(404, "Job output missing")
    filename = f"{job.request.camera_id}-{job_id[:8]}-{path.name}" if download or kind != "annotated" else None
    return FileResponse(path, media_type=mime, filename=filename)
