import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException

from .config import API_VERSION, ROOT, SCALER, VALIDATION
from .readiness import inspect_artifacts
from .schemas import ArtifactIssue, FrameRequest, Health, ReplayFrame, ReplayMetadata, SensorCatalog, SystemInfo


def create_app(root: Path = ROOT) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        info, catalog = inspect_artifacts(root)
        app.state.info, app.state.catalog = info, catalog
        app.state.replay = None
        blocked = any(issue.path in (SCALER, VALIDATION) or issue.path.startswith("src/forecasting/")
                      for issue in info.issues)
        if catalog and not blocked:
            try:
                from .replay import Replay
                app.state.replay = Replay(root, catalog)
                info.mode = "historical_replay"
            except (ImportError, OSError, ValueError, KeyError):
                logging.getLogger(__name__).exception("Could not initialize validation replay")
                info.issues.append(ArtifactIssue(path="replay", reason="unreadable"))
        yield

    api = FastAPI(title="Traffic Intelligence", version=API_VERSION, lifespan=lifespan)

    @api.get("/api/health")
    def health() -> Health:
        return api.state.info.health()

    @api.get("/api/system")
    def system() -> SystemInfo:
        return api.state.info

    @api.get("/api/sensors", responses={503: {"description": "Sensor metadata unavailable"}})
    def sensors() -> SensorCatalog:
        if api.state.catalog is None:
            raise HTTPException(503, "Verified METR-LA sensor metadata unavailable")
        return api.state.catalog

    def replay():
        if api.state.replay is None:
            raise HTTPException(503, "Validation replay unavailable")
        return api.state.replay

    @api.get("/api/replay/metadata")
    def replay_metadata() -> ReplayMetadata:
        return replay().metadata

    @api.post("/api/replay/frame")
    def replay_frame(request: FrameRequest) -> ReplayFrame:
        engine = replay()
        if request.window_index >= engine.metadata.window_count:
            raise HTTPException(422, "Replay index outside validation range")
        return engine.frame(request.window_index)

    return api


app = create_app()
