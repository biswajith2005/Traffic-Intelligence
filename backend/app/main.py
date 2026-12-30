import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request

from .config import API_VERSION, ROOT, SCALER, TRAIN, VALIDATION
from .forecast_api import router as forecast_router
from .placement_api import optimize, router as placement_router
from .readiness import inspect_artifacts
from .robustness_api import Lab, router as robustness_router
from .vision_api import VisionService, router as vision_router
from .schemas import ArtifactIssue, FrameRequest, Health, ReplayFrame, ReplayMetadata, SensorCatalog, SystemInfo


def create_app(root: Path = ROOT) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        info, catalog = inspect_artifacts(root)
        app.state.info, app.state.catalog = info, catalog
        app.state.replay = None
        app.state.forecasting = None
        app.state.placement = None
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
        if app.state.replay is not None and not any(i.path != TRAIN for i in info.issues):
            try:
                from .forecasting import ForecastService
                app.state.forecasting = ForecastService(app.state.replay)
                info.forecasting_ready = True
            except Exception:
                logging.getLogger(__name__).exception("Frozen stack initialization failed")
                info.issues.append(ArtifactIssue(path="forecasting", reason="unreadable"))
        if catalog and not info.issues:
            try:
                from .placement import PlacementService
                app.state.placement = PlacementService(root, catalog)
                info.placement_ready = True
            except Exception:
                logging.getLogger(__name__).exception("Placement initialization failed")
                info.issues.append(ArtifactIssue(path="placement", reason="unreadable"))
        app.state.lab = Lab(app.state.placement, app.state.forecasting)
        app.state.vision = VisionService(root)
        try:
            yield
        finally:
            app.state.lab.worker.shutdown()
            app.state.vision.worker.shutdown()

    api = FastAPI(title="Traffic Intelligence", version=API_VERSION, lifespan=lifespan)
    api.include_router(forecast_router)
    api.include_router(placement_router)
    api.include_router(robustness_router)
    api.include_router(vision_router)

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
    def replay_frame(body: FrameRequest, request: Request) -> ReplayFrame:
        engine = replay()
        if body.window_index >= engine.metadata.window_count:
            raise HTTPException(422, "Replay index outside validation range")
        availability = optimize(body.placement, request).availability if body.placement else None
        return engine.frame(body.window_index, availability)

    return api


app = create_app()
