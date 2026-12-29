from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException

from .config import API_VERSION, ROOT
from .readiness import inspect_artifacts
from .schemas import Health, SensorCatalog, SystemInfo


def create_app(root: Path = ROOT) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.info, app.state.catalog = inspect_artifacts(root)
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

    return api


app = create_app()
