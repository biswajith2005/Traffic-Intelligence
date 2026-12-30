from fastapi import APIRouter, HTTPException, Request

from .schemas import Candidates, PlacementPlan, PlacementSpec

router = APIRouter(prefix="/api/placement", tags=["Simulated camera placement"])


def placement_service(request: Request):
    service = request.app.state.placement
    if service is None:
        raise HTTPException(503, "Verified placement inputs unavailable")
    return service


@router.get("/candidates")
def candidates(request: Request) -> Candidates:
    return placement_service(request).catalog


@router.post("/optimize")
def optimize(body: PlacementSpec, request: Request) -> PlacementPlan:
    return placement_service(request).plan(body)
