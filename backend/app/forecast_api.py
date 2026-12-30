import csv
import io
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, Response

from .forecast_schemas import ForecastRequest, ForecastResponse
from .placement_api import optimize

router = APIRouter(prefix="/api/forecast", tags=["Forecasting"])


@router.post("")
def forecast(body: ForecastRequest, request: Request) -> ForecastResponse:
    service = request.app.state.forecasting
    if service is None:
        raise HTTPException(503, "Frozen forecasting unavailable")
    if body.window_index >= service.replay.metadata.window_count:
        raise HTTPException(422, "Replay index outside validation range")
    if body.placement is None:
        return service.predict(body)
    if body.availability is not None:
        raise HTTPException(422, "Provide placement or availability, not both")
    plan = optimize(body.placement, request)
    result = service.predict(ForecastRequest(window_index=body.window_index, availability=plan.availability))
    return result.model_copy(update={"placement": plan.spec})


def csv_export(result: ForecastResponse) -> str:
    document = result.model_dump(mode="json")
    placement = document.pop("placement")
    if placement:
        document.update({f"placement_{k}": v for k, v in placement.items()})
    sensors = document.pop("sensors")
    stream = io.StringIO(newline="")
    writer = None
    for sensor in sensors:
        speeds = sensor.pop("speeds")
        for group in ("calibrated", "duration", "raw_warning"):
            fields = sensor.pop(group)
            sensor.update({f"{group}_{key}": value for key, value in fields.items()})
        for speed in speeds:
            row = document | sensor | speed
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
    return stream.getvalue()


@router.post("/export/{file_type}", response_class=Response, responses={
    200: {"content": {"text/csv": {}, "application/json": {}}}})
def export(file_type: Literal["json", "csv"], body: ForecastRequest, request: Request) -> Response:
    result = forecast(body, request)
    filename = f"metr-la-validation-{result.window_index}.{file_type}"
    return Response(
        content=csv_export(result) if file_type == "csv" else result.model_dump_json(),
        media_type="text/csv" if file_type == "csv" else "application/json",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'})
