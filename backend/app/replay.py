"""Read-only METR-LA validation windows. Playback position belongs to the client."""
from pathlib import Path

import numpy as np

from src.forecasting.scaler import SensorScaler
from src.forecasting.sequences import ForecastSequences

from .config import SCALER, VALIDATION
from .schemas import ReplayFrame, ReplayMetadata, SensorCatalog


class Replay:
    def __init__(self, root: Path, catalog: SensorCatalog):
        scaler = SensorScaler.load(root / SCALER)
        data = ForecastSequences("validation", scaler, directory=(root / VALIDATION).parent)
        ids = [sensor.sensor_id for sensor in catalog.sensors]
        if data.sensor_ids.tolist() != ids or len(data) != 3411:
            raise ValueError("Unexpected validation layout")
        if not np.isin(data.mask, [0, 1]).all():
            raise ValueError("Invalid observation mask")
        observed = data.mph[data.mask == 1]
        if not (np.isfinite(observed) & (observed > 0)).all():
            raise ValueError("Invalid observed speed")
        self.data = data
        offset = data.config.history - 1
        self.metadata = ReplayMetadata(
            window_count=len(data), history_steps=data.config.history,
            interval_minutes=data.config.interval_minutes, sensor_ids=ids,
            first_origin=data.times[data.starts[0] + offset].astype("datetime64[s]").item(),
            last_origin=data.times[data.starts[-1] + offset].astype("datetime64[s]").item(),
        )

    def history(self, index: int):
        data = self.data
        if not 0 <= index < len(data):
            raise IndexError("Replay index outside validation range")
        start = data.starts[index]
        # Slice history directly so the sequence's future target fields are never fetched.
        history = slice(start, start + data.config.history)
        return data.times[history], data.mph[history], data.mask[history]

    def frame(self, index: int, availability: list[bool] | None = None) -> ReplayFrame:
        timestamps, mph, observed = self.history(index)
        times = timestamps.astype("datetime64[s]").tolist()
        mask = observed.astype(bool)
        if availability is not None:
            mask &= availability
        speeds = np.where(mask, mph, None)
        return ReplayFrame(window_index=index, origin=times[-1], timestamps=times,
                           sensor_ids=self.metadata.sensor_ids, speeds_mph=speeds.tolist(),
                           observation_mask=mask.tolist())
