"""Serialized CPU inference over one immutable validation replay."""
from collections import OrderedDict
from threading import Lock

import numpy as np
import pandas as pd
import torch

from examples.member3_forecasting import FrozenStack

from .config import FORECAST_CACHE_SIZE
from .forecast_schemas import ForecastRequest, ForecastResponse
from .replay import Replay


def records(table, ids, origin):
    if not np.array_equal(table.sensor_id, ids) or not (table.origin == origin).all():
        raise ValueError("Misaligned frozen output")
    values = table.drop(columns=["sensor_id", "origin"]).astype(object)
    return values.where(values.notna(), None).to_dict("records")


class ForecastService:
    def __init__(self, replay: Replay):
        torch.set_num_threads(1)
        self.replay = replay
        self.stack = FrozenStack()
        self.cutoff = self.stack.warning.config["primary"]["cuts"][0]
        self._lock = Lock()
        self._cache: OrderedDict[tuple[int, bytes], ForecastResponse] = OrderedDict()

    def predict_batch(self, mph, observed, origins, availability):
        """Share the hook lock with interactive predictions without caching experiment batches."""
        with self._lock:
            return self.stack.predict(mph, observed, self.replay.data.sensor_ids, origins, availability)

    def predict(self, request: ForecastRequest) -> ForecastResponse:
        index = request.window_index
        times, mph, mask = self.replay.history(index)
        enabled = np.broadcast_to(True if request.availability is None else request.availability, mask.shape)
        key = index, np.packbits(enabled).tobytes()
        # The frozen feature extractors install temporary forward hooks during each call.
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            ids = self.replay.data.sensor_ids
            result = self.stack.predict(mph[None], mask[None], ids, times[-1:], enabled)
            response = self._response(index, times[-1], ids, mph[-1], result)
            self._cache[key] = response
            if len(self._cache) > FORECAST_CACHE_SIZE:
                self._cache.popitem(last=False)
            return response

    def _response(self, index, origin, ids, latest, result):
        severity = result["severity"]
        times = result["times"][0]
        horizons = (times - origin) / np.timedelta64(1, "m")
        if not (np.array_equal(result["sensor_ids"], ids) and
                np.array_equal(severity.sensor_ids, ids) and
                np.array_equal(horizons, [5, 10, 15, 20, 25, 30])):
            raise ValueError("Misaligned speed forecast")
        dates = times.astype("datetime64[s]").tolist()
        names = severity.names[0]
        fallback = bool(result["fallback"][0])
        probability, duration, warning = (
            records(result[key], ids, origin) for key in ("probability", "duration", "warning"))
        sensors = []
        for i, sensor_id in enumerate(ids):
            availability = probability[i].pop("availability")
            if not (duration[i].pop("availability") == warning[i].pop("availability") == availability):
                raise ValueError("Inconsistent availability")
            speeds = []
            for h, timestamp in enumerate(dates):
                valid = bool(severity.valid[0, h, i])
                speeds.append(dict(
                    horizon_minutes=int(horizons[h]), timestamp=timestamp,
                    mph=result["mph"][0, h, i] if valid else None,
                    severity=str(names[h, i]), severity_code=int(severity.labels[0, h, i]),
                    speed_ratio=severity.ratios[0, h, i] if valid else None,
                    severity_valid=valid, clipped_for_severity=bool(severity.clipped[0, h, i])))
            sensors.append(dict(sensor_id=str(sensor_id), availability=availability,
                                observed_mph=latest[i] if availability == "observed" else None,
                                speeds=speeds, calibrated=probability[i],
                                duration=duration[i], raw_warning=warning[i]))
        return ForecastResponse(
            window_index=index, origin=pd.Timestamp(origin).to_pydatetime(), fallback=fallback,
            speed_source="historical_average" if fallback else "gru_attention_dropout",
            warning_cutoff=self.cutoff, sensors=sensors)
