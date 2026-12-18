"""Cross-sensor GRU and common inference fallback for coverage experiments."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .gru_model import Architecture, FOLDER, GRUForecast, OUTPUT as BASE_OUTPUT, SensorGRU, channels
from .historical_average import HistoricalAverage
from .masked_attention import MaskedAttention
from .congestion_severity import predict_severity
from .scaler import SensorScaler

CHECKPOINT = FOLDER / "gru_attention.pt"
OUTPUT = BASE_OUTPUT.parent / "gru_attention"


@dataclass(frozen=True)
class AttentionConfig(Architecture):
    heads: int = 4
    attention_dropout: float = .1


class AttentionGRU(SensorGRU):
    def __init__(self, sensors, arch=AttentionConfig()):
        super().__init__(sensors, arch)
        self.identity = nn.Linear(arch.embedding, arch.hidden)
        self.cross_sensor = MaskedAttention(arch.hidden, arch.heads, arch.attention_dropout)

    def forward(self, x, clock):
        visible = x[..., 1] == 1
        speed = x[..., 0].masked_fill(~visible, 0.)
        encoded = self.encode(torch.stack((speed, visible), dim=-1))
        ids = self.embedding.weight
        context = self.cross_sensor(encoded + self.identity(ids), visible.any(dim=1))
        batch, sensors, _ = context.shape
        dates = clock.flatten(1)[:, None].expand(-1, sensors, -1)
        features = torch.cat((context, ids.expand(batch, -1, -1), dates), dim=-1)
        return self.head(features).transpose(1, 2) + speed[:, -1:, :]


class AttentionForecast(GRUForecast):
    def predict_severity(self, history_mph, mask, sensor_ids, forecast_times, flow,
                         availability=None, batch_size=32):
        speeds = self.predict(history_mph, mask, sensor_ids, forecast_times,
                              availability, batch_size)
        return predict_severity(speeds, sensor_ids, flow, forecast_times)

    def __init__(self, model, scaler, fallback):
        super().__init__(model, scaler)
        self.fallback = fallback

    @classmethod
    def load(cls, path=CHECKPOINT, device="cpu", fallback=None):
        state = torch.load(path, map_location="cpu", weights_only=True)
        scaler = SensorScaler(np.array(state["ids"]), np.array(state["mean"]), np.array(state["scale"]))
        model = AttentionGRU(len(scaler.sensor_ids), AttentionConfig(**state["architecture"]))
        model.load_state_dict(state["weights"])
        return cls(model.to(device), scaler, fallback if fallback is not None else HistoricalAverage.load())

    def predict(self, history_mph, mask, sensor_ids, forecast_times, availability=None,
                batch_size=32, *, return_fallback=False):
        predictions = super().predict(history_mph, mask, sensor_ids, forecast_times,
                                      availability, batch_size).astype(np.float64)
        used = np.zeros(len(predictions), dtype=bool)
        external = None if availability is None else np.asarray(availability)
        for start in range(0, len(predictions), batch_size):
            sl = slice(start, start + batch_size)
            available = external[sl] if external is not None and external.ndim == 3 else external
            visible = channels(np.asarray(history_mph)[sl], np.asarray(mask)[sl], available)[..., 1]
            used[sl] = ~visible.any(axis=(1, 2))
        if used.any():
            predictions[used] = self.fallback.predict(np.asarray(forecast_times)[used], sensor_ids)
        return (predictions, used) if return_fallback else predictions
