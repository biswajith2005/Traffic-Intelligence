"""Sensor-wise temporal encoder and direct six-lead speed head."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler

from .config import WindowConfig
from .data_loader import ROOT
from .scaler import SensorScaler

FOLDER = ROOT / "models" / "forecasting"
CHECKPOINT = FOLDER / "gru.pt"
OUTPUT = ROOT / "outputs" / "forecasting" / "gru"
WINDOW = WindowConfig()


@dataclass(frozen=True)
class Architecture:
    hidden: int = 64
    layers: int = 2
    dropout: float = .1
    embedding: int = 8


def calendar(times):
    stamps = pd.DatetimeIndex(np.asarray(times).ravel())
    if stamps.hasnans or not stamps.equals(stamps.floor("5min")):
        raise ValueError("Expected five-minute timestamps")
    clock = (stamps.hour * 60 + stamps.minute) * (2*np.pi/1440)
    day = stamps.day_of_week * (2*np.pi/7)
    return np.column_stack([np.sin(clock), np.cos(clock), np.sin(day), np.cos(day)]).astype("float32")


def channels(values, mask, availability=None):
    visible = (mask == 1) & np.isfinite(values)
    if availability is not None:
        external = np.asarray(availability)
        if external.shape not in (values.shape, values.shape[-1:], values.shape[-2:]):
            raise ValueError("Availability must align with sensors or history")
        visible &= external == 1
    return np.stack([np.where(visible, values, 0), visible], axis=-1).astype("float32")


class WindowDataset(Dataset):
    """Store chronological arrays once and gather a batch by its window indices."""
    def __init__(self, data, device="cpu", availability=None):
        if data.config != WINDOW:
            raise ValueError("Expected the default forecasting grid")
        self.starts = torch.arange(len(data), device=device)
        self.offset = torch.arange(WINDOW.history + WINDOW.horizon, device=device)
        self.x = torch.tensor(channels(data.values, data.mask, availability), device=device)
        self.y = torch.tensor(data.values, device=device)
        self.mask = torch.tensor(data.mask, dtype=torch.bool, device=device)
        self.clock = torch.tensor(calendar(data.times), device=device)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, indices):
        rows = self.starts[indices][..., None] + self.offset
        history, future = rows[..., :WINDOW.history], rows[..., WINDOW.history:]
        return self.x[history], self.clock[future], self.y[future], self.mask[future]

    def loader(self, batch_size, shuffle=False):
        sampler = RandomSampler(self) if shuffle else SequentialSampler(self)
        batches = BatchSampler(sampler, batch_size, drop_last=False)
        return DataLoader(self, sampler=batches, batch_size=None, num_workers=0)


class SensorGRU(nn.Module):
    def __init__(self, sensors, arch=Architecture()):
        super().__init__()
        self.encoder = nn.GRU(2, arch.hidden, arch.layers, batch_first=True,
                              dropout=arch.dropout if arch.layers > 1 else 0.)
        self.embedding = nn.Embedding(sensors, arch.embedding)
        self.head = nn.Sequential(nn.Linear(arch.hidden + arch.embedding + 4*WINDOW.horizon, 64),
                                  nn.ReLU(), nn.Linear(64, WINDOW.horizon))

    def encode(self, x):
        batch, steps, sensors, _ = x.shape
        series = x.transpose(1, 2).reshape(batch*sensors, steps, 2)
        _, hidden = self.encoder(series)
        return hidden[-1].reshape(batch, sensors, -1)

    def forward(self, x, clock):
        encoded = self.encode(x)
        batch, sensors, _ = encoded.shape
        ids = self.embedding.weight.unsqueeze(0).expand(batch, -1, -1)
        dates = clock.flatten(1)[:, None].expand(-1, sensors, -1)
        delta = self.head(torch.cat([encoded, ids, dates], dim=-1))
        return delta.transpose(1, 2) + x[:, -1:, :, 0]


class GRUForecast:
    def __init__(self, model, scaler):
        self.model = model.eval()
        self.scaler = scaler

    @classmethod
    def load(cls, path=CHECKPOINT, device="cpu"):
        state = torch.load(path, map_location="cpu", weights_only=True)
        scaler = SensorScaler(np.array(state["ids"]), np.array(state["mean"]), np.array(state["scale"]))
        model = SensorGRU(len(scaler.sensor_ids), Architecture(**state["architecture"]))
        model.load_state_dict(state["weights"])
        return cls(model.to(device), scaler)

    @torch.inference_mode()
    def predict(self, history_mph, mask, sensor_ids, forecast_times, availability=None, batch_size=32):
        if not np.array_equal(sensor_ids, self.scaler.sensor_ids):
            raise ValueError("Sensor order differs from training")
        speeds, mask = np.asarray(history_mph), np.asarray(mask)
        times = np.asarray(forecast_times, dtype="datetime64[ns]")
        if speeds.shape != (len(speeds), WINDOW.history, len(sensor_ids)) or mask.shape != speeds.shape:
            raise ValueError("Expected matching batch by history by sensor arrays")
        if times.shape != (len(speeds), WINDOW.horizon) or not np.all(
                np.diff(times, axis=1) == np.timedelta64(WINDOW.interval_minutes, "m")):
            raise ValueError("Expected six consecutive forecast timestamps per window")
        if batch_size < 1:
            raise ValueError("Invalid batch size")
        device = next(self.model.parameters()).device
        result = np.empty((*times.shape, len(sensor_ids)), dtype=np.float32)
        external = None if availability is None else np.asarray(availability)
        for first in range(0, len(speeds), batch_size):
            sl = slice(first, first + batch_size)
            available = external[sl] if external is not None and external.ndim == 3 else external
            z = self.scaler.transform(speeds[sl])
            inputs = channels(z, mask[sl], available)
            dates = calendar(times[sl]).reshape(len(inputs), WINDOW.horizon, 4)
            pred = self.model(torch.as_tensor(inputs, device=device), torch.as_tensor(dates, device=device))
            result[sl] = self.scaler.inverse_transform(pred.cpu().numpy())
        return result
