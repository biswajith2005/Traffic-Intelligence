"""Visible and latent-state onset probabilities from frozen traffic features."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
import torch
from torch import nn

from .congestion_severity import CLASSES
from .gru_attention_model import AttentionForecast
from .gru_model import calendar, channels
from .severe_probability import GRID, LIMIT, MODELS, ROOT
from .targets import FreeFlow, HIGH, severity_labels
from .train_gru_attention_dropout import CHECKPOINT as BACKBONE

OUTPUT = ROOT/"outputs"/"forecasting"/"coverage_aware_probability"
CHECKPOINT = MODELS/"coverage_aware_probability.pt"
WIDTH = 64 + 8 + 12*2 + 6 + 4 + 4


def head():
    return nn.Sequential(nn.Linear(WIDTH, 48), nn.ReLU(), nn.Linear(48, 16),
                         nn.ReLU(), nn.Linear(16, 1))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def combine(state, high, onset, live):
    """Return P(High now), P(future High | non-High now), P(non-High now and future High)."""
    observed = state >= 0
    q = np.where(observed, state == HIGH, high)
    c = np.where(state == HIGH, np.nan, onset)
    joint = np.where(state == HIGH, 0., (1-q)*c)
    result = np.where(live, q, np.nan), np.where(live, c, np.nan), np.where(live, joint, np.nan)
    for probability, required in zip(result, (live, live & (state != HIGH), live)):
        if not np.array_equal(np.isfinite(probability), required) or np.any(
                (probability < 0) | (probability > 1)):
            raise ValueError("Invalid probability")
    return result


def sigmoid(z, params):
    slope, offset = params
    return expit(z.astype(float)*slope + offset)


class CoverageProbability:
    def __init__(self, device="cpu"):
        self.device = device
        self.forecast = AttentionForecast.load(path=BACKBONE, device=device)
        self.encoder = self.forecast.model.eval().requires_grad_(False)
        self.flow = FreeFlow.load()
        if not np.array_equal(self.forecast.scaler.sensor_ids, self.flow.sensor_ids):
            raise ValueError("Free flow and encoder orders differ")
        self.heads = nn.ModuleDict({name: head() for name in ("state", "onset")}).to(device)
        self.calibration = {}

    def save(self, path=CHECKPOINT):
        torch.save(dict(weights=self.heads.state_dict(), calibration=self.calibration,
                        flow=self.flow.mph.tolist(), ids=self.flow.sensor_ids.tolist(),
                        backbone=digest(BACKBONE)), path)

    @classmethod
    def load(cls, path=CHECKPOINT, device="cpu"):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(device)
        if (saved["backbone"] != digest(BACKBONE) or
                not np.array_equal(saved["flow"], model.flow.mph) or
                not np.array_equal(saved["ids"], model.flow.sensor_ids)):
            raise ValueError("Incompatible frozen assets")
        model.heads.load_state_dict(saved["weights"])
        model.heads.eval()
        model.calibration = saved["calibration"]
        return model

    @torch.no_grad()
    def features(self, history_mph, mask, sensor_ids, origins, availability=None):
        dates = pd.DatetimeIndex(origins)
        x, original = np.asarray(history_mph), np.asarray(mask)
        if not np.array_equal(sensor_ids, self.flow.sensor_ids):
            raise ValueError("Sensor order mismatch")
        if x.shape != (len(dates), GRID.history, len(sensor_ids)) or original.shape != x.shape:
            raise ValueError("Expected aligned (batch, history, sensor) arrays")
        ext = np.ones(len(sensor_ids)) if availability is None else np.asarray(availability)
        if ext.shape not in (x.shape, x.shape[1:], x.shape[2:]) or not np.isin(ext, [0, 1]).all():
            raise ValueError("Invalid availability")
        enabled = np.broadcast_to(ext == 1, x.shape)
        visible = enabled & (original == 1) & np.isfinite(x) & (x > 0)
        safe = np.where(visible, x, 0.)
        state = severity_labels(safe[:, -1], visible[:, -1], self.flow)
        scale = self.forecast.scaler
        inputs = channels(scale.transform(safe), visible)
        times = dates.to_numpy()[:, None] + np.arange(1, GRID.horizon+1)*np.timedelta64(GRID.interval_minutes, "m")
        clock = calendar(times).reshape(len(x), GRID.horizon, 4)
        # Capture the exact context used by the frozen speed head.
        context = []
        handle = self.encoder.cross_sensor.register_forward_hook(lambda m, args, out: context.append(out))
        try:
            forecast = self.encoder(torch.as_tensor(inputs, device=self.device),
                                    torch.as_tensor(clock, device=self.device))
        finally:
            handle.remove()
        mph = scale.inverse_transform(forecast.cpu().numpy())
        flow = self.flow.mph
        shape = state.shape
        coverage = visible.any(axis=1).mean(axis=1)
        live = np.broadcast_to(coverage[:, None] > 0, shape)
        parts = [context[0].cpu().numpy(),
                 np.broadcast_to(self.encoder.embedding.weight.detach().cpu().numpy(), (*shape, 8)),
                 (safe/flow).transpose(0, 2, 1), visible.transpose(0, 2, 1),
                 (mph/flow).transpose(0, 2, 1),
                 np.broadcast_to(calendar(dates)[:, None], (*shape, 4)),
                 np.broadcast_to(flow/65, shape)[..., None], visible[:, -1, :, None],
                 visible.mean(axis=1)[..., None], np.broadcast_to(coverage[:, None], shape)[..., None]]
        features = np.concatenate(parts, axis=-1, dtype=np.float32, casting="unsafe")
        return features, state, enabled[:, -1], live, mph, times

    @torch.inference_mode()
    def estimate(self, history_mph, mask, sensor_ids, origins, availability=None):
        x, state, enabled, live, mph, times = self.features(history_mph, mask, sensor_ids,
                                                           origins, availability)
        features = torch.as_tensor(x, device=self.device)
        z, u = (self.heads[k](features).squeeze(-1).cpu().numpy() for k in ("state", "onset"))
        high = sigmoid(z, self.calibration["state"])
        onset = np.where(state >= 0, sigmoid(u, self.calibration["observed"]),
                         sigmoid(u, self.calibration["estimated"]))
        probs = combine(state, high, onset, live)
        raw = combine(state, expit(z), expit(u), live)
        return probs, raw, state, enabled, live, mph, times

    def predict(self, history_mph, mask, sensor_ids, origins, availability=None):
        probs, _, state, enabled, live, _, _ = self.estimate(
            history_mph, mask, sensor_ids, origins, availability)
        q, c, joint = probs
        seen = state >= 0
        names = np.array((*CLASSES, "Unknown"))[state]
        uncertainty = np.where(~live, "abstain", np.where(seen, "observed", "latent_state"))
        return pd.DataFrame(dict(sensor_id=np.tile(sensor_ids, len(state)),
            origin=np.repeat(np.asarray(origins), len(sensor_ids)), horizon_minutes=LIMIT,
            availability=np.where(~enabled, "hidden", np.where(seen, "observed", "missing")).ravel(),
            current_state=names.ravel(), state_source=np.where(seen, "observed",
                np.where(live, "estimated", "unknown")).ravel(),
            current_high_probability=q.ravel(), conditional_onset_probability=c.ravel(),
            joint_onset_probability=joint.ravel(), prediction_valid=live.ravel(),
            conditional_valid=np.isfinite(c).ravel(), uncertainty=uncertainty.ravel(),
            source=np.where(live, "frozen_attention_heads", "no_visible_history").ravel()))
