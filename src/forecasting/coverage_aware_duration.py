"""Conditional time to Low with observed or uncertain Medium-or-High state."""
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .congestion_duration import DELTA, MODELS, OUTPUT as BASE_OUTPUT
from .congestion_severity import CLASSES
from .coverage_aware_probability import BACKBONE, WIDTH, CoverageProbability, digest, sigmoid
from .targets import LOW, MEDIUM, UNKNOWN

CHECKPOINT = MODELS / "coverage_aware_duration.pt"
OUTPUT = BASE_OUTPUT.parent / "coverage_aware_duration"


def network(outputs=1):
    return nn.Sequential(nn.Linear(WIDTH, 96), nn.ReLU(), nn.Linear(96, 48),
                         nn.ReLU(), nn.Linear(48, outputs))


def duration_point(output, loss):
    if loss == "lognormal":
        return 60 * output[..., 0].exp().clamp_min(DELTA/60)
    return DELTA + 60 * F.softplus(output[..., 0])


def conditional(state, live, probability, minutes):
    q = np.where(live, np.where(state == UNKNOWN, probability, state >= MEDIUM), np.nan)
    valid = live & (state != LOW)
    if (not np.all((q[live] >= 0) & (q[live] <= 1)) or
            not np.all(np.isfinite(minutes[valid]) & (minutes[valid] >= DELTA))):
        raise ValueError("Invalid state probability or duration")
    return q, np.where(valid, minutes, np.nan)


class CoverageDuration:
    def __init__(self, device="cpu", loss="mae"):
        self.device = device
        self.extractor = CoverageProbability(device)
        self.flow = self.extractor.flow
        self.state_head = network().to(device)
        self.duration_head = network(2 if loss == "lognormal" else 1).to(device)
        self.loss = loss
        self.calibration = (1., 0.)

    def save(self, path=CHECKPOINT):
        torch.save(dict(state=self.state_head.state_dict(), duration=self.duration_head.state_dict(),
                        loss=self.loss, calibration=self.calibration, backbone=digest(BACKBONE),
                        flow=self.flow.mph.tolist(), ids=self.flow.sensor_ids.tolist(),
                        config=asdict(self.flow.config)), path)

    @classmethod
    def load(cls, path=CHECKPOINT, device="cpu"):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(device, saved["loss"])
        if (saved["backbone"] != digest(BACKBONE) or saved["config"] != asdict(model.flow.config)
                or not np.array_equal(saved["flow"], model.flow.mph)
                or not np.array_equal(saved["ids"], model.flow.sensor_ids)):
            raise ValueError("Incompatible frozen assets")
        model.state_head.load_state_dict(saved["state"])
        model.duration_head.load_state_dict(saved["duration"])
        model.state_head.eval()
        model.duration_head.eval()
        model.calibration = saved["calibration"]
        return model

    @torch.inference_mode()
    def estimate(self, history_mph, mask, sensor_ids, origins, availability=None):
        features, state, enabled, live, mph, times = self.extractor.features(
            history_mph, mask, sensor_ids, origins, availability)
        x = torch.as_tensor(features, device=self.device)
        logits = self.state_head(x).squeeze(-1).cpu().numpy()
        minutes = duration_point(self.duration_head(x), self.loss).cpu().numpy().astype(float)
        q, duration = conditional(state, live, sigmoid(logits, self.calibration), minutes)
        return q, duration, state, enabled, live, mph, times

    def predict(self, history_mph, mask, sensor_ids, origins, availability=None):
        q, duration, state, enabled, live, _, _ = self.estimate(
            history_mph, mask, sensor_ids, origins, availability)
        observed = state != UNKNOWN
        valid = np.isfinite(duration)
        timestamps = np.broadcast_to(np.asarray(origins, dtype="datetime64[ns]")[:, None], q.shape)
        recovery = np.full(q.shape, np.datetime64("NaT", "ns"))
        recovery[valid] = timestamps[valid] + np.rint(duration[valid]*60).astype("timedelta64[s]")
        status = np.select([~live, observed & (state == LOW), observed, q >= .5],
                           ["unknown", "observed_low", "observed_active", "estimated_active"],
                           default="estimated_inactive")
        return pd.DataFrame(dict(sensor_id=np.tile(sensor_ids, len(q)), origin=timestamps.ravel(),
            availability=np.where(~enabled, "hidden", np.where(observed, "observed", "missing")).ravel(),
            observed_severity=np.array((*CLASSES, "Unknown"))[state.ravel()],
            congestion_status=status.ravel(), congestion_probability=q.ravel(),
            conditional_minutes=duration.ravel(), conditional_recovery=recovery.ravel(),
            prediction_valid=valid.ravel(), state_valid=live.ravel(),
            source=np.where(live, "frozen_attention_duration", "no_visible_history").ravel(),
            uncertainty=np.select([~live, ~observed, state == LOW],
                                  ["abstain", "conditional_on_active", "not_applicable"],
                                  default="observed_active").ravel()))
