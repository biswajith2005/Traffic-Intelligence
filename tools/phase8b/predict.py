"""Frozen inference. Batch objects contain no measurements beyond the last origin."""
from dataclasses import dataclass

import numpy as np
import torch

from examples.member3_forecasting import FrozenStack
from src.forecasting.config import WindowConfig
from src.forecasting.congestion_duration import DurationModel, forecast_recovery
from src.forecasting.congestion_severity import predict_severity
from src.forecasting.gru_attention_model import AttentionForecast
from src.forecasting.gru_model import GRUForecast
from src.forecasting.severe_probability import OnsetModel
from src.forecasting.targets import HIGH, LOW, MEDIUM, UNKNOWN, severity_labels
from src.forecasting.xgboost_model import XGBoostForecast
from .protocol import BATCH, CFG, check

SPEED = "dropout_attention"
DURATION = "coverage_duration"
RISK = "coverage_calibrated"
WARNING = "coverage_raw"
TASKS = dict(state="current_high_probability", conditional="conditional_onset_probability",
             joint="joint_onset_probability")
CUTS = CFG["rules"]["warning"]
PRIMARY = frozenset({"fallback", "speed:"+SPEED, "duration:"+DURATION, "active:"+DURATION,
                     "warning:"+WARNING, *[k+":"+RISK for k in TASKS]})


@dataclass
class Batch:
    mph: np.ndarray
    mask: np.ndarray
    times: np.ndarray
    sensor_ids: np.ndarray
    online: np.ndarray
    config = WindowConfig()

    def __len__(self):
        return len(self.mph) - 11

    @property
    def starts(self):
        return range(len(self))

    def inputs(self):
        past = np.arange(len(self))[:, None] + np.arange(12)
        return self.mph[past], self.mask[past], self.sensor_ids, self.times[11:-6], self.online[past]


def batches(data, start, online):
    total = len(online) - 11
    for idx in range(0, total, BATCH):
        n = min(total-idx, BATCH)
        lo = start + idx
        sl = slice(lo, lo+n+11)
        yield idx, Batch(data.mph[sl], data.mask[sl], data.times[lo:lo+n+17],
                         data.sensor_ids, online[idx:idx+n+11])


def unpack(result, args, flow):
    x, obs, ids, dates, enabled = args
    shape = (len(x), len(ids))
    visible = enabled & (obs == 1)
    state = severity_labels(x[:, -1], visible[:, -1], flow)
    live = visible.any(axis=(1, 2))
    target = dates[:, None] + np.arange(1, 7)*np.timedelta64(5, "m")
    check(np.array_equal(result["sensor_ids"], ids) and np.array_equal(result["times"], target)
          and np.array_equal(result["fallback"], ~live), "Forecast alignment or fallback")
    for frame in (result["duration"], result["probability"], result["warning"]):
        check(np.array_equal(frame.sensor_id, np.tile(ids, len(x))) and
              np.array_equal(frame.origin, np.repeat(dates, len(ids))) and
              np.array_equal(frame.availability.to_numpy().reshape(shape),
                             np.where(~enabled[:, -1], "hidden", np.where(state < 0, "missing", "observed"))),
              "Identity, time or availability mismatch")
    d, w = result["duration"], result["warning"]
    out = {"speed:"+SPEED: result["mph"], "fallback": ~live,
           "duration:"+DURATION: d.conditional_minutes.to_numpy().reshape(shape),
           "active:"+DURATION: d.congestion_probability.to_numpy().reshape(shape),
           "warning:"+WARNING: np.where(w.prediction_valid, w.warning_status == "early_warning",
                                        -1).astype(np.int8).reshape(shape)}
    check(np.array_equal(np.isfinite(out["duration:"+DURATION]), live[:, None] & (state != LOW))
          and np.array_equal(np.isfinite(out["active:"+DURATION]), np.broadcast_to(live[:, None], shape)),
          "Duration contract")
    for name, frame in [(RISK, result["probability"]), (WARNING, w)]:
        for task, column in TASKS.items():
            value = frame[column].to_numpy().reshape(shape)
            expected = live[:, None] & ((state != HIGH) if task == "conditional" else np.ones(shape, bool))
            check(np.array_equal(np.isfinite(value), expected), "Unexpected probability coverage")
            out[task+":"+name] = value
    check(np.array_equal(result["severity"].labels, predict_severity(result["mph"], ids, flow).labels),
          "Speed and severity differ")
    return out


class Models:
    def __init__(self):
        self.stack = FrozenStack()
        self.flow = self.stack.flow
        self.ha = self.stack.speed.fallback
        base = GRUForecast.load(device="cpu")
        self.gru = AttentionForecast(base.model, base.scaler, self.ha)
        self.original = AttentionForecast.load(device="cpu")
        self.tree = XGBoostForecast.load()
        self.duration = DurationModel.load()
        self.onset = OnsetModel.load()

    @torch.inference_mode()
    def proposed(self, batch):
        args = batch.inputs()
        result = self.stack.predict(*args)
        check(np.array_equal(result["times"], batch.times[np.arange(len(batch))[:, None] + np.arange(12,18)]),
              "Target timestamp mismatch")
        return unpack(result, args, self.flow)

    @torch.inference_mode()
    def controls(self, batch, proposed):
        args = batch.inputs()
        x, mask, ids, dates, enabled = args
        future = dates[:, None] + np.arange(1, 7)*np.timedelta64(5, "m")
        state, _, risk = self.onset.estimate(*args)
        other, _, duration = self.duration.estimate(*args)
        check(np.array_equal(other, state), "Origin state mismatch")
        live = ~proposed["fallback"][:, None]
        out = {
            "speed:historical_average": self.ha.predict(future, ids),
            "speed:speed_xgboost": self.tree.predict(batch, batch.online, batch_size=BATCH),
            "speed:gru_with_ha_fallback": self.gru.predict(x, mask, ids, future, enabled),
            "speed:original_attention": self.original.predict(x, mask, ids, future, enabled),
            "duration:historical_duration": duration["Historical mean"][0],
            "duration:xgboost_duration": duration["Duration XGBoost"][0],
            "warning:silent": np.broadcast_to(np.where(live, 0, -1).astype(np.int8), state.shape),
        }
        for label, key in [("global_frequency","Global"), ("historical_frequency","Historical"),
                           ("xgboost_sigmoid","Sigmoid")]:
            p = risk[key]
            out["conditional:"+label] = p
            out["joint:"+label] = np.where(state == HIGH, 0., p)
            if key != "Global":
                model = "historical" if key == "Historical" else label
                out["warning:"+model] = np.where(state < 0, -1, (state != HIGH) &
                                                  (p >= CUTS[model])).astype(np.int8)
        for name, speed in [("original",out["speed:original_attention"]),
                            ("dropout",proposed["speed:"+SPEED])]:
            labels = predict_severity(speed, ids, self.flow, future).labels
            out["warning:"+name+"_trajectory"] = np.where(
                live, (state != HIGH) & (labels == HIGH).any(axis=1), -1).astype(np.int8)
            if name == "dropout":
                hypothesis = np.where(live & (state != LOW), MEDIUM, UNKNOWN)
                point, beyond = forecast_recovery(hypothesis, labels)
                out["duration:dropout_trajectory"] = point
                out["beyond"] = beyond
        return out
