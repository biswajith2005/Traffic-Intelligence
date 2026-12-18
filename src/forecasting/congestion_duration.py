"""Origin-conditional remaining time in minutes, using observed histories only."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import xgboost as xgb

from .config import RANDOM_SEED, WindowConfig
from .congestion_severity import CLASSES
from .data_loader import ROOT
from .features import FEATURES, FeatureBuilder
from .gru_model import calendar
from .preprocess import PROCESSED, load_split
from .targets import FreeFlow, LOW, MEDIUM, UNKNOWN, classify_ratios, remaining_duration, severity_labels

GRID = WindowConfig()
DELTA = GRID.interval_minutes
LIMIT = GRID.horizon * DELTA
MODELS = ROOT / "models" / "forecasting"
OUTPUT = ROOT / "outputs" / "forecasting" / "duration"
METHODS = ("Historical mean", "Forecast recovery", "Duration XGBoost")
COLUMNS = FEATURES[:-1] + ["origin_severity", "ratio", "ratio_15m_ago", "active_run_steps",
                            "active_count", "high_count"]
PARAMS = dict(objective="reg:squarederror", device="cpu", tree_method="hist", n_jobs=4,
              random_state=RANDOM_SEED, max_depth=8, n_estimators=160, learning_rate=.08,
              min_child_weight=10, max_bin=128, subsample=.9)


def split_targets(split, flow, directory=PROCESSED):
    if split not in ("train", "validation"):
        raise ValueError("Duration development uses train and validation only")
    data, mask = load_split(split, directory)
    if not np.array_equal(data.columns, flow.sensor_ids):
        raise ValueError("Sensor order mismatch")
    states = severity_labels(data.values, mask.values, flow)
    minutes, censored = remaining_duration(states, DELTA)
    origins = np.arange(GRID.history-1, len(data)-GRID.horizon, GRID.stride)
    return data, mask, origins, states, minutes[origins], censored[origins]


def forecast_recovery(origin, future):
    """First Low with an uninterrupted predicted path, or explicit lower bound."""
    if future.shape != (*origin.shape[:-1], GRID.horizon, origin.shape[-1]):
        raise ValueError("Expected six predictions per sensor")
    active = origin >= MEDIUM
    first = (future <= LOW).argmax(axis=-2)
    beyond = active & (future >= MEDIUM).all(axis=-2)
    stop = np.take_along_axis(future, first[..., None, :], axis=-2).squeeze(-2)
    minutes = np.where(active & (stop == LOW), (first + 1) * DELTA, np.nan)
    return minutes, beyond


def target_counts(origin, minutes, censored):
    active = origin >= MEDIUM
    return dict(active=int(active.sum()), completed=int(np.isfinite(minutes).sum()),
                right_censored=int(censored.sum()),
                unknown_gap=int((active & ~np.isfinite(minutes) & ~censored).sum()),
                low=int((origin == LOW).sum()), unknown_origin=int((origin == UNKNOWN).sum()))


def historical_table(states, minutes):
    """Sensor and state, then pooled state, then pooled active training mean."""
    complete = np.isfinite(minutes) & (minutes > 0) & (states >= MEDIUM)
    if not complete.any():
        raise ValueError("No completed training durations")
    table = np.full((2, states.shape[1]), minutes[complete].mean(dtype=float))
    for i in range(2):
        keep = complete & (states == MEDIUM+i)
        if keep.any():
            table[i] = minutes[keep].mean(dtype=float)
            np.divide(np.where(keep, minutes, 0).sum(axis=0, dtype=float), keep.sum(axis=0),
                      out=table[i], where=keep.any(axis=0))
    return table


def duration_features(history, visible, sensors, clock, flow):
    """One row per active origin and sensor, current observation first."""
    ratio = np.where(visible, history, np.nan) / flow.mph[sensors, None]
    state = classify_ratios(ratio, visible, flow.config)
    active = state >= MEDIUM
    parts = FeatureBuilder.history_parts(history, visible, sensors, clock)
    parts.extend([state[:, 0], ratio[:, 0], ratio[:, 3], active.cumprod(axis=1).sum(axis=1),
                  active.sum(axis=1), (state == 2).sum(axis=1)])
    return np.column_stack(parts).astype(np.float32)


class DurationModel:
    def __init__(self, flow, **params):
        self.flow = flow
        self.params = {**PARAMS, **params}
        self.regressor = xgb.XGBRegressor(**self.params)

    def fit(self, directory=PROCESSED):
        start = perf_counter()
        data, mask, origins, states, minutes, censored = split_targets("train", self.flow, directory)
        self.table = historical_table(states[origins], minutes)
        windows, sensors = np.where(np.isfinite(minutes))
        clock = calendar(data.index)
        features = np.empty((len(windows), len(COLUMNS)), dtype=np.float32)
        for first in range(0, len(windows), 32768):
            batch = slice(first, first + 32768)
            t, s = origins[windows[batch]], sensors[batch]
            past = t[:, None] - np.arange(GRID.history)
            features[batch] = duration_features(data.values[past, s[:, None]],
                                                mask.values[past, s[:, None]] == 1,
                                                s, clock[t], self.flow)
        fit_start = perf_counter()
        self.regressor.fit(features, minutes[windows, sensors])
        end = perf_counter()
        self.report = dict(version=xgb.__version__, parameters=self.params, features=COLUMNS,
                           training=target_counts(states[origins], minutes, censored),
                           fit_seconds=end-fit_start, total_seconds=end-start,
                           matrix_mib=features.nbytes/2**20, target="minutes", minimum=DELTA)
        return self

    def save(self, directory=MODELS):
        folder = Path(directory)
        folder.mkdir(parents=True, exist_ok=True)
        self.regressor.save_model(folder / "duration.ubj")
        np.savez(folder / "duration_means.npz", table=self.table, ids=self.flow.sensor_ids,
                 mph=self.flow.mph, thresholds=[self.flow.config.medium_ratio, self.flow.config.low_ratio])
        (folder / "duration.json").write_text(json.dumps(self.report, indent=2), encoding="utf8")

    @classmethod
    def load(cls, directory=MODELS, flow=None):
        folder = Path(directory)
        flow = FreeFlow.load() if flow is None else flow
        report = json.loads((folder / "duration.json").read_text(encoding="utf8"))
        with np.load(folder / "duration_means.npz", allow_pickle=False) as ref:
            if (report["features"] != COLUMNS or not np.array_equal(flow.sensor_ids, ref["ids"])
                    or not np.array_equal(flow.mph, ref["mph"]) or not np.array_equal(
                        [flow.config.medium_ratio, flow.config.low_ratio], ref["thresholds"])):
                raise ValueError("Duration references or features differ from training")
            model = cls(flow, **report["parameters"])
            model.table = ref["table"]
        model.report = report
        model.regressor.load_model(folder / "duration.ubj")
        return model

    def estimate(self, history_mph, mask, sensor_ids, origins, availability=None, forecast=None):
        """Batched history only. Optional forecast is a loaded AttentionForecast."""
        if not np.array_equal(sensor_ids, self.flow.sensor_ids):
            raise ValueError("Sensor order mismatch")
        x, observed = np.asarray(history_mph), np.asarray(mask)
        times = np.asarray(origins, dtype="datetime64[ns]")
        if times.ndim != 1 or x.shape != (len(times), GRID.history, len(sensor_ids)) or x.shape != observed.shape:
            raise ValueError("Expected batch of 12 readings and one origin per history")
        external = np.asarray(availability) if availability is not None else np.ones(len(sensor_ids))
        if external.shape not in (x.shape, x.shape[1:], x.shape[2:]):
            raise ValueError("Availability must align with the history")
        enabled = np.broadcast_to(external == 1, x.shape)
        visible = (observed == 1) & enabled & np.isfinite(x) & (x > 0)
        origin = severity_labels(x[:, -1], visible[:, -1], self.flow)
        b, s = np.where(origin >= MEDIUM)
        historical = np.full(origin.shape, np.nan)
        dedicated = historical.copy()
        clock = calendar(times)
        if len(b):
            historical[b, s] = self.table[origin[b, s]-MEDIUM, s]
            rows = duration_features(x[b, ::-1, s], visible[b, ::-1, s], s, clock[b], self.flow)
            values = self.regressor.predict(rows)
            if not np.isfinite(values).all():
                raise ValueError("Invalid duration prediction")
            dedicated[b, s] = np.maximum(values, DELTA)
        results = {METHODS[0]: (historical, historical > LIMIT),
                   METHODS[2]: (dedicated, dedicated > LIMIT)}
        if forecast is not None:
            future = times[:, None] + np.arange(1, GRID.horizon+1)*np.timedelta64(DELTA, "m")
            safe_history = np.where(visible, x, 0.)
            labels = forecast.predict_severity(safe_history, visible, sensor_ids, future, self.flow).labels
            results[METHODS[1]] = forecast_recovery(origin, labels)
        return origin, enabled[:, -1], results

    def predict(self, history_mph, mask, sensor_ids, origins, availability=None, forecast=None):
        state, enabled, results = self.estimate(history_mph, mask, sensor_ids, origins,
                                                 availability, forecast)
        tables = []
        for name, (minutes, beyond) in results.items():
            known = np.isfinite(minutes)
            valid = (state >= MEDIUM) & (known | beyond)
            recovery = np.full(state.shape, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
            timestamps = np.broadcast_to(np.asarray(origins, dtype="datetime64[ns]")[:, None], state.shape)
            recovery[known] = timestamps[known] + np.rint(minutes[known]*60).astype("timedelta64[s]")
            status = np.select([state == LOW, known, beyond],
                               ["not_applicable", "point_estimate", "beyond_horizon"], "unknown")
            tables.append(pd.DataFrame(dict(model=name, sensor_id=np.tile(sensor_ids, len(state)),
                origin=timestamps.ravel(), current_state=np.array((*CLASSES, "Unknown"))[state.ravel()],
                state_source=np.where(state.ravel() == UNKNOWN, "unknown", "observed"),
                availability=np.where(~enabled, "hidden", np.where(state == UNKNOWN, "missing", "observed")).ravel(),
                status=status.ravel(), minutes=minutes.ravel(), recovery=recovery.ravel(),
                prediction_valid=valid.ravel(), point_valid=known.ravel(), beyond_horizon=beyond.ravel())))
        return pd.concat(tables, ignore_index=True)


if __name__ == "__main__":
    model = DurationModel(FreeFlow.load()).fit()
    model.save()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = json.dumps(model.report, indent=2)
    (OUTPUT / "training_report.json").write_text(report, encoding="utf8")
    print(report)
