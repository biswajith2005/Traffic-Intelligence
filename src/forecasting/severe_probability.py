"""Thirty-minute severe onset conditional on a visible Low or Medium origin."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
import xgboost as xgb

from .congestion_duration import COLUMNS, GRID, LIMIT, MODELS, duration_features
from .congestion_severity import CLASSES
from .config import RANDOM_SEED
from .data_loader import ROOT
from .gru_model import calendar
from .preprocess import PROCESSED, load_split
from .targets import HIGH, UNKNOWN, FreeFlow, severity_labels, warning_labels

OUTPUT = ROOT / "outputs" / "forecasting" / "probability"
METHODS = ("Global", "Historical", "XGBoost", "Sigmoid")
PARAMS = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist",
              device="cpu", max_depth=7, n_estimators=200, learning_rate=.08,
              min_child_weight=10, max_bin=128, n_jobs=4, random_state=RANDOM_SEED,
              early_stopping_rounds=15)
BLOCKS = {"fit": ("train", 0, -2304), "selection": ("train", -2304, None),
          "calibration": ("validation", 0, 1152), "assessment": ("validation", 1152, None)}


def event_rows(states):
    t = np.arange(GRID.history-1, len(states)-GRID.horizon)
    future = np.stack([states[t+i] for i in range(1, GRID.horizon+1)])
    return t, warning_labels(states[t], future)[0]


def block(name, flow, directory=PROCESSED):
    split, start, end = BLOCKS[name]
    data, mask = (d.iloc[start:end] for d in load_split(split, directory))
    if not np.array_equal(data.columns, flow.sensor_ids):
        raise ValueError("Sensor order mismatch")
    states = severity_labels(data.values, mask.values, flow)
    t, y = event_rows(states)
    origin = states[t]
    counts = dict(block=name, start=str(data.index[0]), end=str(data.index[-1]),
                  first_origin=str(data.index[t[0]]), last_origin=str(data.index[t[-1]]),
                  windows=len(t), low=int((origin == 0).sum()), medium=int((origin == 1).sum()),
                  severe=int((origin == HIGH).sum()), missing=int((origin == UNKNOWN).sum()),
                  unresolved=int(((origin >= 0) & (origin < HIGH) & (y < 0)).sum()),
                  negative=int((y == 0).sum()), positive=int((y == 1).sum()),
                  known=int((y >= 0).sum()), prevalence=float(y[y >= 0].mean()))
    return data, mask, t, origin, y, counts


def frequencies(sensor, state, hour, y, n):
    valid = y >= 0
    sensor, state, hour, y = (a[valid] for a in (sensor, state, hour, y))
    base = y.mean()

    def smooth(keys, shape, prior):
        count = np.zeros(shape)
        hits = np.zeros(shape)
        np.add.at(count, keys, 1)
        np.add.at(hits, keys, y)
        return (hits + 50 * prior) / (count + 50)

    pooled = smooth(state, (2,), base)
    local = smooth((sensor, state), (n, 2), pooled)
    return base, smooth((sensor, state, hour), (n, 2, 24), local[..., None])


def matrix(data, mask, times, sensors, flow):
    clock = calendar(data.index)
    rows = np.empty((len(times), len(COLUMNS)), np.float32)
    for i in range(0, len(times), 32768):
        batch = slice(i, i+32768)
        t, s = times[batch], sensors[batch]
        key = (t[:, None] - np.arange(GRID.history), s[:, None])
        rows[batch] = duration_features(data.values[key], mask.values[key] == 1, s, clock[t], flow)
    return rows


class OnsetModel:
    def __init__(self, flow, **params):
        self.flow = flow
        self.params = {**PARAMS, **params}
        self.classifier = xgb.XGBClassifier(**self.params)

    def fit(self, directory=PROCESSED, cap=850000):
        start = perf_counter()
        counts = []

        def sample(name):
            data, mask, t, states, y, report = block(name, self.flow, directory)
            counts.append(report)
            w, s = np.where(y >= 0)
            if name == "fit":
                self.base, self.table = frequencies(s, states[w, s], data.index.hour.to_numpy()[t[w]],
                                                    y[w, s], len(data.columns))
                if len(w) > cap:
                    pick = np.random.default_rng(RANDOM_SEED).choice(len(w), cap, replace=False)
                    w, s = w[pick], s[pick]
            return matrix(data, mask, t[w], s, self.flow), y[w, s]

        x, y = sample("fit")
        selection = sample("selection")
        fit_start = perf_counter()
        self.classifier.fit(x, y, eval_set=[selection], verbose=False)
        fitted = perf_counter()
        cx, cy = sample("calibration")
        margin = self.classifier.predict(cx, output_margin=True)
        sigmoid = LogisticRegression(max_iter=500).fit(margin[:, None], cy)
        self.slope = float(sigmoid.coef_[0, 0])
        self.offset = float(sigmoid.intercept_[0])
        self.report = dict(blocks=counts, params=self.params, version=xgb.__version__,
                           features=COLUMNS, cap=cap, sample=len(y), positive=int(y.sum()),
                           negative=int((y == 0).sum()), sample_rate=float(y.mean()),
                           matrix_mib=x.nbytes/2**20, best_trees=self.classifier.best_iteration+1,
                           fit_seconds=fitted-fit_start, total_seconds=perf_counter()-start,
                           slope=self.slope, offset=self.offset, prior_strength=50, sigmoid_C=1.)
        return self

    def save(self, folder=MODELS):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.classifier.save_model(folder / "onset.ubj")
        np.savez(folder / "onset.npz", base=self.base, table=self.table)
        self.flow.save(folder / "onset_flow.npz")
        (folder / "onset.json").write_text(json.dumps(self.report, indent=2), encoding="utf8")

    @classmethod
    def load(cls, folder=MODELS):
        folder = Path(folder)
        config = json.loads((folder / "onset.json").read_text(encoding="utf8"))
        model = cls(FreeFlow.load(folder / "onset_flow.npz"), **config["params"])
        model.classifier.load_model(folder / "onset.ubj")
        with np.load(folder / "onset.npz") as a:
            model.base, model.table = a["base"].item(), a["table"]
        model.report = config
        model.slope, model.offset = config["slope"], config["offset"]
        return model

    def estimate(self, history_mph, mask, sensor_ids, origins, availability=None):
        x, observed = np.asarray(history_mph), np.asarray(mask)
        dates = pd.DatetimeIndex(origins)
        if not np.array_equal(sensor_ids, self.flow.sensor_ids):
            raise ValueError("Sensor order mismatch")
        if x.shape != (len(dates), GRID.history, len(sensor_ids)) or observed.shape != x.shape:
            raise ValueError("Expected aligned batch, history and sensors")
        external = np.ones(len(sensor_ids)) if availability is None else np.asarray(availability)
        if external.shape not in (x.shape, x.shape[1:], x.shape[2:]):
            raise ValueError("Availability shape mismatch")
        enabled = np.broadcast_to(external == 1, x.shape)
        visible = enabled & (observed == 1) & np.isfinite(x) & (x > 0)
        state = severity_labels(x[:, -1], visible[:, -1], self.flow)
        b, s = np.where((state >= 0) & (state < HIGH))
        out = {name: np.full(state.shape, np.nan) for name in METHODS}
        clock = calendar(dates)
        if len(s):
            features = duration_features(x[b, ::-1, s], visible[b, ::-1, s], s, clock[b], self.flow)
            margin = self.classifier.predict(features, output_margin=True).astype(float)
            values = (self.base, self.table[s, state[b, s], dates.hour.to_numpy()[b]],
                      expit(margin), expit(self.slope * margin + self.offset))
            for name, p in zip(METHODS, values):
                if not np.all((p >= 0) & (p <= 1)):
                    raise ValueError("Invalid onset probability")
                out[name][b, s] = p
        return state, enabled[:, -1], out

    def predict(self, history_mph, mask, sensor_ids, origins, availability=None):
        state, enabled, out = self.estimate(history_mph, mask, sensor_ids, origins, availability)
        p = out["Sigmoid"].ravel()
        return pd.DataFrame(dict(sensor_id=np.tile(sensor_ids, len(state)),
            origin=np.repeat(np.asarray(origins), len(sensor_ids)),
            current_state=np.array((*CLASSES, "Unknown"))[state.ravel()],
            probability=p, horizon_minutes=LIMIT, prediction_valid=np.isfinite(p),
            availability=np.where(~enabled, "hidden", np.where(state < 0, "missing", "observed")).ravel(),
            eligibility=np.where(state < 0, "unknown", np.where(state == HIGH, "already_severe",
                                                               "eligible")).ravel()))


if __name__ == "__main__":
    model = OnsetModel(FreeFlow.load()).fit()
    model.save()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = json.dumps(model.report, indent=2)
    (OUTPUT / "training_report.json").write_text(report, encoding="utf8")
    print(report)
