"""Threshold selection and inference for severe onset within 30 minutes."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .severe_probability import LIMIT, MODELS, OnsetModel

CONFIG = MODELS / "early_warning.json"
GRID = np.arange(1001) / 1000


def decisions(probability, threshold):
    """-1 abstains, 0 stays silent and 1 warns."""
    p = np.asarray(probability, float)
    if not 0 <= threshold <= 1 or np.any((p < 0) | (p > 1)):
        raise ValueError("Probabilities and thresholds must be in [0,1]")
    return np.where(np.isnan(p), -1, p >= threshold).astype(np.int8)


def ratio(a, b):
    return a / b if b else np.nan


def metrics(tp, fp, tn, fn):
    n = tp + fp + tn + fn
    return dict(n=n, tp=tp, fp=fp, tn=tn, fn=fn, warnings=tp+fp,
                precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
                f1=ratio(2*tp, 2*tp+fp+fn), f2=ratio(5*tp, 5*tp+4*fn+fp),
                fpr=ratio(fp, fp+tn), fnr=ratio(fn, fn+tp),
                false_per_1000=ratio(1000*fp, n))


def sweep(labels, probabilities):
    y, p = np.asarray(labels), np.asarray(probabilities)
    if y.shape != p.shape or not np.isin(y, [-1, 0, 1]).all():
        raise ValueError("Expected matching event labels and probabilities")
    if np.any(decisions(p[y >= 0], 0) < 0):
        raise ValueError("Selection needs complete predictions")
    hits, misses = [np.sort(p[y == value]) for value in (1, 0)]
    if not len(hits) or not len(misses):
        raise ValueError("Both event classes required")
    fn = np.searchsorted(hits, GRID)
    tn = np.searchsorted(misses, GRID)
    return pd.DataFrame([dict(threshold=cut, **metrics(len(hits)-a, len(misses)-b, b, a))
                         for cut, a, b in zip(GRID, fn, tn)])


def select(table):
    def best(rows, key):
        return float(rows.sort_values([key, "threshold"], ascending=False).iloc[0].threshold)

    precise = table[table.precision >= .80]
    if precise.empty:
        precise = table[table.precision == table.precision.max()]
    return dict(f2=best(table, "f2"), f1=best(table, "f1"), precision=best(precise, "recall"))


class EarlyWarning:
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.threshold = config["Sigmoid"]["f2"]
        decisions([], self.threshold)
        if config["horizon_minutes"] != LIMIT:
            raise ValueError("Incompatible horizon")

    def save(self, path=CONFIG):
        Path(path).write_text(json.dumps(self.config, indent=2), encoding="utf8")

    @classmethod
    def load(cls, path=CONFIG, model=None):
        return cls(model if model is not None else OnsetModel.load(),
                   json.loads(Path(path).read_text(encoding="utf8")))

    def predict(self, history_mph, mask, sensor_ids, origins, availability=None):
        frame = self.model.predict(history_mph, mask, sensor_ids, origins, availability).copy()
        decision = decisions(frame.probability, self.threshold)
        severe = frame.eligibility.eq("already_severe")
        valid = frame.eligibility.eq("eligible") & frame.prediction_valid & (decision >= 0)
        frame["threshold"] = self.threshold
        frame["prediction_valid"] = valid
        frame.loc[~valid, "probability"] = np.nan
        frame["warning_status"] = np.select(
            [severe, ~valid, decision == 1], ["already_severe", "insufficient_data", "early_warning"],
            default="no_warning")
        frame["abstention_reason"] = np.select(
            [severe | valid, frame.availability.eq("hidden"), frame.availability.eq("missing")],
            ["", "hidden_sensor", "missing_origin"], default="probability_unavailable")
        return frame
