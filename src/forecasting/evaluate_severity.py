"""Validation-only severity evaluation with frozen training references."""
import numpy as np
import pandas as pd
import torch

from .congestion_severity import CLASSES, predict_severity
from .gru_attention_model import AttentionForecast, OUTPUT as TASK8
from .gru_model import GRUForecast, WINDOW
from .historical_average import HistoricalAverage, persistence
from .sequences import ForecastSequences
from .targets import FreeFlow, UNKNOWN, severity_labels
from .xgboost_model import XGBoostForecast

OUTPUT = TASK8.parent / "severity"
ATTENTION = "GRU + Masked Attention"


def confusion(truth, labels):
    """Rows are observed classes. Column four counts invalid forecasts as misses."""
    if truth.shape != labels.shape:
        raise ValueError("Mismatched severity shapes")
    known = truth != UNKNOWN
    codes = 4 * truth[known] + np.where(labels[known] == UNKNOWN, 3, labels[known])
    return np.bincount(codes, minlength=12).reshape(3, 4)


def metrics(matrix):
    support = matrix.sum(axis=1)
    total = support.sum()
    hits = matrix.diagonal()
    predicted = matrix[:, :3].sum(axis=0)
    precision = hits / np.maximum(predicted, 1)
    recall = hits / np.maximum(support, 1)
    f1 = 2 * hits / np.maximum(support + predicted, 1)
    overall = dict(valid_count=total, invalid_predictions=matrix[:, 3].sum(),
                   accuracy=hits.sum()/total if total else np.nan,
                   balanced_accuracy=recall[support > 0].mean() if total else np.nan,
                   macro_f1=f1.mean() if total else np.nan,
                   weighted_f1=(support @ f1)/total if total else np.nan,
                   high_recall=recall[2] if support[2] else np.nan)
    classes = [dict(severity=name, support=support[i], precision=precision[i],
                    recall=recall[i], f1=f1[i]) for i, name in enumerate(CLASSES)]
    return overall, classes


def load_masks(sensor_ids):
    frame = pd.read_csv(TASK8 / "availability.csv", dtype={"sensor_id": str})
    if not np.array_equal(frame.sensor_id, sensor_ids):
        raise ValueError("Task 8 mask order differs from validation")
    masks = {}
    for pct in (0, 25, 50, 75, 100):
        column = frame[f"visible_{pct}"]
        if not column.isin([0, 1]).all():
            raise ValueError("Nonbinary availability")
        masks[pct] = column.to_numpy(dtype=bool)
    return masks


def forecasts(data, indices, masks):
    ids = data.sensor_ids
    ha = HistoricalAverage.load()
    yield "Historical Average", 0, ha.predict(data.times[indices], ids), 0
    yield "Persistence", 0, persistence(data, ha), 0
    yield "XGBoost", 0, XGBoostForecast.load().predict(data), 0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = GRUForecast.load(device=device)
    models = {"GRU": AttentionForecast(base.model, base.scaler, ha),
              ATTENTION: AttentionForecast.load(device=device, fallback=ha)}
    for percent, available in masks.items():
        for name, model in models.items():
            speeds = np.empty((*indices.shape, len(ids)))
            fallback_count = 0
            for start in range(0, len(data), 32):
                batch = slice(start, start+32)
                history = np.asarray(data.starts[batch])[:, None] + np.arange(WINDOW.history)
                speeds[batch], used = model.predict(data.mph[history], data.mask[history], ids,
                                                   data.times[indices[batch]], available,
                                                   return_fallback=True)
                fallback_count += int(used.sum())
            yield name, percent, speeds, fallback_count


def main():
    from .scaler import SensorScaler
    from .severity_plots import plot_reports

    torch.set_num_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data = ForecastSequences("validation", SensorScaler.load())
    flow = FreeFlow.load()
    if not np.array_equal(flow.sensor_ids, data.sensor_ids):
        raise ValueError("Mismatched free-flow ordering")
    masks = load_masks(data.sensor_ids)
    indices = np.asarray(data.starts)[:, None] + WINDOW.history + np.arange(WINDOW.horizon)
    times = data.times[indices]
    truth = severity_labels(data.mph, data.mask, flow)[indices]
    counts = pd.read_csv(OUTPUT.parent / "targets" / "summary.csv", index_col="split")
    keys = [name.lower() for name in CLASSES]
    np.testing.assert_array_equal(np.bincount(truth[truth >= 0]), counts.loc["validation", keys])
    majority = int(counts.loc["train", keys].to_numpy().argmax())
    overall, horizons, classes, matrices, checks, audit = [], [], [], [], [], []
    ids = np.argsort(data.sensor_ids)[[0, len(data.sensor_ids)//2, -1]]
    traces = {"Observed": truth[:288, -1][:, ids]}

    def record(name, pct, group, minutes, matrix, destination=None):
        common = dict(model=name, requested_pct=pct, group=group, minutes=minutes)
        scores, by_class = metrics(matrix)
        if destination is not None:
            destination.append({**common, **scores})
        for i, row in enumerate(by_class):
            classes.append({**common, **row})
            matrices.append(dict(**common, actual=CLASSES[i],
                                 **dict(zip((*CLASSES, "Invalid"), matrix[i]))))

    def full_coverage(name, labels):
        pooled = np.zeros((3, 4), dtype=np.int64)
        for h in range(WINDOW.horizon):
            matrix = confusion(truth[:, h], labels[:, h])
            pooled += matrix
            record(name, 0, "all", (h+1)*WINDOW.interval_minutes, matrix, horizons)
        record(name, 0, "all", 0, pooled, overall)
        if name != "Majority":
            traces[name] = labels[:288, -1][:, ids]

    full_coverage("Majority", np.full_like(truth, majority))
    for name, pct, speeds, fallbacks in forecasts(data, indices, masks):
        result = predict_severity(speeds, data.sensor_ids, flow, times)
        labels = result.labels
        audit.append(dict(model=name, requested_pct=pct, issued=speeds.size,
                          negative=result.clipped.sum(), nonfinite=(~result.valid).sum(),
                          negative_scored=(result.clipped & (truth != UNKNOWN)).sum(),
                          fallback_windows=fallbacks))
        if pct == 0:
            full_coverage(name, labels)
        if name in ("GRU", ATTENTION):
            visible = masks[pct]
            for group, selection in (("all", np.ones_like(visible)), ("visible", visible),
                                     ("hidden", ~visible)):
                if selection.any():
                    matrix = confusion(truth[..., selection], labels[..., selection])
                    scores, _ = metrics(matrix)
                    checks.append(dict(model=name, requested_pct=pct, group=group,
                                       visible_sensors=visible.sum(), hidden_sensors=(~visible).sum(),
                                       **scores))
                    if pct or group != "all":
                        record(name, pct, group, 0, matrix)
        print(name, pct, audit[-1], flush=True)
        del result, speeds

    for file, rows in (("overall_metrics", overall), ("horizon_metrics", horizons),
                       ("per_class", classes), ("confusion_matrices", matrices),
                       ("missing_sensors", checks), ("prediction_audit", audit)):
        pd.DataFrame(rows).to_csv(OUTPUT / f"{file}.csv", index=False)
    print(pd.DataFrame(overall).to_string(index=False))
    plot_reports(OUTPUT, pd.DataFrame(overall), pd.DataFrame(checks), matrices,
                 traces, times[:288, -1], data.sensor_ids[ids])


if __name__ == "__main__":
    main()
