"""Score the saved shared model on every validation window."""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data_loader import ROOT
from .features import FEATURES
from .metrics import SpeedMetrics
from .scaler import SensorScaler
from .sequences import ForecastSequences
from .xgboost_model import XGBoostForecast

BASE = ROOT / "outputs" / "forecasting" / "historical_average"
OUTPUT = BASE.parent / "xgboost"


def evaluate(model, data, batch_size=32):
    scores = [SpeedMetrics() for _ in range(data.config.horizon)]
    total = SpeedMetrics()
    sensors = np.argsort(data.sensor_ids)[[0, len(data.sensor_ids)//2, -1]]
    traces = []
    seen = 0
    for first, predictions in model.predict_batches(data, batch_size=batch_size):
        if first != seen:
            raise ValueError("Batch alignment error")
        seen += len(predictions)
        starts = np.asarray(data.starts[first:seen])
        for step, metric in enumerate(scores):
            rows = starts + data.config.history + step
            args = data.mph[rows], predictions[:, step], data.mask[rows]
            metric.update(*args)
            total.update(*args)
        if first < 288:
            traces.append(predictions[:288-first, -1][:, sensors])
    if seen != len(data):
        raise ValueError("Incomplete validation coverage")
    metrics = [dict(model="XGBoost", minutes=(i+1)*data.config.interval_minutes, **m.result())
               for i, m in enumerate(scores)]
    return dict(model="XGBoost", **total.result()), metrics, sensors, np.concatenate(traces)


def compare(filename, rows):
    previous = pd.read_csv(BASE / filename)
    for row in rows:
        group = previous if "minutes" not in row else previous[previous.minutes == row["minutes"]]
        if len(group) != 2 or not group.valid_count.eq(row["valid_count"]).all():
            raise ValueError("Task 5 coverage mismatch")
    table = pd.concat([previous, pd.DataFrame(rows)], ignore_index=True)
    table.to_csv(OUTPUT / filename, index=False)
    return table


def plots(data, sensors, traces, scores, importance):
    for metric in ("mae", "rmse"):
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        for (name, group), color in zip(scores.groupby("model"), ["#00766c", "#c74e24", "#414ba1"]):
            ax.plot(group.minutes, group[metric + "_mph"], marker="o", label=name, color=color)
        ax.set(title="METR-LA validation", xlabel="Minutes ahead", ylabel=metric.upper()+" (mph)")
        ax.legend()
        ax.grid(alpha=.2)
        fig.savefig(OUTPUT / f"{metric}.png", dpi=150)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    top = importance.head(15).iloc[::-1]
    ax.barh(top.feature, top.normalized_gain, color="#414ba1")
    ax.set(title="XGBoost | 15 highest-ranked features", xlabel="Normalized average split gain")
    fig.savefig(OUTPUT / "feature_importance.png", dpi=150)
    plt.close(fig)
    rows = np.asarray(data.starts[:len(traces)]) + data.config.history + data.config.horizon - 1
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True, layout="constrained")
    for ax, sensor, prediction in zip(axes, sensors, traces.T):
        actual = np.where(data.mask[rows, sensor], data.mph[rows, sensor], np.nan)
        ax.plot(data.times[rows], prediction, label="XGBoost", color="#6550c2")
        ax.plot(data.times[rows], actual, label="Observed", color="#192639", lw=1)
        ax.set_ylabel(f"{data.sensor_ids[sensor]}\nmph")
        ax.grid(alpha=.2)
    axes[0].legend(ncol=2)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))
    fig.suptitle("METR-LA validation | 30-minute forecasts by target time")
    fig.savefig(OUTPUT / "speed_traces.png", dpi=150)
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    model = XGBoostForecast.load()
    data = ForecastSequences("validation", SensorScaler.load())
    start = time.perf_counter()
    pooled, rows, sensors, traces = evaluate(model, data)
    report = dict(model.report, evaluation_seconds=time.perf_counter()-start,
                  validation_windows=len(data), validation_batch_windows=32)
    (OUTPUT / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(compare("validation_metrics.csv", [pooled]).to_string(index=False))
    scores = compare("horizon_comparison.csv", rows)
    print(pd.DataFrame(rows).to_string(index=False))
    importance = pd.DataFrame(dict(feature=FEATURES, normalized_gain=model.model.feature_importances_))
    importance = importance.sort_values("normalized_gain", ascending=False)
    importance.to_csv(OUTPUT / "feature_importance.csv", index=False)
    plots(data, sensors, traces, scores, importance)


if __name__ == "__main__":
    main()
