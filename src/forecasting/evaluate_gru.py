"""Evaluate the best GRU checkpoint on validation only."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .gru_model import GRUForecast, OUTPUT, WINDOW
from .metrics import SpeedMetrics
from .sequences import ForecastSequences


def compare(filename, rows):
    previous = pd.read_csv(OUTPUT.parent / "xgboost" / filename)
    for row in rows:
        other = previous if "minutes" not in row else previous[previous.minutes == row["minutes"]]
        if len(other) != 3 or not other.valid_count.eq(row["valid_count"]).all():
            raise ValueError("Validation coverage differs from baseline reports")
    result = pd.concat([previous, pd.DataFrame(rows)], ignore_index=True)
    result.to_csv(OUTPUT / filename, index=False)
    return result


def plots(scores, data, traces, ids, output=OUTPUT, label="GRU"):
    history = pd.read_csv(output / "training_history.csv")
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.plot(history.epoch, history.train_loss, "o-", label="Training")
    ax.plot(history.epoch, history.validation_loss, "o-", label="Validation")
    ax.axvline(history.loc[history.validation_loss.idxmin(), "epoch"], ls=":", color="gray", label="Best")
    ax.set(xlabel="Epoch", ylabel="Masked standardized MAE", title=label)
    ax.legend()
    fig.savefig(output / "loss.png", dpi=150)
    plt.close(fig)
    for error in ("mae", "rmse"):
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        for name, group in scores.groupby("model", sort=False):
            ax.plot(group.minutes, group[error + "_mph"], marker="o", label=name)
        ax.set(xlabel="Minutes ahead", ylabel=error.upper()+" (mph)", title="METR-LA validation")
        ax.grid(alpha=.2)
        ax.legend()
        fig.savefig(output / f"{error}.png", dpi=150)
        plt.close(fig)
    rows = np.arange(len(traces)) + WINDOW.history + WINDOW.horizon - 1
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True, layout="constrained")
    for ax, sensor, predicted in zip(axes, ids, traces.T):
        actual = np.where(data.mask[rows, sensor], data.mph[rows, sensor], np.nan)
        ax.plot(data.times[rows], predicted, label=label, color="#ca4827")
        ax.plot(data.times[rows], actual, label="Observed", color="#132744", lw=1)
        ax.set_ylabel(f"{data.sensor_ids[sensor]}\nmph")
    axes[0].legend(ncol=2)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))
    fig.suptitle("METR-LA validation | 30-minute forecasts by target time")
    fig.savefig(output / "speed_traces.png", dpi=150)
    plt.close(fig)


def main():
    torch.set_num_threads(4)
    forecast = GRUForecast.load(device="cuda" if torch.cuda.is_available() else "cpu")
    data = ForecastSequences("validation", forecast.scaler)
    scores = [SpeedMetrics() for _ in range(WINDOW.horizon)]
    pooled = SpeedMetrics()
    ids = np.argsort(data.sensor_ids)[[0, len(data.sensor_ids)//2, -1]]
    traces = []
    for first in range(0, len(data), 32):
        starts = np.asarray(data.starts[first:first+32])[:, None]
        past = starts + np.arange(WINDOW.history)
        future = starts + WINDOW.history + np.arange(WINDOW.horizon)
        pred = forecast.predict(data.mph[past], data.mask[past], data.sensor_ids, data.times[future])
        truth, valid = data.mph[future], data.mask[future]
        pooled.update(truth, pred, valid)
        for h, metric in enumerate(scores):
            metric.update(truth[:, h], pred[:, h], valid[:, h])
        if first < 288:
            traces.append(pred[:288-first, -1][:, ids])
    rows = [dict(model="GRU", minutes=(h+1)*WINDOW.interval_minutes, **metric.result())
            for h, metric in enumerate(scores)]
    print(compare("validation_metrics.csv", [dict(model="GRU", **pooled.result())]))
    comparison = compare("horizon_comparison.csv", rows)
    print(pd.DataFrame(rows))
    plots(comparison, data, np.concatenate(traces), ids)


if __name__ == "__main__":
    main()
