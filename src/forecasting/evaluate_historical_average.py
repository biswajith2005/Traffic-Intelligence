"""Validation-only comparison of calendar and persistence forecasts."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data_loader import ROOT
from .historical_average import HistoricalAverage, persistence
from .metrics import SpeedMetrics, masked_metrics
from .scaler import SensorScaler
from .sequences import ForecastSequences

OUTPUT = ROOT / "outputs" / "forecasting" / "historical_average"
HA = "Historical Average"
PERSIST = "Persistence"
COLORS = {HA: "#00766c", PERSIST: "#c74e24"}


def plot_speeds(data, rows, forecasts):
    order = np.argsort(data.sensor_ids)
    sensors = order[[0, len(order) // 2, -1]]
    rows = rows[:1440 // data.config.interval_minutes]
    times = data.times[rows]
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True, layout="constrained")
    for sensor, ax in zip(sensors, axes):
        for name, values in forecasts.items():
            ax.plot(times, values[:len(rows), sensor], label=name, color=COLORS[name], lw=1.2)
        actual = np.where(data.mask[rows, sensor], data.mph[rows, sensor], np.nan)
        ax.plot(times, actual, label="Observed", color="#1c263b", lw=1.1)
        ax.set_ylabel(f"{data.sensor_ids[sensor]}\nmph")
        ax.grid(alpha=.2)
    axes[0].legend(ncol=3)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))
    fig.suptitle("METR-LA validation | 30-minute forecasts by target time")
    fig.savefig(OUTPUT / "speed_traces.png", dpi=150)
    plt.close(fig)
    print("Trace sensors", data.sensor_ids[sensors], times[0], times[-1])


def plot_errors(scores):
    for metric, name in (("mae_mph", "MAE"), ("rmse_mph", "RMSE")):
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        for model, group in scores.groupby("model"):
            ax.plot(group.minutes, group[metric], marker="o", color=COLORS[model], label=model)
        ax.set(title=f"METR-LA validation | {name} by forecast horizon",
               xlabel="Minutes ahead", ylabel=f"{name} (mph)")
        ax.grid(alpha=.2)
        ax.legend()
        fig.savefig(OUTPUT / f"{name.lower()}.png", dpi=150)
        plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    HistoricalAverage().fit().save()
    model = HistoricalAverage.load()
    data = ForecastSequences("validation", SensorScaler.load())
    carried, sources = persistence(data, model, return_levels=True)
    totals = {name: SpeedMetrics() for name in COLORS}
    scores, usage = [], []
    for step in range(data.config.horizon):
        minutes = (step + 1) * data.config.interval_minutes
        rows = np.asarray(data.starts) + data.config.history + step
        truth, mask = data.mph[rows], data.mask[rows]
        expected, levels = model.predict(data.times[rows], data.sensor_ids, return_levels=True)
        forecasts = {HA: expected, PERSIST: carried[:, step]}
        for name, predicted in forecasts.items():
            totals[name].update(truth, predicted, mask)
            scores.append(dict(model=name, minutes=minutes, **masked_metrics(truth, predicted, mask)))
            source = levels if name == HA else sources
            labels = ("weekday_slot", "slot", "sensor", "global") if name == HA else (
                "last_visible", None, "sensor", "global")
            for level, label in enumerate(labels):
                if label:
                    selected = source == level
                    usage.append(dict(model=name, minutes=minutes, source=label,
                                      predictions=selected.sum(), scored=mask[selected].sum()))
        if step == data.config.horizon - 1:
            plot_speeds(data, rows, forecasts)

    pooled = pd.DataFrame([dict(model=name, **metrics.result()) for name, metrics in totals.items()])
    horizons = pd.DataFrame(scores)
    fallback = pd.DataFrame(usage)
    for file, table in (("validation_metrics", pooled), ("horizon_comparison", horizons),
                        ("fallback_usage", fallback)):
        table.to_csv(OUTPUT / f"{file}.csv", index=False)
    print(pooled.to_string(index=False), horizons.to_string(index=False),
          fallback.groupby(["model", "source"])[["predictions", "scored"]].sum(), sep="\n")
    plot_errors(horizons)


if __name__ == "__main__":
    main()
