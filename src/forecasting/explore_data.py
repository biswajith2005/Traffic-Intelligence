"""Descriptive statistics only. No results are used to fit preprocessing."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data_loader import ROOT, load_metr_la
from .preprocess import observation_mask

EDA = ROOT / "outputs" / "forecasting" / "eda"


def statistics(values):
    return dict(minimum=values.min(), maximum=values.max(), mean=values.mean(),
                median=np.median(values), population_std=values.std())


def summarize(raw, mask, directory):
    values = raw.to_numpy()
    valid = mask.to_numpy().astype(bool)
    quality = dict(rows=len(raw), sensors=raw.shape[1], cells=values.size,
                   speed_dtype=str(values.dtype), timestamp_dtype=str(raw.index.dtype),
                   sensor_dtype=str(raw.columns.dtype), nan=np.isnan(values).sum(),
                   zero=(values == 0).sum(), negative=(values < 0).sum(),
                   infinite=np.isinf(values).sum(), missing=(~valid).sum(),
                   missing_pct=100 * (~valid).mean(), observed=valid.sum(),
                   duplicates=raw.index.duplicated().sum(),
                   irregular=(raw.index[1:] - raw.index[:-1] != pd.Timedelta(minutes=5)).sum())
    summary = pd.DataFrame({"raw_finite": statistics(values[np.isfinite(values)]),
                            "observed": statistics(values[valid])})
    sensors = pd.DataFrame({"missing": len(raw) - mask.sum(),
                            "missing_pct": 100 * (1 - mask.mean())})
    pd.Series(quality).to_csv(directory / "quality.csv", header=["value"])
    summary.to_csv(directory / "statistics.csv")
    sensors.to_csv(directory / "sensors.csv")
    print(pd.Series(quality), summary, sensors.nlargest(10, "missing_pct"),
          sensors.missing_pct.describe(), sep="\n")


def traffic_patterns(observed, directory):
    # Weight every observed sensor reading equally.
    rows = pd.DataFrame({"total": observed.sum(axis=1), "count": observed.count(axis=1)})
    rows["hour"] = rows.index.hour
    rows["day"] = np.where(rows.index.day_of_week < 5, "Weekday", "Weekend")

    def means(keys):
        grouped = rows.groupby(keys)[["total", "count"]].sum()
        return grouped.total / grouped["count"]

    hourly = means(["hour", "day"]).unstack()
    hourly["Overall"] = means("hour")
    daily = means("day")
    hourly.to_csv(directory / "hourly.csv")
    daily.to_csv(directory / "day_type.csv", header=["mean_mph"])
    print(hourly, daily, sep="\n")
    return hourly


def plot_data(observed, mask, hourly, directory):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.titlelocation": "left"})
    teal = "#00796b"

    def save(ax, file, title, x, y):
        ax.set(title=title, xlabel=x, ylabel=y)
        ax.figure.savefig(directory / f"{file}.png", dpi=150, bbox_inches="tight")
        plt.close(ax.figure)

    _, ax = plt.subplots(figsize=(9, 4))
    values = observed.to_numpy()
    ax.hist(values[np.isfinite(values)], bins=70, color=teal)
    save(ax, "distribution", "Observed traffic speeds", "Speed (mph)", "Readings")

    for file, columns, title in [
        ("hourly", ["Overall"], "Average speed by hour"),
        ("week", ["Weekday", "Weekend"], "Weekday and weekend speeds")]:
        _, ax = plt.subplots(figsize=(9, 4))
        hourly[columns].plot(ax=ax, marker="o", color=[teal, "#bd4928"], legend=len(columns)>1)
        ax.set_xticks(range(24))
        ax.grid(axis="y", alpha=.2)
        save(ax, file, title, "Hour as recorded", "Mean speed (mph)")

    _, ax = plt.subplots(figsize=(11, 4))
    ax.bar(range(mask.shape[1]), 100 * (1 - mask.mean()), color=teal)
    save(ax, "missing", "Missing readings by sensor", "Sensor index in metadata", "Missing (%)")

    week = observed.loc["2012-03-05":"2012-03-11"]
    _, ax = plt.subplots(figsize=(11, 5))
    ax.imshow(week.isna().to_numpy().T, aspect="auto", interpolation="nearest",
              cmap=matplotlib.colors.ListedColormap(["#edf1f4", "#ac311c"]), vmin=0, vmax=1)
    ax.set_xticks(range(0, len(week), 288), week.index[::288].strftime("%a %d"))
    save(ax, "heatmap", "Missing readings in red | 5–11 March 2012",
         "Day (ticks mark midnight)", "Sensor index in metadata")

    order = mask.sum().sort_values(kind="stable").index
    fig, axes = plt.subplots(3, 1, figsize=(11, 6), sharex=True, sharey=True)
    for ax, sensor in zip(axes, order[[0, len(order)//2, -1]]):
        ax.plot(week.index, week[sensor], lw=.8, color=teal)
        ax.set_ylabel(f"{sensor}\nmph")
    axes[0].set_title("Low, median and high coverage sensors | gaps indicate missing readings")
    fig.autofmt_xdate()
    fig.savefig(directory / "traces.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    EDA.mkdir(parents=True, exist_ok=True)
    raw = load_metr_la()
    mask = observation_mask(raw)
    summarize(raw, mask, EDA)
    observed = raw.where(mask.eq(1))
    hourly = traffic_patterns(observed, EDA)
    plot_data(observed, mask, hourly, EDA)


if __name__ == "__main__":
    main()
