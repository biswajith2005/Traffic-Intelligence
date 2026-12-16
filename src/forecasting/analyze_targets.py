"""Fit the training reference and summarize actual forecasting samples."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data_loader import ROOT
from .scaler import SensorScaler
from .targets import FreeFlow, TargetSequences, UNKNOWN, LOW, MEDIUM, HIGH

OUTPUT = ROOT / "outputs" / "forecasting" / "targets"


def percent(count, total):
    return 100 * count / total if total else np.nan


def summarize(data):
    counts = np.zeros(4, dtype=np.int64)
    positives = negatives = eligible = 0
    for window in data:
        counts += np.bincount((window.severity + 1).ravel(), minlength=4)
        positives += np.count_nonzero(window.warning == 1)
        negatives += np.count_nonzero(window.warning == 0)
        eligible += np.count_nonzero(window.warning_eligible)

    origins = slice(data.config.history - 1, len(data.times) - data.config.horizon,
                    data.config.stride)
    state = data.states[origins]
    minutes = data.minutes[origins]
    completed = minutes[np.isfinite(minutes)]
    censored = data.censored[origins].sum()
    active = (state >= MEDIUM).sum()
    valid = positives + negatives
    summary = dict(windows=len(data), origin_cells=state.size, low_origins=(state == LOW).sum(),
                   missing_origins=(state == UNKNOWN).sum(), already_high=(state == HIGH).sum(),
                   active=active, completed=len(completed), censored=censored,
                   unknown_active=active - len(completed) - censored,
                   over_30_min=(completed > 30).sum(), eligible=eligible,
                   ineligible=state.size - eligible, unknown_eligible=eligible - valid,
                   positive=positives, negative=negatives, positive_pct=percent(positives, valid),
                   negative_per_positive=negatives / positives if positives else np.nan)
    for label, count in zip(("unknown", "low", "medium", "high"), counts):
        summary[label] = count
        summary[label + "_pct"] = percent(count, counts.sum())
        if label != "unknown":
            summary[label + "_valid_pct"] = percent(count, counts[1:].sum())
    return summary, pd.Series(completed).describe(percentiles=[.25, .5, .75, .95])


def plot(summary, durations, flow):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    a, b, c, d = axes.flat
    a.hist(flow.mph, bins=18, color="#13756a")
    a.set(title="Training reference across 207 sensors", xlabel="Free-flow speed (mph)", ylabel="Sensors")
    summary[["low_pct", "medium_pct", "high_pct", "unknown_pct"]].plot.barh(
        stacked=True, ax=b, color=["#13756a", "#ecaf38", "#ae3937", "#b8c1cc"])
    b.legend(["Low", "Medium", "High", "Unknown"], ncol=2, loc="upper center",
             bbox_to_anchor=(.5, -.18))
    b.set(title="Future severity", xlabel="Share of all target cells (%)")
    durations[["50%", "75%", "95%"]].plot.bar(ax=c, rot=0, color=["#13756a", "#477695", "#cf8130"])
    c.set(title="Time to observed recovery", ylabel="Minutes", xlabel="Split")
    rates = summary.positive_pct
    bars = d.bar(rates.index, rates, color="#ae3937")
    d.bar_label(bars, fmt="%.2f%%", padding=3)
    d.margins(y=.2)
    d.set(title="New High within 30 minutes", ylabel="Positive share of known eligible events (%)")
    fig.savefig(OUTPUT / "overview.png", dpi=160)
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    FreeFlow.fit_training().save()
    flow = FreeFlow.load()
    scaler = SensorScaler.load()
    pd.DataFrame({"sensor_id": flow.sensor_ids, "mph": flow.mph}).to_csv(
        OUTPUT / "free_flow.csv", index=False)
    summaries, durations, references = {}, {}, {}
    for split in ("train", "validation", "test"):
        data = TargetSequences(split, scaler, flow)
        summaries[split], durations[split] = summarize(data)
        references[split] = pd.Series(flow.mph).describe()
    tables = [pd.DataFrame(records).T for records in (summaries, durations, references)]
    for name, table in zip(("summary", "duration_minutes", "reference_mph"), tables):
        table.to_csv(OUTPUT / f"{name}.csv", index_label="split")
        print(table.T.to_string())
    plot(*tables[:2], flow)


if __name__ == "__main__":
    main()
