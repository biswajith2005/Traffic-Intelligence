"""Validation-only duration and recovery comparisons."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .congestion_duration import (DELTA, GRID, LIMIT, METHODS, OUTPUT, DurationModel,
                                  forecast_recovery, split_targets, target_counts)
from .evaluate_severity import load_masks
from .gru_attention_model import AttentionForecast
from .targets import HIGH, MEDIUM


def fraction(num, denom):
    return num / denom if denom else np.nan


def duration_metrics(actual, predicted, beyond):
    eligible = np.isfinite(actual)
    point = eligible & np.isfinite(predicted)
    error = predicted[point] - actual[point]
    size = int(eligible.sum())
    unknown = int((eligible & ~point & ~beyond).sum())
    return dict(eligible=size, valid_count=len(error), coverage=fraction(len(error), size),
                beyond_only=int((eligible & ~point & beyond).sum()), unknown=unknown,
                unknown_rate=fraction(unknown, size),
                mae=np.abs(error).mean() if len(error) else np.nan,
                rmse=np.sqrt(np.mean(error**2)) if len(error) else np.nan,
                median_ae=np.median(np.abs(error)) if len(error) else np.nan)


def recovery_metrics(truth, known, predicted, beyond):
    valid = known & (np.isfinite(predicted) | beyond)
    y, p = truth[valid], predicted[valid] <= LIMIT
    tp, fp = int((y & p).sum()), int((~y & p).sum())
    tn, fn = int((~y & ~p).sum()), int((y & ~p).sum())
    return dict(eligible=known.sum(), valid_count=len(y), coverage=fraction(len(y), known.sum()),
                tp=tp, fp=fp, tn=tn, fn=fn, accuracy=fraction(tp+tn, len(y)),
                precision=fraction(tp, tp+fp), recall=fraction(tp, tp+fn),
                specificity=fraction(tn, tn+fp), f1=fraction(2*tp, 2*tp+fp+fn))


def predict_split(model, forecast, data, mask, origins, available):
    result = {name: (np.full((len(origins), len(available)), np.nan),
                     np.zeros((len(origins), len(available)), bool)) for name in METHODS}
    for first in range(0, len(origins), 32):
        sl = slice(first, first+32)
        t = origins[sl]
        rows = t[:, None] - np.arange(GRID.history)[::-1]
        _, _, estimates = model.estimate(data.values[rows], mask.values[rows], data.columns,
                                         data.index[t], available, forecast)
        for name, (minutes, beyond) in estimates.items():
            result[name][0][sl] = minutes
            result[name][1][sl] = beyond
    return result


def plots(actual, predictions, overall):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    errors, err_axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, err_ax, name in zip(axes, err_axes, METHODS):
        point = predictions[name][0]
        valid = np.isfinite(actual) & np.isfinite(point)
        x, y = actual[valid], point[valid]
        ax.hexbin(x, y, gridsize=44, bins="log", mincnt=1, cmap="viridis")
        end = max(x.max(), y.max())
        ax.plot([0, end], [0, end], "--", color="#c65130", lw=1)
        ax.set(title=f"{name} | n={len(x):,}", xlabel="Actual minutes")
        err_ax.hist(y-x, bins=60, color="#17786e")
        err_ax.axvline(0, color="#ac422a", ls="--")
        err_ax.set(title=name, xlabel="Predicted minus actual minutes")
    axes[0].set_ylabel("Predicted minutes")
    err_axes[0].set_ylabel("Sensor-origin count")
    fig.suptitle("Validation point estimates | log density, dashed line = perfect prediction")
    errors.suptitle("Duration errors | available point estimates per method")
    for chart, file in [(fig, "actual_vs_predicted"), (errors, "errors")]:
        chart.savefig(OUTPUT / f"{file}.png", dpi=150)
        plt.close(chart)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for ax, subset in zip(axes, ("available", "common")):
        part = overall[overall.subset == subset].set_index("model")
        part[["mae", "rmse", "median_ae"]].plot.bar(ax=ax, rot=0, color=["#00796b","#485795","#ce7832"])
        ax.set(title=f"{subset.title()} point estimates", xlabel="", ylabel="Minutes")
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Validation errors | only the common panel uses identical cases")
    fig.savefig(OUTPUT / "comparison.png", dpi=150)
    plt.close(fig)


def main():
    torch.set_num_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    model = DurationModel.load()
    forecast = AttentionForecast.load(device="cuda" if torch.cuda.is_available() else "cpu")
    data, mask, origins, states, actual, censored = split_targets("validation", model.flow)
    origin = states[origins]
    future = states[origins[:, None] + np.arange(1, GRID.horizon+1)]
    short, long = forecast_recovery(origin, future)
    recovered = np.isfinite(short)
    known = recovered | long
    counts = target_counts(origin, actual, censored)
    counts.update(recovered_30=int(recovered.sum()), beyond_30=int(long.sum()),
                  unknown_30=int(((origin >= MEDIUM) & ~known).sum()))
    (OUTPUT / "validation_counts.json").write_text(json.dumps(counts, indent=2), encoding="utf8")
    print(counts)
    ranges = {"up_to_30": actual <= 30, "over_30_to_60": (actual > 30) & (actual <= 60),
              "over_60": actual > 60}
    severity = {"Medium": origin == MEDIUM, "High": origin == HIGH}
    overall, by_range, by_state, coverage, checks, binary = [], [], [], [], [], []
    for pct, available in load_masks(model.flow.sensor_ids).items():
        predictions = predict_split(model, forecast, data, mask, origins, available)
        print("Evaluated mask", pct, flush=True)
        common = np.isfinite(actual) & np.logical_and.reduce(
            [np.isfinite(predictions[name][0]) for name in METHODS])
        for name, (point, beyond) in predictions.items():
            for group, select in (("all", np.ones_like(available)), ("visible", available),
                                  ("hidden", ~available)):
                if not select.any():
                    continue
                key = dict(model=name, requested_pct=pct, group=group, sensors=int(select.sum()))
                checks.append({**key, **duration_metrics(actual[:, select], point[:, select], beyond[:, select])})
                binary.append({**key, **recovery_metrics(recovered[:, select], known[:, select],
                                                        point[:, select], beyond[:, select])})
            if pct:
                continue
            for subset, use in (("available", np.isfinite(actual)), ("common", common)):
                key = dict(model=name, subset=subset)
                overall.append({**key, **duration_metrics(actual[use], point[use], beyond[use]),
                                "fraction_of_completed":np.isfinite(point[use]).sum()/np.isfinite(actual).sum()})
                for label, groups, dest in (("range", ranges, by_range), ("severity", severity, by_state)):
                    for value, group_mask in groups.items():
                        pick = use & group_mask
                        dest.append({**key, label:value, **duration_metrics(actual[pick], point[pick], beyond[pick])})
            coverage.append(dict(model=name, active_origins=counts["active"],
                                 active_point_estimates=int(np.isfinite(point).sum()),
                                 common_count=int(common.sum()), common_coverage=common.sum()/counts["completed"],
                                 **duration_metrics(actual, point, beyond)))
        if not pct:
            plots(actual, predictions, pd.DataFrame(overall))
    for name, rows in (("overall_metrics", overall), ("duration_ranges", by_range),
                       ("severity_metrics", by_state), ("coverage", coverage),
                       ("missing_sensors", checks), ("recovery_30", binary)):
        pd.DataFrame(rows).to_csv(OUTPUT / f"{name}.csv", index=False)
    print(pd.DataFrame(overall).to_string(index=False))


if __name__ == "__main__":
    main()
