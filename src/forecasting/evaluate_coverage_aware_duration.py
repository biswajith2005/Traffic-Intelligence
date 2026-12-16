"""Assess frozen duration models on the final development block only."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .congestion_duration import (GRID, LIMIT, METHODS, DurationModel, forecast_recovery)
from .congestion_severity import predict_severity
from .coverage_aware_duration import CHECKPOINT, OUTPUT, CoverageDuration
from .evaluate_coverage_aware_probability import masks
from .evaluate_duration import duration_metrics, recovery_metrics, fraction
from .evaluate_probability import scores
from .targets import LOW, MEDIUM, UNKNOWN
from .train_coverage_aware_duration import duration_block


def recovery_truth(states, t, minutes):
    active = states[t] >= MEDIUM
    still_active = np.stack([states[t+i] >= MEDIUM for i in range(1, GRID.horizon+1)]).all(0)
    return minutes <= LIMIT, active & (np.isfinite(minutes) | still_active)


def predict(model, control, data, mask, t, available, prior):
    blocks = []
    for i in range(0, len(t), 32):
        rows = t[i:i+32]
        past = rows[:, None]+np.arange(1-GRID.history, 1)
        args = data.values[past], mask.values[past], data.columns, data.index[rows], available
        q, minutes, state, _, live, mph, times = model.estimate(*args)
        origin, _, baseline = control.estimate(*args)
        np.testing.assert_array_equal(state, origin)
        future = predict_severity(mph, data.columns, model.flow, times).labels
        # Evaluate the trajectory under the same active-condition hypothesis.
        hypothesis = np.where(live & (state != LOW), MEDIUM, UNKNOWN)
        point, beyond = forecast_recovery(hypothesis, future)
        blocks.append(dict(probability=q, Heads=minutes, Historical=baseline[METHODS[0]][0],
                           XGBoost=baseline[METHODS[2]][0], Trajectory=point, beyond=beyond,
                           SensorPrior=np.where(live & (state != LOW), prior, np.nan)))
    result = {key: np.concatenate([row[key] for row in blocks]) for key in blocks[0]}
    return result.pop("probability"), result.pop("beyond"), result


def classification(origin, q):
    known = origin != UNKNOWN
    valid = known & np.isfinite(q)
    p = q[valid]
    y = origin[valid] >= MEDIUM
    result = dict(known=int(known.sum()), issued=len(p), coverage=fraction(len(p), int(known.sum())),
                  actual_active=int((origin >= MEDIUM).sum()))
    if len(p):
        stats, _ = scores(y.astype(int), p)
        tp = int((y & (p >= .5)).sum())
        flagged = int((p >= .5).sum())
        result.update(**stats, accuracy=((p >= .5) == y).mean(), flagged=flagged, tp=tp,
                      precision=fraction(tp, flagged), recall=fraction(tp, int(y.sum())),
                      f1=fraction(2*tp, flagged+int(y.sum())))
    return result


def figures(actual, predictions):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (group, (loc, values)) in zip(axes, predictions.items()):
        for method, point in values.items():
            valid = loc & np.isfinite(actual) & np.isfinite(point)
            if valid.any():
                errors = np.sort(np.abs(point[valid]-actual[valid]))
                ax.plot(errors, np.arange(1, len(errors)+1)/len(errors),
                        label=f"{method} ({len(errors):,})")
        ax.set(xlabel="Absolute error (minutes)", ylabel="Cumulative fraction", title=group,
               xscale="symlog", ylim=(0,1.02))
        ax.legend(fontsize=8)
    fig.suptitle("Task 8 mask with 104 hidden | available point estimates")
    fig.tight_layout()
    fig.savefig(OUTPUT/"error_distribution.png", dpi=150)
    plt.close(fig)


def summarize(frame, file, keys, cols):
    frame.to_csv(OUTPUT/(file+".csv"), index=False)
    stats = frame[frame.seed != 42].groupby(["hidden_pct", "group", *keys])[cols].agg(["mean","std"])
    stats.columns = ["_".join(pair) for pair in stats.columns]
    stats.to_csv(OUTPUT/(file+"_robustness.csv"))
    return stats.reset_index()


def plots(metrics, state):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, group in zip(axes[:2], ("visible", "hidden")):
        subset = metrics[(metrics.group == group) & (metrics.subset == "completed")]
        for method, rows in subset.groupby("method"):
            if rows.mae_mean.notna().any() and method != "Trajectory":
                ax.errorbar(rows.hidden_pct, rows.mae_mean, yerr=rows.mae_std, label=method,
                            marker="o", capsize=4)
        ax.set(title=group.capitalize(), ylabel="MAE (minutes)")
        ax.legend()
    hidden = state[state.group == "hidden"]
    for field in ("precision", "recall", "ap"):
        axes[2].errorbar(hidden.hidden_pct, hidden[field+"_mean"], yerr=hidden[field+"_std"],
                         label=field, marker="o", capsize=4)
    axes[2].set(title="Hidden active-state classification", ylim=(0,1))
    axes[2].legend()
    for ax in axes:
        ax.set(xlabel="Locations hidden (%)", xticks=[25,50,75])
    fig.suptitle("Five additional masks | mean and sample SD")
    fig.tight_layout()
    fig.savefig(OUTPUT/"robustness.png", dpi=150)
    plt.close(fig)


def main():
    torch.set_num_threads(4)
    model = CoverageDuration.load(device="cuda" if torch.cuda.is_available() else "cpu")
    control = DurationModel.load()
    data, mask, t, states, actual, _, report = duration_block("assessment", model.flow)
    truth, known = recovery_truth(states, t, actual)
    report.update(recovery_known=int(known.sum()), recovery_positive=int(truth.sum()))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT/"assessment.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    with np.load(CHECKPOINT.with_suffix(".npz")) as saved:
        np.testing.assert_array_equal(saved["ids"], data.columns)
        prior = saved["mean"]
    duration, recovery, current, coverage = [], [], [], []
    origin = states[t]
    for seed, pct, available in masks(model.flow.sensor_ids):
        q, beyond, predictions = predict(model, control, data, mask, t, available, prior)
        if seed == 42 and pct == 50:
            figures(actual, {"Visible": (available, predictions), "Hidden": (~available, predictions)})
        for group, loc in (("all", np.ones_like(available)), ("visible", available), ("hidden", ~available)):
            meta = dict(seed=seed, hidden_pct=pct, group=group, sensors=int(loc.sum()))
            current.append(dict(**meta, **classification(origin[:, loc], q[:, loc])))
            complete = np.isfinite(actual) & loc
            common = complete & np.isfinite(predictions["Trajectory"]) & np.isfinite(predictions["Heads"])
            for method, point in predictions.items():
                info = dict(**meta, method=method)
                limit = beyond if method == "Trajectory" else point > LIMIT
                rec = recovery_metrics(truth, known & loc, point, limit)
                recovery.append(dict(**info, **rec))
                for subset, select in (("completed", complete), ("short", complete & (actual <= 30)),
                         ("medium", complete & (actual > 30) & (actual <= 60)),
                         ("long", complete & (actual > 60)), ("trajectory_points", common)):
                    stats = duration_metrics(actual[select], point[select], limit[select])
                    duration.append(dict(**info, subset=subset, **stats))
                    if subset == "completed":
                        n = int((loc & (origin >= MEDIUM)).sum())
                        valid = int((loc & (origin >= MEDIUM) & np.isfinite(point)).sum())
                        coverage.append(dict(**info, active=n, point_count=valid, active_coverage=fraction(valid,n),
                                             completed=stats["eligible"], completed_coverage=stats["coverage"],
                                             recovery_coverage=rec["coverage"], beyond_only=stats["beyond_only"]))
            # Separately score a diagnostic operational gate without changing conditional predictions.
            gated = complete & (q >= .5)
            duration.append(dict(**meta, method="Heads gated", subset="completed",
                                 **duration_metrics(actual[complete], np.where(gated, predictions["Heads"],
                                                    np.nan)[complete], np.zeros(int(complete.sum()), bool))))
        print(seed, pct, flush=True)
    metrics = summarize(pd.DataFrame(duration), "duration", ["method","subset"],
                        ["mae","rmse","median_ae","coverage"])
    summarize(pd.DataFrame(recovery), "recovery", ["method"],
              ["accuracy","precision","recall","specificity","f1","coverage"])
    state = summarize(pd.DataFrame(current), "current_state", [],
                      ["accuracy","precision","recall","f1","ap","roc_auc","brier","ece","coverage"])
    summarize(pd.DataFrame(coverage), "coverage", ["method"],
              ["active_coverage","completed_coverage","recovery_coverage"])
    plots(metrics[metrics.method != "Heads gated"], state)


if __name__ == "__main__":
    main()
