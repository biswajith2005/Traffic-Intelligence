"""Paired validation-only assessment of state, conditional onset and joint risk."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
import torch

from .congestion_severity import predict_severity
from .coverage_aware_probability import CHECKPOINT, CoverageProbability, OUTPUT, combine
from .evaluate_probability import scores, matched_events
from .evaluate_severity import load_masks
from .severe_probability import GRID, ROOT, OnsetModel, block
from .targets import HIGH

TASKS = ("state", "conditional", "joint")
MASK_FILE = ROOT/"outputs"/"forecasting"/"gru_attention_dropout"/"availability.csv"


def masks(ids):
    frame = pd.read_csv(MASK_FILE, dtype={"sensor_id": str})
    if not np.array_equal(ids, frame.sensor_id):
        raise ValueError("Sensor order mismatch")
    original = load_masks(ids)
    for name in frame.columns[1:]:
        _, seed, pct = name.split("_")
        available = frame[name].to_numpy(bool)
        if int(seed) == 42:
            np.testing.assert_array_equal(available, original[int(pct)])
        yield int(seed), int(pct), available


def populations(states, events):
    return dict(state=np.where(states < 0, -1, states == HIGH),
                conditional=events, joint=np.where(states == HIGH, 0, events))


def predict_split(model, control, data, mask, t, available):
    results = {}
    for i in range(0, len(t), 32):
        rows = t[i:i+32]
        past = rows[:, None]+np.arange(1-GRID.history, 1)
        args = data.values[past], mask.values[past], data.columns, data.index[rows], available
        probs, raw, state, _, live, mph, times = model.estimate(*args)
        ctrl_state, _, baseline = control.estimate(*args)
        np.testing.assert_array_equal(state, ctrl_state)
        severity = predict_severity(mph, data.columns, model.flow, times)
        events = np.where(live, (severity.labels == HIGH).any(axis=1), -1)
        batch = {"deterministic": events}
        for label, values in (("Heads", probs), ("Raw", raw)):
            batch.update({(task, label): p for task, p in zip(TASKS, values)})
        for label in ("Sigmoid", "Historical", "Global"):
            p = baseline[label]
            batch["conditional", label] = p
            batch["joint", label] = np.where(state == HIGH, 0., p)
        for key, value in batch.items():
            results.setdefault(key, []).append(value)
    return {k: np.concatenate(v) for k, v in results.items()}


def summarize(y, p, info, rows, curves, axes=None):
    known = y >= 0
    keep = known & np.isfinite(p)
    n = int(known.sum())
    row = dict(**info, population=n, events=int((y == 1).sum()),
               population_rate=float(y[known].mean()) if n else np.nan,
               n=int(keep.sum()), coverage=float(keep.sum()/n) if n else np.nan)
    if keep.any():
        actual, pred = y[keep], p[keep]
        stats, curve = scores(actual, pred)
        row.update(stats)
        curves.append(curve.assign(**info))
        if axes is not None and info["model"] != "Global":
            precision, recall, _ = precision_recall_curve(actual, pred)
            axes[0].step(recall, precision, where="post", label=info["model"])
            c = curve.dropna()
            axes[1].plot(c.mean_probability, c.event_rate, "o-", label=info["model"])
    rows.append(row)


def main():
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CoverageProbability.load(device=device)
    control = OnsetModel.load()
    np.testing.assert_array_equal(model.flow.mph, control.flow.mph)
    data, mask, t, state, y, report = block("assessment", model.flow)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT/"assessment.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    truth = populations(state, y)
    with np.load(CHECKPOINT.with_suffix(".npz")) as hist:
        np.testing.assert_array_equal(hist["ids"], model.flow.sensor_ids)
        hour = data.index[t].hour.to_numpy()
        q, c = hist["state"][hour], hist["onset"][hour]
    rows, curves, detection = [], [], []
    figs = [plt.subplots(3, 2, figsize=(11, 12)) for _ in range(2)]
    for seed, pct, available in masks(model.flow.sensor_ids):
        predictions = predict_split(model, control, data, mask, t, available)
        event = predictions.pop("deterministic")
        # Offline sensor/hour reference is always available, even without a live feed.
        visible_state = np.where(available, state, -1)
        prior = combine(visible_state, q, c, np.ones_like(y, bool))
        for task, p in zip(TASKS, prior):
            predictions[task, "HourPrior"] = p
        for group, loc in (("all", np.ones_like(available)), ("visible", available), ("hidden", ~available)):
            meta = dict(seed=seed, hidden_pct=pct, group=group, sensors=int(loc.sum()))
            for (task, label), p in predictions.items():
                plot = None
                if seed == 42 and pct == 50 and group != "all":
                    plot = [axes[TASKS.index(task), int(group == "hidden")] for _, axes in figs]
                summarize(truth[task][:, loc], p[:, loc], dict(**meta, task=task, model=label),
                          rows, curves, plot)
            valid = (y >= 0) & loc & (event >= 0)
            if valid.any():
                matched = matched_events(y[valid], predictions["conditional", "Heads"][valid], event[valid])
                matched["method"] = ["Dropout future High", "Heads equal count"]
                detection.append(matched.assign(**meta))
        print(seed, pct, flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT/"metrics.csv", index=False)
    frame[frame.task == "state"].to_csv(OUTPUT/"current_state.csv", index=False)
    frame.iloc[:, :12].to_csv(OUTPUT/"coverage.csv", index=False)
    pd.concat(curves).to_csv(OUTPUT/"calibration.csv", index=False)
    det = pd.concat(detection)
    det.to_csv(OUTPUT/"deterministic.csv", index=False)
    for name, df, keys, cols in [
        ("robustness", frame, ["task", "model"], ["ap","roc_auc","brier","log_loss","ece",
                                                 "coverage","prevalence","population_rate"]),
        ("detection_robustness", det, ["method"], ["precision","recall","f1"])]:
        stats = df[df.seed != 42].groupby(["hidden_pct","group",*keys])[cols].agg(["mean","std"])
        stats.columns = ["_".join(pair) for pair in stats.columns]
        stats.to_csv(OUTPUT/(name+".csv"))
    for (fig, axes), name in zip(figs, ("precision_recall", "reliability")):
        for i, task in enumerate(TASKS):
            for j, group in enumerate(("visible", "hidden")):
                ax = axes[i,j]
                ax.set(title=f"{task.capitalize()} | {group}", xlim=(0,1), ylim=(0,1.03))
                if name == "reliability":
                    ax.plot([0,1],[0,1],"k--", alpha=.4)
                    ax.set(xlabel="Mean probability", ylabel="Observed rate")
                else:
                    ax.set(xlabel="Recall", ylabel="Precision")
                ax.legend(fontsize=8, loc="lower left" if name == "precision_recall" else "upper left")
        fig.suptitle("Validation | Task 8 mask with 104 hidden locations")
        fig.tight_layout()
        fig.savefig(OUTPUT/(name+".png"), dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
