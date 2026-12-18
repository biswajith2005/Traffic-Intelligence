"""Paired speed and severity comparisons on validation only."""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .congestion_severity import predict_severity
from .evaluate_gru_attention import fixed_masks
from .evaluate_severity import confusion, load_masks, metrics
from .gru_attention_model import AttentionForecast
from .historical_average import HistoricalAverage
from .metrics import masked_metrics
from .sequences import ForecastSequences
from .targets import FreeFlow, severity_labels
from .train_gru_attention_dropout import CHECKPOINT, CONTROL, OUTPUT, WINDOW, SensorScaler

SEEDS = (101, 102, 103, 104, 105)
MEASURES = ["mae_mph", "rmse_mph", "mape_pct", "accuracy", "macro_f1", "high_precision", "high_recall"]


def configurations(ids):
    for pct, mask in load_masks(ids).items():
        yield 42, pct, mask
    for seed in SEEDS:
        for pct, mask in fixed_masks(ids, seed):
            if pct in (25, 50, 75):
                yield seed, pct, mask


def inference(model, data, times, available):
    results, fallback = [], []
    for first in range(0, len(data), 128):
        sl = slice(first, first+128)
        past = np.asarray(data.starts[sl])[:, None] + np.arange(WINDOW.history)
        pred, used = model.predict(data.mph[past], data.mask[past], data.sensor_ids,
                                   times[sl], available, return_fallback=True)
        results.append(pred)
        fallback.append(used)
    return np.concatenate(results), np.concatenate(fallback)


def compare(truth, valid, labels, prediction, available, flow):
    if not np.isfinite(prediction).all():
        raise ValueError("Invalid speed forecast")
    severity = predict_severity(prediction, flow.sensor_ids, flow).labels
    for group, sensors in (("all", np.ones_like(available)), ("visible", available), ("hidden", ~available)):
        for h in range(WINDOW.horizon+1):
            index = (slice(None), h-1 if h else slice(None))
            use = valid[index] & sensors
            speed = masked_metrics(truth[index], prediction[index], use)
            counts = confusion(labels[index][use], severity[index][use])
            overall, classes = metrics(counts)
            if overall["valid_count"] != speed["valid_count"]:
                raise ValueError("Severity and speed denominators disagree")
            yield dict(group=group, minutes=h*WINDOW.interval_minutes, **speed,
                       accuracy=overall["accuracy"], macro_f1=overall["macro_f1"],
                       high_precision=classes[2]["precision"] if use.any() else np.nan,
                       high_recall=overall["high_recall"])


def evaluate(name, data, flow, future, ha, device):
    start = time.perf_counter()
    times = data.times[future]
    truth, valid = data.mph[future], data.mask[future].astype(bool)
    labels = severity_labels(truth, valid, flow)
    path = {"Control": CONTROL, "Dropout": CHECKPOINT}.get(name)
    if path:
        forecast = AttentionForecast.load(path=path, device=device)
        state = torch.load(path, map_location="cpu", weights_only=True)
        report = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
        if state["epoch"] != report["best_epoch"] or not all(
                torch.isfinite(p).all() for p in forecast.model.parameters()):
            raise ValueError("Checkpoint verification failed")
    rows = []
    for seed, pct, available in configurations(data.sensor_ids):
        if path:
            prediction, used = inference(forecast, data, times, available)
            np.testing.assert_array_equal(prediction[used], ha[used])
            if pct == 100 and not used.all():
                raise ValueError("Expected complete fallback")
        else:
            prediction, used = ha, np.zeros(len(data), bool)
        for result in compare(truth, valid, labels, prediction, available, flow):
            rows.append(dict(model=name, seed=seed, hidden_pct=pct, hidden=int((~available).sum()),
                             fallback_windows=int(used.sum()), **result))
        print(name, seed, pct, round(time.perf_counter()-start, 2), flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT/f"{name.lower()}_results.csv", index=False)
    return frame


def plots(pooled, history):
    fig, ax = plt.subplots(figsize=(8, 4))
    for column in ["train_loss", "validation_loss", "val_0", "val_25", "val_50", "val_75"]:
        ax.plot(history.epoch, history[column], label=column)
    ax.axvline(history.loc[history.validation_loss.idxmin(), "epoch"], ls=":", color="black")
    ax.set(xlabel="Epoch", ylabel="Standardized MAE", title="Sensor dropout | checkpoint selection")
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(OUTPUT/"loss.png", dpi=150)
    plt.close(fig)
    for field, label in [("mae_mph", "MAE (mph)"), ("high_recall", "High recall")]:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
        for ax, group in zip(axes, ("all", "visible", "hidden")):
            for model, rows in pooled[pooled.group == group].groupby("model"):
                selected = rows[(rows.seed != 42) | rows.hidden_pct.isin([0, 100])]
                stat = selected.groupby("hidden_pct")[field].agg(["mean", "std"]).dropna(subset=["mean"])
                ax.errorbar(stat.index, stat["mean"], yerr=stat["std"].fillna(0),
                            marker="o", capsize=4, label=model)
            ax.set(xlabel="Locations hidden (nominal %)", title=group.capitalize(), xticks=[0,25,50,75,100])
        axes[0].set_ylabel(label)
        axes[0].legend()
        fig.suptitle("Validation | partial coverage shows mean and SD over five masks")
        fig.tight_layout()
        fig.savefig(OUTPUT/f"{field}.png", dpi=150)
        plt.close(fig)


def summarize(frame):
    keys = ["seed", "hidden_pct", "group", "minutes"]
    groups = frame.groupby(keys)
    if not groups.valid_count.nunique().eq(1).all() or not groups.size().eq(3).all():
        raise ValueError("Unpaired evaluation rows")
    pooled = frame[frame.minutes == 0]
    pooled.to_csv(OUTPUT/"overall.csv", index=False)
    frame[frame.minutes > 0].to_csv(OUTPUT/"horizons.csv", index=False)
    pooled[pooled.seed == 42].to_csv(OUTPUT/"task8_comparison.csv", index=False)
    stats = frame[frame.seed != 42].groupby(["model", *keys[1:]])[MEASURES].agg(["mean", "std"])
    stats.columns = ["_".join(c) for c in stats.columns]
    stats.to_csv(OUTPUT/"robustness.csv")
    paired = frame.set_index(["model", *keys])[MEASURES]
    delta = paired.loc["Dropout"] - paired.loc["Control"]
    delta.to_csv(OUTPUT/"paired_differences.csv")
    by_lead = frame[(frame.minutes > 0) & (frame.seed == 42)]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for col, (pct, group) in enumerate([(0, "all"), (50, "hidden")]):
        subset = by_lead[(by_lead.hidden_pct == pct) & (by_lead.group == group)]
        for name, rows in subset.groupby("model"):
            axes[0, col].plot(rows.minutes, rows.mae_mph, "o-", label=name)
            axes[1, col].plot(rows.minutes, rows.high_recall, "o-")
        axes[0, col].set_title("Full coverage" if col == 0 else "104 hidden sensors | hidden only")
        axes[1, col].set_xlabel("Lead (minutes)")
    axes[0, 0].set_ylabel("MAE (mph)")
    axes[1, 0].set_ylabel("High recall")
    axes[0, 0].legend()
    fig.suptitle("Task 8 masks | validation by forecast horizon")
    fig.tight_layout()
    fig.savefig(OUTPUT/"horizon_comparison.png", dpi=150)
    plt.close(fig)
    history = pd.read_csv(OUTPUT/"training_history.csv")
    config = json.loads(CHECKPOINT.with_suffix(".json").read_text(encoding="utf8"))
    if history.loc[history.validation_loss.idxmin(), "epoch"] != config["best_epoch"]:
        raise ValueError("Saved checkpoint and objective disagree")
    plots(pooled, history)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "references", "dropout"], default="all")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data = ForecastSequences("validation", SensorScaler.load())
    flow = FreeFlow.load()
    if not np.array_equal(flow.sensor_ids, data.sensor_ids):
        raise ValueError("Sensor order mismatch")
    future = np.asarray(data.starts)[:, None]+WINDOW.history+np.arange(WINDOW.horizon)
    ha = HistoricalAverage.load().predict(data.times[future], data.sensor_ids)
    masks = pd.DataFrame({"sensor_id": data.sensor_ids})
    for seed, pct, available in configurations(data.sensor_ids):
        masks[f"visible_{seed}_{pct}"] = available.astype(int)
    masks.to_csv(OUTPUT/"availability.csv", index=False)
    frames = []
    for name in ("Historical", "Control", "Dropout"):
        if args.stage == "references" and name == "Dropout":
            return
        if args.stage == "dropout" and name != "Dropout":
            frames.append(pd.read_csv(OUTPUT/f"{name.lower()}_results.csv"))
        else:
            frames.append(evaluate(name, data, flow, future, ha, device))
    summarize(pd.concat(frames, ignore_index=True))


if __name__ == "__main__":
    main()
