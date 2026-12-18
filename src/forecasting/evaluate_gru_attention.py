"""Full validation comparison and preliminary nested availability checks."""
import numpy as np
import pandas as pd
import torch

from .config import RANDOM_SEED
from .evaluate_gru import plots, plt
from .gru_attention_model import AttentionForecast, OUTPUT
from .gru_model import GRUForecast, OUTPUT as BASELINE, WINDOW
from .metrics import SpeedMetrics
from .sequences import ForecastSequences

LABEL = "GRU + Masked Attention"


def fixed_masks(sensor_ids, seed=RANDOM_SEED):
    order = np.random.default_rng(seed).permutation(len(sensor_ids))
    for percent in (0, 25, 50, 75, 100):
        available = np.ones(len(order), dtype=bool)
        available[order[:round(len(order)*percent/100)]] = False
        yield percent, available


def score(forecast, data, available, ids):
    groups = {name: SpeedMetrics() for name in ("all", "visible", "hidden")}
    horizons = [SpeedMetrics() for _ in range(WINDOW.horizon)]
    traces = []
    fallbacks = fallback_targets = 0
    for first in range(0, len(data), 32):
        starts = np.asarray(data.starts[first:first+32])[:, None]
        past = starts + np.arange(WINDOW.history)
        future = starts + WINDOW.history + np.arange(WINDOW.horizon)
        pred, used = forecast.predict(data.mph[past], data.mask[past], data.sensor_ids,
                                      data.times[future], available, return_fallback=True)
        if not np.isfinite(pred).all():
            raise ValueError("Nonfinite forecast")
        truth, valid = data.mph[future], data.mask[future]
        fallbacks += int(used.sum())
        fallback_targets += int(valid[used].sum())
        groups["all"].update(truth, pred, valid)
        groups["visible"].update(truth, pred, valid & available)
        groups["hidden"].update(truth, pred, valid & ~available)
        if available.all():
            for h, metric in enumerate(horizons):
                metric.update(truth[:, h], pred[:, h], valid[:, h])
            if first < 288:
                traces.append(pred[:288-first, -1][:, ids])
    details = dict(fallback_windows=fallbacks, fallback_valid_targets=fallback_targets)
    return groups, horizons, traces, details


def comparison(filename, rows):
    previous = pd.read_csv(BASELINE / filename)
    for row in rows:
        refs = previous if "minutes" not in row else previous[previous.minutes == row["minutes"]]
        if len(refs) != 4 or not refs.valid_count.eq(row["valid_count"]).all():
            raise ValueError("Validation coverage mismatch")
    # Replace the old GRU score only in this report so both GRUs share the fallback.
    result = pd.concat([previous[previous.model != "GRU"], pd.DataFrame(rows)], ignore_index=True)
    result.to_csv(OUTPUT / filename, index=False)
    return result


def main():
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    attention = AttentionForecast.load(device=device)
    base = GRUForecast.load(device=device)
    models = {"GRU": AttentionForecast(base.model, base.scaler, attention.fallback), LABEL: attention}
    data = ForecastSequences("validation", attention.scaler)
    ids = np.argsort(data.sensor_ids)[[0, len(data.sensor_ids)//2, -1]]
    masks = dict(fixed_masks(data.sensor_ids))
    pd.DataFrame({f"visible_{p}": v.astype(int) for p, v in masks.items()},
                 index=data.sensor_ids).to_csv(OUTPUT / "availability.csv", index_label="sensor_id")
    totals, leads, checks = [], [], []
    for percent, available in masks.items():
        for name, model in models.items():
            groups, horizons, traces, details = score(model, data, available, ids)
            print(percent, name, details, groups["all"].result(), flush=True)
            if not percent:
                totals.append(dict(model=name, **groups["all"].result()))
                leads.extend(dict(model=name, minutes=(h+1)*WINDOW.interval_minutes, **metric.result())
                             for h, metric in enumerate(horizons))
                if name == LABEL:
                    examples = np.concatenate(traces)
            for group, metric in groups.items():
                if group == "visible" and not available.any() or group == "hidden" and available.all():
                    continue
                checks.append(dict(model=name, seed=RANDOM_SEED, requested_pct=percent,
                                   hidden_pct=100*(~available).mean(), visible_sensors=available.sum(),
                                   hidden_sensors=(~available).sum(), group=group, **details, **metric.result()))
    comparison("validation_metrics.csv", totals)
    scores = comparison("horizon_comparison.csv", leads)
    plots(scores, data, examples, ids, OUTPUT, LABEL)
    frame = pd.DataFrame(checks)
    frame.to_csv(OUTPUT / "missing_sensors.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, layout="constrained")
    for ax, group in zip(axes, ("all", "visible", "hidden")):
        for name, part in frame[frame.group == group].groupby("model"):
            ax.plot(part.hidden_pct, part.mae_mph, marker="o", label=name)
        ax.grid(alpha=.2)
        ax.set(title=group.capitalize()+" locations", xlabel="Hidden locations (%)",
               xlim=(-3, 103), xticks=[0, 25, 50, 75, 100])
    axes[0].set_ylabel("MAE (mph)")
    axes[0].legend()
    fig.suptitle("Preliminary validation | one fixed mask per level, Historical Average at 100%")
    fig.savefig(OUTPUT / "missing_sensors.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
