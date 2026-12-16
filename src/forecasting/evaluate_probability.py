"""Held-out chronological validation of severe onset probabilities."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             roc_curve, log_loss, precision_recall_fscore_support)

from .evaluate_severity import load_masks
from .gru_attention_model import AttentionForecast
from .severe_probability import GRID, METHODS, OUTPUT, OnsetModel, block
from .targets import warning_labels


def scores(y, p):
    y, p = np.asarray(y), np.asarray(p, float)
    if not np.isin(y, [0, 1]).all() or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Expected known labels and finite probabilities")
    bins = np.minimum((10*p).astype(int), 9)
    count = np.bincount(bins, minlength=10)
    curve = pd.DataFrame(dict(lower=np.arange(10)/10, count=count))
    for name, values in (("mean_probability", p), ("event_rate", y)):
        curve[name] = np.bincount(bins, weights=values, minlength=10)/np.where(count, count, np.nan)
    gap = (curve.event_rate - curve.mean_probability).abs()
    both = len(np.unique(y)) == 2
    return dict(n=len(y), prevalence=y.mean(), mean_probability=p.mean(),
                ap=average_precision_score(y, p) if both else np.nan,
                roc_auc=roc_auc_score(y, p) if both else np.nan,
                brier=np.mean((p-y)**2), log_loss=log_loss(y, p, labels=[0, 1]),
                ece=(gap*count).sum()/len(y)), curve


def evaluate_mask(model, forecast, data, mask, t, available):
    shape = (len(t), len(available))
    predictions = {name: np.full(shape, np.nan) for name in METHODS}
    events = np.full(shape, -1, np.int8)
    for i in range(0, len(t), 96):
        sl = slice(i, i+96)
        past = t[sl, None] + np.arange(1-GRID.history, 1)
        x, observed = data.values[past], mask.values[past]
        state, _, values = model.estimate(x, observed, data.columns, data.index[t[sl]], available)
        for name, p in values.items():
            predictions[name][sl] = p
        if available.any():
            times = data.index.to_numpy()[t[sl, None]+np.arange(1, GRID.horizon+1)]
            labels = forecast.predict_severity(x, observed, data.columns, times,
                                               model.flow, available).labels
            events[sl] = warning_labels(state, labels.swapaxes(0, 1))[0]
    return predictions, events


def matched_events(y, probability, reference):
    """Rank the same number of cases as the frozen forecast flagged."""
    k = int(reference.sum())
    selected = np.zeros(len(y), dtype=bool)
    selected[np.argsort(-probability, kind="stable")[:k]] = True
    results = []
    for method, pred in (("Attention", reference), ("Sigmoid ranking", selected)):
        precision, recall, f1, _ = precision_recall_fscore_support(
            y, pred, average="binary", zero_division=0)
        results.append(dict(method=method, n=len(y), detected=k, tp=int(y[pred == 1].sum()),
                            precision=precision, recall=recall, f1=f1))
    return pd.DataFrame(results)


def plots(y, predictions, curves, comparison):
    for name, xlabel, ylabel in [("precision_recall", "Recall", "Precision"),
                                  ("roc", "False positive rate", "True positive rate"),
                                  ("reliability", "Mean predicted probability", "Observed frequency"),
                                  ("distribution", "Predicted probability", "Sensor origins (log scale)")]:
        fig, ax = plt.subplots(figsize=(7, 5))
        if name in ("roc", "reliability"):
            ax.plot([0, 1], [0, 1], "k--", alpha=.4)
        if name == "precision_recall":
            ax.scatter(comparison.recall, comparison.precision, marker="x", color="black",
                       zorder=5, label="Equal count (attention and classifier)")
        for method, p in predictions.items():
            if name == "precision_recall":
                precision, recall, _ = precision_recall_curve(y, p)
                ax.step(recall, precision, where="post", label=method)
            elif name == "roc":
                fpr, tpr, _ = roc_curve(y, p)
                ax.plot(fpr, tpr, label=method)
            elif name == "reliability":
                c = curves[method].dropna()
                ax.plot(c.mean_probability, c.event_rate, "o-", label=method)
            else:
                ax.hist(p, bins=np.linspace(0, 1, 51), histtype="step", log=True, label=method)
        ax.set(xlabel=xlabel, ylabel=ylabel, title="Severe onset within 30 minutes | validation")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT / (name+".png"), dpi=150)
        plt.close(fig)


def main():
    model = OnsetModel.load()
    forecast = AttentionForecast.load(device="cuda" if torch.cuda.is_available() else "cpu")
    data, mask, t, _, labels, report = block("assessment", model.flow)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(model.report["blocks"]+[report]).to_csv(OUTPUT/"class_distribution.csv", index=False)
    results, curves, coverage, detection = [], {}, [], []
    for pct, available in load_masks(model.flow.sensor_ids).items():
        predictions, events = evaluate_mask(model, forecast, data, mask, t, available)
        valid = labels >= 0
        for group, locations in (("visible", available), ("hidden", ~available)):
            keep = valid & locations
            y = labels[keep]
            info = dict(hidden_pct=pct, group=group, sensors=int(locations.sum()), known=len(y),
                        positives=int(y.sum()))
            for method, values in {**predictions, "Attention": events}.items():
                p = values[keep]
                ok = p >= 0
                if len(y) and not np.all(ok == (group == "visible")):
                    raise ValueError("Unexpected coverage")
                row = dict(**info, method=method, predicted=int(ok.sum()),
                           coverage=ok.mean() if len(y) else np.nan)
                coverage.append(row)
                metrics = {}
                if ok.any():
                    if method == "Attention":
                        precision, recall, f1, _ = precision_recall_fscore_support(
                            y, p, average="binary", zero_division=0)
                        detection.append(dict(**row, precision=precision, recall=recall, f1=f1,
                                              detected=int(p.sum()), tp=int(y[p == 1].sum())))
                    else:
                        metrics, curve = scores(y, p)
                        if pct == 0:
                            curves[method] = curve.assign(method=method)
                results.append({**row, **metrics})
        if pct == 0:
            comparison = matched_events(labels[valid], predictions["Sigmoid"][valid], events[valid])
            comparison.to_csv(OUTPUT/"matched_events.csv", index=False)
            plots(labels[valid], {k: v[valid] for k, v in predictions.items()}, curves, comparison)
        print("Finished", pct, flush=True)
    frame = pd.DataFrame(results)
    frame = frame[frame.method != "Attention"]
    frame.to_csv(OUTPUT/"missing_sensors.csv", index=False)
    frame.query("hidden_pct == 0 and group == 'visible'").to_csv(OUTPUT/"metrics.csv", index=False)
    pd.DataFrame(coverage).to_csv(OUTPUT/"coverage.csv", index=False)
    pd.DataFrame(detection).to_csv(OUTPUT/"attention_events.csv", index=False)
    pd.concat(curves.values()).to_csv(OUTPUT/"calibration.csv", index=False)


if __name__ == "__main__":
    main()
