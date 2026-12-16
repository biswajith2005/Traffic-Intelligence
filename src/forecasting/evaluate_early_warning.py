"""Validation-only threshold search, detection, coverage and episode diagnostics."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .early_warning import EarlyWarning, decisions, metrics, ratio, select, sweep
from .evaluate_probability import evaluate_mask
from .evaluate_severity import load_masks
from .gru_attention_model import AttentionForecast
from .severe_probability import BLOCKS, GRID, LIMIT, ROOT, OnsetModel, event_rows, load_split
from .targets import HIGH, UNKNOWN, severity_labels

OUTPUT = ROOT / "outputs" / "forecasting" / "early_warning"
STEP = GRID.interval_minutes
LEADS = np.arange(1, GRID.horizon+1)*STEP


def partitions(data, mask):
    start = BLOCKS["assessment"][1]
    cut = start + 4*24*60//STEP
    for sl in (slice(start, cut), slice(cut, None)):
        yield data.iloc[sl], mask.iloc[sl]


def predict(model, data, mask, t, available):
    out = {key: [] for key in ("Sigmoid", "Historical")}
    for i in range(0, len(t), 96):
        batch = t[i:i+96]
        past = batch[:, None] + np.arange(1-GRID.history, 1)
        _, _, p = model.estimate(data.values[past], mask.values[past], data.columns,
                                data.index[batch], available)
        for key in out:
            out[key].append(p[key])
    return {key: np.concatenate(values) for key, values in out.items()}


def performance(labels, decision):
    known = labels >= 0
    valid = known & (decision >= 0)
    events = labels == 1
    warnings = decision == 1
    tp = int((warnings & events).sum())
    fp = int((warnings & (labels == 0)).sum())
    tn = int(((decision == 0) & (labels == 0)).sum())
    fn = int(((decision == 0) & events).sum())
    unavailable = int((events & ~valid).sum())
    return dict(**metrics(tp, fp, tn, fn), known=int(known.sum()),
                coverage=ratio(int(valid.sum()), int(known.sum())),
                abstentions=int((known & ~valid).sum()), unavailable_positive=unavailable,
                system_misses=fn+unavailable, system_recall=ratio(tp, tp+fn+unavailable),
                unresolved_warnings=int((warnings & ~known).sum()))


def first_high(states, t):
    future = np.stack([states[t+i] for i in range(1, GRID.horizon+1)])
    high = future == HIGH
    first = high.argmax(axis=0)
    lead = np.where(high.any(axis=0), (first+1)*STEP, 0)
    uncertain = ((future == UNKNOWN) & (LEADS[:, None, None] < lead)).any(axis=0)
    return lead, uncertain


def episodes(states, t, lead, uncertain, decision):
    """Only bounded High runs and gap-free origins pointing to their first High."""
    high = states == HIGH
    start, sensor = np.where(high & ~np.vstack([np.zeros_like(high[:1]), high[:-1]]))
    end, last_sensor = np.where(high & ~np.vstack([high[1:], np.zeros_like(high[:1])]))
    order = np.lexsort((start, sensor))
    end = end[np.lexsort((end, last_sensor))]
    start, sensor = start[order], sensor[order]
    bounded = ((start > 0) & (end+1 < len(states)) &
               (states[start-1, sensor] >= 0) &
               (states[np.minimum(end+1, len(states)-1), sensor] >= 0))
    distance = start[:, None] - np.arange(1, GRID.horizon+1)
    w = np.clip(distance - t[0], 0, len(t)-1)
    key = (w, sensor[:, None])
    possible = ((distance == t[w]) & (lead[key] == LEADS) & ~uncertain[key] &
                (states[t[w], sensor[:, None]] >= 0) & (states[t[w], sensor[:, None]] < HIGH))
    use = bounded & possible.any(axis=1)
    warned = possible & (decision[key] == 1)
    count = warned.sum(axis=1)[use]
    earliest = np.where(warned, LEADS, 0).max(axis=1)[use]
    detected = int((count > 0).sum())
    summary = dict(runs=len(start), ambiguous=int((~bounded).sum()),
                   no_origin=int((bounded & ~use).sum()), evaluable=len(count),
                   detected=detected, missed=len(count)-detected,
                   recall=ratio(detected, len(count)), repeated=int((count > 1).sum()),
                   repeat_rate=ratio(int((count > 1).sum()), detected),
                   extra_warnings=int(count.sum())-detected)
    return summary, pd.DataFrame(dict(sensor_index=sensor[use], start=start[use], end=end[use],
                                      warnings=count, earliest_minutes=np.where(earliest, earliest, np.nan)))


def distribution(method, kind, values):
    summary = dict(method=method, unit=kind, n=len(values))
    if len(values):
        summary.update(mean=values.mean(), median=np.median(values), minimum=values.min(),
                       maximum=values.max())
    return [dict(**summary, minutes=m, count=int((values == m).sum()),
                 pct_at_least=ratio(100*int((values >= m).sum()), len(values))) for m in LEADS]


def choose(model, data, mask):
    t, y = event_rows(severity_labels(data.values, mask.values, model.flow))
    config = dict(horizon_minutes=LIMIT, objective="f2", grid_step=.001, tie="higher threshold",
                  precision_goal=.8, selection_start=str(data.index[0]), selection_end=str(data.index[-1]),
                  windows=len(t), known=int((y >= 0).sum()), positive=int((y == 1).sum()))
    tables = []
    for name, p in predict(model, data, mask, t, None).items():
        table = sweep(y, p)
        unresolved = np.sort(p[(y < 0) & np.isfinite(p)])
        table["unresolved_warnings"] = len(unresolved) - np.searchsorted(unresolved, table.threshold)
        table["total_warnings"] = table.warnings + table.unresolved_warnings
        table["method"] = name
        tables.append(table)
        config[name] = select(table)
    system = EarlyWarning(model, config)
    system.save()
    system.save(OUTPUT/"thresholds.json")
    thresholds = pd.concat(tables)
    thresholds.to_csv(OUTPUT/"thresholds.csv", index=False)
    return config, thresholds


def plots(tables, config, leads, data, t, states, p):
    for file, x, fields in [("precision_recall", "threshold", ["precision", "recall"]),
                            ("scores", "threshold", ["f1", "f2"]),
                            ("tradeoff", "false_per_1000", ["recall"])]:
        fig, ax = plt.subplots(figsize=(8, 4))
        for name, table in tables.groupby("method"):
            for field in fields:
                line, = ax.plot(table[x], table[field], label=name+" "+field)
                best = table[table.threshold == config[name]["f2"]]
                ax.scatter(best[x], best[field], color=line.get_color())
        ax.set(xlabel=x.replace("_", " "), ylabel="Fraction", title="Threshold selection | dots mark F2 optimum")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT/(file+".png"), dpi=150)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, unit in enumerate(("exact window", "episode")):
        counts = [r["count"] for r in leads if r["unit"] == unit and r["method"] == "Sigmoid"]
        ax.bar(LEADS + (i-.5)*2, counts, width=2, label=unit)
    ax.set(xlabel="Minutes before first observed High", ylabel="Detections", title="Assessment | warning lead")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT/"lead_time.png", dpi=150)
    plt.close(fig)
    s = (states[t] == HIGH).sum(axis=0).argmax()
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(11, 4))
    axes[0].step(data.index, states[:, s], where="post")
    axes[0].set(yticks=[-1, 0, 1, 2], yticklabels=["Unknown", "Low", "Medium", "High"],
                title=f"Assessment | sensor {data.columns[s]}")
    cut = config["Sigmoid"]["f2"]
    warn = p[:, s] >= cut
    axes[1].plot(data.index[t], p[:, s], lw=.8)
    axes[1].scatter(data.index[t[warn]], p[warn, s], s=9, color="darkorange", label="Warning")
    axes[1].axhline(cut, color="black", ls="--")
    axes[1].set(ylabel="Onset probability", ylim=(-.02, 1.02))
    axes[1].legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUTPUT/"timeline.png", dpi=150)
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    model = OnsetModel.load()
    selection, (data, mask) = partitions(*load_split("validation"))
    config, tables = choose(model, *selection)
    print(config, flush=True)
    states = severity_labels(data.values, mask.values, model.flow)
    t, y = event_rows(states)
    lead, uncertain = first_high(states, t)
    eligible = (states[t] >= 0) & (states[t] < HIGH)
    masks = load_masks(model.flow.sensor_ids)
    forecast = AttentionForecast.load(device="cuda" if torch.cuda.is_available() else "cpu")
    p, attention = evaluate_mask(model, forecast, data, mask, t, masks[0])
    methods = {"No warning": np.where(eligible, 0, -1), "Attention": attention}
    for name in ("Historical", "Sigmoid"):
        methods[name] = decisions(p[name], config[name]["f2"])
    rows, leads, summaries = [], [], []
    for name, decision in methods.items():
        hit = (decision == 1) & (y == 1)
        rows.append(dict(method=name, **performance(y, decision), uncertain_hits=int((hit & uncertain).sum())))
        summary, details = episodes(states, t, lead, uncertain, decision)
        summaries.append(dict(method=name, **summary))
        leads.extend(distribution(name, "exact window", lead[hit & ~uncertain]))
        leads.extend(distribution(name, "first observed window", lead[hit]))
        leads.extend(distribution(name, "episode", details.earliest_minutes.dropna().to_numpy()))
        if name == "Sigmoid":
            proposed_episodes = details
            details["sensor_id"] = data.columns.to_numpy()[details.sensor_index]
            for col in ("start", "end"):
                details[col] = data.index[details[col]]
            details.to_csv(OUTPUT/"episodes.csv", index=False)
            b, s = np.where(hit)
            pd.DataFrame(dict(sensor_id=data.columns.to_numpy()[s], origin=data.index[t[b]],
                              first_observed_minutes=lead[hit], uncertain=uncertain[hit])).to_csv(
                                  OUTPUT/"detected_windows.csv", index=False)
    pd.DataFrame(rows).to_csv(OUTPUT/"baselines.csv", index=False)
    alternatives = [dict(objective=key, threshold=cut, **performance(y, decisions(p["Sigmoid"], cut)))
                    for key, cut in config["Sigmoid"].items()]
    pd.DataFrame(alternatives).to_csv(OUTPUT/"overall.csv", index=False)
    pd.DataFrame(leads).to_csv(OUTPUT/"lead_time.csv", index=False)
    pd.DataFrame(summaries).to_csv(OUTPUT/"episode_metrics.csv", index=False)
    results, coverage = [], []
    for pct, available in masks.items():
        prob = predict(model, data, mask, t, available)["Sigmoid"]
        d = decisions(prob, config["Sigmoid"]["f2"])
        if not np.array_equal(d, np.where(available, methods["Sigmoid"], -1)):
            raise ValueError("Fixed mask changed visible decisions or exposed hidden values")
        for group, loc in (("overall", np.ones_like(available)), ("visible", available), ("hidden", ~available)):
            info = dict(hidden_pct=pct, group=group, sensors=int(loc.sum()))
            score = performance(y[:, loc], d[:, loc])
            lost = (methods["Sigmoid"][:, loc] == 1) & (y[:, loc] == 1) & (d[:, loc] < 0)
            score["lost_full_visibility_hits"] = int(lost.sum())
            subset = proposed_episodes[loc[proposed_episodes.sensor_index.to_numpy()]]
            visible = available[subset.sensor_index.to_numpy()]
            score["episodes"] = len(subset)
            score["unavailable_episodes"] = int((~visible).sum())
            score["detected_episodes"] = int((visible & (subset.warnings.to_numpy() > 0)).sum())
            score["system_episode_recall"] = ratio(score["detected_episodes"], len(subset))
            results.append(dict(**info, **score))
            n = int(eligible[:, loc].sum())
            issued = int(((d[:, loc] >= 0) & eligible[:, loc]).sum())
            coverage.append(dict(**info, eligible=n, predicted=issued, coverage=ratio(issued, n),
                                 abstentions=n-issued, abstention_rate=ratio(n-issued, n),
                                 known_coverage=score["coverage"]))
    pd.DataFrame(results).to_csv(OUTPUT/"missing_sensors.csv", index=False)
    pd.DataFrame(coverage).to_csv(OUTPUT/"coverage.csv", index=False)
    plots(tables, config, leads, data, t, states, p["Sigmoid"])


if __name__ == "__main__":
    main()
