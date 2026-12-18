"""Assess locked warnings on subsequent validation dates and paired masks."""
import ast
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .coverage_aware_early_warning import CoverageWarning, OUTPUT, POLICIES
from .early_warning import CONFIG as CONTROL_CONFIG, metrics, ratio
from .evaluate_coverage_aware_probability import masks
from .evaluate_early_warning import LEADS, episodes, partitions, performance
from .gru_attention_model import AttentionForecast
from .select_coverage_aware_warning import apply, forecasts, population
from .severe_probability import OnsetModel, load_split
from .targets import HIGH

BASELINES = ["No warning","Historical","XGBoost","Original attention","Dropout attention"]


def alternatives(config):
    rows = {"Proposed":config["primary"]}
    for name, params in config["alternatives"].items():
        if name != "f2":
            rows[name] = params
    for policy in POLICIES:
        if policy != config["primary"]["policy"]:
            rows[policy] = dict(config["alternatives"]["f2"], policy=policy)
    table = pd.read_csv(OUTPUT/"strategies.csv")
    best = table[table.objective == "f1"].sort_values("f1").iloc[-1]
    rows["max_f1"] = dict(variant=best.variant, strategy=best.strategy,
                          cuts=ast.literal_eval(best.cuts), policy="threshold")
    for row in table[table.objective == "f2"].itertuples():
        rows[row.variant+"_"+row.strategy] = dict(variant=row.variant, strategy=row.strategy,
                                                  cuts=ast.literal_eval(row.cuts), policy="threshold")
    return rows


def window_stats(pop, decision, loc):
    d = decision[:, loc]
    y = pop.joint[:, loc]
    eligible = pop.events[:, loc]
    hit = (d == 1) & (y == 1)
    exact = hit & ~pop.uncertain[:, loc]
    times = pop.lead[:, loc][exact]
    stats = performance(y, d)
    system = metrics(stats["tp"], stats["fp"], stats["tn"]+stats["abstentions"]-
                     stats["unavailable_positive"], stats["system_misses"])
    high = (pop.states[pop.t][:, loc] == HIGH) & (d == 1)
    known = eligible >= 0
    return dict(**stats, abstention_rate=ratio(stats["abstentions"], stats["known"]),
                system_false_per_1000=system["false_per_1000"], system_f2=system["f2"],
                system_f1=system["f1"], system_fnr=system["fnr"], system_fpr=system["fpr"],
                eligible_coverage=ratio(int(((d >= 0) & known).sum()), int(known.sum())),
                issued=int((d == 1).sum()), high_false=int(high.sum()), uncertain_hits=int(hit.sum()-len(times)),
                mean_window_lead=times.mean() if len(times) else np.nan,
                median_window_lead=np.median(times) if len(times) else np.nan)


def episode_stats(details, loc):
    subset = details[loc[details.sensor_index.to_numpy()]]
    leads = subset.earliest_minutes.dropna()
    n = len(subset)
    return dict(episodes=n, detected=len(leads), missed=n-len(leads),
                episode_recall=ratio(len(leads), n),
                duplicates=int(subset.warnings.sum())-len(leads),
                repeated=int((subset.warnings > 1).sum()),
                mean_lead=leads.mean(), median_lead=leads.median(),
                useful_15=ratio(int((leads >= 15).sum()), n),
                **{f"at_least_{m}":ratio(int((leads >= m).sum()), len(leads)) for m in LEADS})


def plot_selection():
    table = pd.read_csv(OUTPUT/"thresholds.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    pr, ax = plt.subplots(figsize=(6, 4))
    for variant, part in table[table.strategy == "shared"].groupby("variant"):
        ax.plot(part.recall, part.precision, label=variant)
        axes[0].plot(part.threshold, part.f2, label=variant)
        axes[1].plot(part.false_per_1000, part.recall, label=variant)
    ax.set(xlabel="Recall", ylabel="Precision", title="Selection | shared threshold")
    axes[0].set(xlabel="Threshold", ylabel="F2")
    axes[1].set(xlabel="False alarms per 1,000 known origins", ylabel="Recall")
    for a in [ax, *axes]:
        a.legend()
    fig.suptitle("Threshold selection | four validation scenarios")
    for chart, name in ((fig,"tradeoff"),(pr,"precision_recall")):
        chart.tight_layout()
        chart.savefig(OUTPUT/(name+".png"), dpi=150)
        plt.close(chart)


def timeline(pop, pred, decisions, ids, primary):
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for ax, visible in zip(axes, (True, False)):
        candidates = np.flatnonzero(pred["enabled"][0] == visible)
        s = candidates[(pop.events[:, candidates] == 1).sum(axis=0).argmax()]
        score = pred[primary["variant"]][:, s]
        actual = pop.states[pop.t, s]
        ax.fill_between(pop.dates, 0, 1, where=actual == HIGH, step="post", alpha=.2,
                        color="red", label="Observed High (evaluation only)")
        ax.plot(pop.dates, score, lw=.8, label="Operational score")
        warn = decisions["Proposed"][:, s] == 1
        ax.scatter(pop.dates[warn], score[warn], s=10, color="darkorange", label="Warning")
        ax.axhline(primary["cuts"][0], color="black", ls=":")
        ax.set(ylabel="Risk", title=f"{'Visible' if visible else 'Hidden'} | sensor {ids[s]}", ylim=(0,1.05))
    axes[0].legend(ncol=3, fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUTPUT/"timeline.png", dpi=150)
    plt.close(fig)


def main():
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    system = CoverageWarning.load(device=device)
    settings = json.loads(CONTROL_CONFIG.read_text(encoding="utf8"))
    references = OnsetModel.load(), AttentionForecast.load(device=device), settings
    _, (data, mask) = partitions(*load_split("validation"))
    if data.index[0] <= pd.Timestamp(system.config["selection_end"]):
        raise ValueError("Overlapping development blocks")
    pop = population(data, mask, system.model.flow)
    candidates = alternatives(system.config)
    windows, episodes_out, paired, per_episode, changes = [], [], [], [], []
    for seed, pct, available in masks(data.columns):
        pred = forecasts(system.model, data, mask, pop.t, available, references)
        decisions = {name:pred[name] for name in BASELINES}
        decisions.update({name:apply(params, pred, pop.dates) for name, params in candidates.items()})
        if pct == 100 and any((d >= 0).any() for d in decisions.values()):
            raise ValueError("Complete outage must abstain")
        if seed == 42 and pct == 50:
            timeline(pop, pred, decisions, data.columns, system.config["primary"])
        _, primary = episodes(pop.states, pop.t, pop.lead, pop.uncertain, decisions["Proposed"])
        for name, decision in decisions.items():
            summary, details = episodes(pop.states, pop.t, pop.lead, pop.uncertain, decision)
            if seed == 42 and name in BASELINES+["Proposed"]:
                per_episode.append(details.assign(method=name, hidden_pct=pct,
                    sensor_id=data.columns.to_numpy()[details.sensor_index],
                    onset=data.index[details.start], hidden=~available[details.sensor_index]))
            for group, loc in (("all",np.ones_like(available)), ("visible",available), ("hidden",~available)):
                info = dict(seed=seed, hidden_pct=pct, group=group, sensors=int(loc.sum()), method=name)
                row = window_stats(pop, decision, loc)
                windows.append(dict(**info, **row))
                episodes_out.append(dict(**info, **episode_stats(details, loc)))
                if name in POLICIES or name == "XGBoost":
                    keep = loc[primary.sensor_index.to_numpy()]
                    a = primary.earliest_minutes[keep]
                    b = details.earliest_minutes[keep]
                    delta = (b-a).dropna()
                    changes.append(dict(**info, shared=len(delta), mean_lead_change=delta.mean(),
                        delayed=int((delta < 0).sum()), earlier=int((delta > 0).sum()),
                        lost=int((a.notna() & b.isna()).sum()), gained=int((a.isna() & b.notna()).sum()),
                        useful_primary=int((a >= 15).sum()), useful_alternative=int((b >= 15).sum())))
                if name in BASELINES+["Proposed"]:
                    common = (pop.events >= 0) & loc & (decisions["XGBoost"] >= 0) & (decisions["Proposed"] >= 0)
                    paired.append(dict(**info, **performance(pop.events[common], decision[common])))
        print(seed, pct, flush=True)
    pd.concat(per_episode).to_csv(OUTPUT/"episode_details.csv", index=False)
    pd.DataFrame(paired).to_csv(OUTPUT/"matched_eligible.csv", index=False)
    pd.DataFrame(changes).to_csv(OUTPUT/"paired_lead_changes.csv", index=False)
    keys = ["seed","hidden_pct","group","sensors","method"]
    frame = pd.DataFrame(windows)
    ep = pd.DataFrame(episodes_out)
    frame.to_csv(OUTPUT/"windows.csv", index=False)
    frame[keys+["known","n","coverage","eligible_coverage","abstentions","abstention_rate",
                "unavailable_positive","system_misses"]].to_csv(OUTPUT/"coverage.csv", index=False)
    ep.to_csv(OUTPUT/"episodes.csv", index=False)
    combined = frame.merge(ep, on=keys, validate="one_to_one")
    combined[combined.method.isin(BASELINES+["Proposed"]) & (combined.seed == 42)].to_csv(
        OUTPUT/"comparison.csv", index=False)
    combined[combined.method.isin(candidates)].to_csv(OUTPUT/"policy_assessment.csv", index=False)
    stats = combined[combined.seed != 42].drop(columns=["seed","sensors"]).groupby(
        ["hidden_pct","group","method"]).agg(["mean","std"])
    stats.columns = ["_".join(pair) for pair in stats.columns]
    stats.to_csv(OUTPUT/"robustness.csv")
    report = dict(start=str(data.index[0]), end=str(data.index[-1]), origins=len(pop.t),
                  eligible=int((pop.events >= 0).sum()), joint=int((pop.joint >= 0).sum()),
                  positive=int((pop.events == 1).sum()), ambiguous=summary["ambiguous"],
                  no_origin=summary["no_origin"], episodes=summary["evaluable"])
    (OUTPUT/"assessment.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    plot_selection()


if __name__ == "__main__":
    main()
