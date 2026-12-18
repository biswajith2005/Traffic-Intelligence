"""Lock decisions using the earlier Task 12 block only."""
from dataclasses import dataclass
import json

import numpy as np
import pandas as pd
import torch

from .congestion_severity import predict_severity
from .coverage_aware_early_warning import (CHECKPOINT, GRID, LIMIT, OUTPUT, POLICIES,
    CoverageWarning, CoverageProbability, PolicyState, digest, operational_score, thresholds)
from .early_warning import metrics, ratio, sweep
from .evaluate_early_warning import (episodes, event_rows, first_high, load_split,
                                      partitions, performance, severity_labels)
from .evaluate_gru_attention import fixed_masks
from .targets import HIGH, UNKNOWN


@dataclass
class Population:
    states: np.ndarray
    t: np.ndarray
    events: np.ndarray
    joint: np.ndarray
    lead: np.ndarray
    uncertain: np.ndarray
    dates: np.ndarray


def population(data, mask, flow):
    if not np.array_equal(data.columns, flow.sensor_ids):
        raise ValueError("Sensor order mismatch")
    states = severity_labels(data.values, mask.values, flow)
    t, events = event_rows(states)
    lead, uncertain = first_high(states, t)
    return Population(states, t, events, np.where(states[t] == HIGH, 0, events),
                      lead, uncertain, data.index.to_numpy()[t])


def forecasts(model, data, mask, t, available, references=None):
    pieces = []
    for first in range(0, len(t), 32):
        rows = t[first:first+32]
        past = rows[:, None]+np.arange(1-GRID.history, 1)
        x, obs, ids = data.values[past], mask.values[past], data.columns
        args = x, obs, ids, data.index[rows], available
        probs, raw, state, enabled, live, mph, times = model.estimate(*args)
        batch = dict(state=state, enabled=enabled, live=live,
                     calibrated=operational_score(probs, state, live),
                     raw=operational_score(raw, state, live))
        if references:
            control, original, settings = references
            current, _, p = control.estimate(*args)
            np.testing.assert_array_equal(current, state)
            for name, key in (("XGBoost","Sigmoid"), ("Historical","Historical")):
                batch[name] = np.where(state < 0, -1, np.where(state == HIGH, 0,
                                      p[key] >= settings[key]["f2"])).astype(np.int8)
            dropout = predict_severity(mph, ids, model.flow, times).labels
            other = original.predict_severity(x, obs, ids, times, model.flow, available).labels
            for name, labels in (("Original attention", other), ("Dropout attention", dropout)):
                batch[name] = np.where(live, (state != HIGH) & (labels == HIGH).any(axis=1), -1).astype(np.int8)
            batch["No warning"] = np.where(live, 0, -1).astype(np.int8)
        pieces.append(batch)
    return {key: np.concatenate([piece[key] for piece in pieces]) for key in pieces[0]}


def apply(config, pred, dates):
    score = pred[config["variant"]]
    cut = thresholds(config, pred["state"], pred["enabled"])
    return PolicyState().apply(score, cut, pred["state"], pred["live"], dates, config["policy"])


def pooled_optimum(tables, beta):
    """Maximize pooled F-beta over independently adjustable subgroup cutoffs."""
    score = 0.
    for _ in range(100):
        picks = []
        for frame in tables:
            gain = (1+beta**2)*frame.tp - score*frame.warnings
            picks.append(frame.loc[gain[ gain == gain.max() ].index[-1]])
        tp, fp, tn, fn = (int(sum(row[k] for row in picks)) for k in ("tp","fp","tn","fn"))
        stats = metrics(tp, fp, tn, fn)
        updated = stats[f"f{beta}"]
        if abs(updated-score) < 1e-12:
            return [float(r.threshold) for r in picks], stats
        score = updated
    raise RuntimeError("Threshold search failed to converge")


def search(pop, samples):
    curves, candidates = [], []
    for variant in ("raw", "calibrated"):
        pieces = []
        for pct, pred in samples.items():
            if not pred["live"][pop.joint >= 0].all():
                raise ValueError("Incomplete threshold-selection population")
            pieces.append(pd.DataFrame(dict(level=pct, latent=(pred["state"] == UNKNOWN).ravel(),
                score=np.where(pred["state"] == HIGH, 0., pred[variant]).ravel(),
                label=pop.joint.ravel())))
        pooled = pd.concat(pieces)
        for strategy, key in (("shared", None), ("split","latent"), ("coverage","level")):
            tables = []
            groups = pooled.groupby(key) if key else [("all", pooled)]
            for group, data in groups:
                frame = sweep(data.label, data.score).iloc[1:].copy()
                curves.append(frame.assign(variant=variant, strategy=strategy, stratum=str(group)))
                tables.append(frame)
            for beta in (1, 2):
                cuts, stats = pooled_optimum(tables, beta)
                candidates.append(dict(variant=variant, strategy=strategy, cuts=cuts, policy="threshold",
                                       objective=f"f{beta}", **stats))
            if strategy == "shared":
                precise = frame[frame.precision >= .8]
                if precise.empty:
                    precise = frame[frame.precision == frame.precision.max()]
                row = precise.sort_values(["recall","threshold"]).iloc[-1]
                candidates.append(dict(variant=variant, strategy=strategy, cuts=[float(row.threshold)],
                    policy="threshold", objective="precision", **row.drop("threshold").to_dict()))
    pd.concat(curves).to_csv(OUTPUT/"thresholds.csv", index=False)
    pd.DataFrame(candidates).to_csv(OUTPUT/"strategies.csv", index=False)
    chosen = {}
    for objective in ("f2","f1","precision"):
        options = [r for r in candidates if r["objective"] == objective]
        field = "recall" if objective == "precision" else objective
        winner = max((r for r in options if r["strategy"] == "shared"), key=lambda r:r[field])
        for strategy in ("split","coverage"):
            alternatives = [r for r in options if r["strategy"] == strategy]
            if alternatives:
                best = max(alternatives, key=lambda r:r[field])
                if best[field] >= winner[field]+.005:
                    winner = best
        chosen[objective] = {k:winner[k] for k in ("variant","strategy","cuts","policy")}
    return chosen


def policies(pop, samples, params):
    results = []
    for policy in POLICIES:
        decisions, leads = [], []
        for pred in samples.values():
            decision = apply(dict(params, policy=policy), pred, pop.dates)
            decisions.append(decision)
            _, details = episodes(pop.states, pop.t, pop.lead, pop.uncertain, decision)
            leads.append(details)
        combined = pd.concat(leads)
        d = np.stack(decisions)
        labels = np.broadcast_to(pop.joint, d.shape)
        times = combined.earliest_minutes
        results.append(dict(policy=policy, **performance(labels, d),
            issued=int((d == 1).sum()), episode_recall=times.notna().mean(),
            detected=times.count(), missed=times.isna().sum(), mean_lead=times.mean(),
            median_lead=times.median(), useful_15=(times>=15).mean(),
            duplicates=(combined.warnings-1).clip(lower=0).sum(),
            high_false=int(((d == 1) & (pop.states[pop.t] == HIGH)).sum())))
    pd.DataFrame(results).to_csv(OUTPUT/"policy_selection.csv", index=False)
    base = results[0]
    accepted = [r for r in results if r["f2"] >= base["f2"]+.005 and r["fp"] <= base["fp"]
                and r["episode_recall"] >= base["episode_recall"]-.01
                and r["useful_15"] >= base["useful_15"]-.01]
    return max(accepted, key=lambda r:r["f2"], default=base)["policy"]


def main():
    torch.set_num_threads(4)
    model = CoverageProbability.load(device="cuda" if torch.cuda.is_available() else "cpu")
    data, mask = next(partitions(*load_split("validation")))
    pop = population(data, mask, model.flow)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    samples = {pct:forecasts(model, data, mask, pop.t, available)
               for pct, available in fixed_masks(data.columns, 505) if pct < 100}
    choices = search(pop, samples)
    policy = policies(pop, samples, choices["f2"])
    config = dict(primary=dict(choices["f2"], policy=policy), alternatives=choices,
        horizon_minutes=LIMIT, probability_hash=digest(CHECKPOINT), seed=505,
        selection_start=str(data.index[0]), selection_end=str(data.index[-1]),
        known_per_mask=int((pop.joint >= 0).sum()), positives=int((pop.joint == 1).sum()),
        grid_step=.001, min_gain=.005, precision_goal=.8, temporal_tolerance=.01)
    system = CoverageWarning(model, config)
    system.save()
    system.save(OUTPUT/"configuration.json")
    print(json.dumps(config), flush=True)


if __name__ == "__main__":
    main()
