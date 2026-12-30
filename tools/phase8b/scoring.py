"""Fold speed errors by batch and retain one condition for exact ranks and episodes."""
from collections import defaultdict
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np

from backend.app.robustness import ValidationTargets
from src.forecasting.congestion_severity import predict_severity
from src.forecasting.early_warning import metrics as binary, ratio
from src.forecasting.evaluate_early_warning import episodes, performance
from src.forecasting.evaluate_probability import scores
from src.forecasting.evaluate_severity import confusion, metrics as classification
from src.forecasting.metrics import SpeedMetrics
from src.forecasting.targets import HIGH, MEDIUM, UNKNOWN
from .protocol import BATCH, LEADS, GROUPS, check, signature
from .predict import SPEED, DURATION, RISK, WARNING


class Truth(ValidationTargets):
    def __init__(self, data, flow, start, count):
        check(0 <= start < start+count <= len(data), "Window outside supplied split")
        super().__init__(data, flow, SimpleNamespace(start=start, windows=count))
        self.flow = flow
        self.active = self.origin >= MEDIUM
        self.complete = np.isfinite(self.minutes)
        self.event = np.where(self.known & (self.origin != HIGH), self.positive, UNKNOWN)
        self.joint = np.where(self.known, self.positive, UNKNOWN)
        self.recovery = self.active & (self.complete | (self.labels >= MEDIUM).all(1))
        self.fingerprint = signature(data.sensor_ids, data.times[self.t], self.states, self.labels,
                                     self.speed, self.minutes, self.censored, self.event, self.joint)
        for value in vars(self).values():
            if isinstance(value, np.ndarray):
                value.setflags(write=False)


def groups(online):
    return dict(zip(GROUPS, [np.ones_like(online, bool), online, ~online], strict=True))


def distribution(values):
    if not len(values):
        return dict(n=0, minimum=None, maximum=None, mean=None, median=None)
    return dict(n=len(values), minimum=float(values.min()), maximum=float(values.max()),
                mean=float(values.mean()), median=float(np.median(values)))


def issue(y, p):
    if y == "warning":
        return p >= 0
    return np.isfinite(p)


def populations(task, predictions):
    """Pair issued observations. Identical populations share a reference to their metrics."""
    names = list(predictions)
    for key in names:
        yield "issued", key, issue(task, predictions[key])
    if len(names) < 2:
        return
    for key in names[1:]:
        common = issue(task, predictions[names[0]]) & issue(task, predictions[key])
        for k in (names[0], key):
            yield "paired:"+key, k, common
    if len(names) > 2:
        common = np.logical_and.reduce([issue(task, v) for v in predictions.values()])
        for k in names:
            yield "all_common", k, common


def speed_rows(truth, speed, group_masks, method):
    partial = defaultdict(SpeedMetrics)
    matrices = defaultdict(lambda: np.zeros((3, 4), dtype=np.int64))
    negative = defaultdict(int)
    check(speed.shape == truth.labels.shape, "Speed dimensions")
    for start in range(0, len(speed), BATCH):
        sl = slice(start, start+BATCH)
        values = speed[sl]
        check(np.isfinite(values).all(), "Missing speed prediction")
        labels = predict_severity(values, truth.flow.sensor_ids, truth.flow).labels
        for group, mask in group_masks.items():
            keep = mask[sl, None, :] & (truth.labels[sl] != UNKNOWN)
            for h in range(len(LEADS)):
                valid = keep[:, h]
                key = group, h
                pred = values[:, h]
                partial[key].update(truth.speed[sl, h], pred, valid)
                matrices[key] += confusion(truth.labels[sl, h][valid], labels[:, h][valid])
                negative[key] += int(((pred < 0) & valid).sum())
    for group, mask in group_masks.items():
        for h, minute in enumerate([*LEADS, "pooled"]):
            keys = [(group, h)] if h < len(LEADS) else [(group, i) for i in range(len(LEADS))]
            totals = SpeedMetrics()
            for k in keys:
                for field, v in asdict(partial[k]).items():
                    setattr(totals, field, getattr(totals, field)+v)
            matrix = sum(matrices[k] for k in keys)
            overall, classes = classification(matrix)
            check(overall.pop("valid_count") == totals.count, "Inconsistent severity count")
            check(totals.count == matrix.sum(), "Severity support differs from speed")
            for i, row in enumerate(classes):
                if not matrix[:, i].sum():
                    row["precision"] = None
                if not matrix[i].sum():
                    row["recall"] = None
            n = int(mask.sum()) * len(keys)
            yield dict(task="speed_severity", model=method, group=group, lead=minute,
                       candidates=n, excluded=n-totals.count, issued=totals.count,
                       coverage=ratio(totals.count, totals.count), negative=sum(negative[k] for k in keys),
                       confusion=matrix[:, :3].tolist(), classes=classes, **totals.result(), **overall)


def binary_stats(y, flag):
    return binary(int((y & flag).sum()), int((~y & flag).sum()),
                  int((~y & ~flag).sum()), int((y & ~flag).sum()))


def probabilities(y, p, mask):
    actual, pred = y[mask].astype(int), p[mask]
    if not len(actual):
        return dict(n=0, reason="no issued known labels", ap=None, roc_auc=None, brier=None,
                    log_loss=None, ece=None, reliability=[])
    result, curve = scores(actual, pred)
    if len(np.unique(actual)) < 2:
        result["reason"] = "one class, discrimination undefined"
    return dict(**result, reliability=curve.to_dict("records"))


def origin_rows(truth, pred, member, observed):
    active, complete, minutes = truth.active, truth.complete, truth.minutes
    known = truth.origin >= 0
    outcomes = {"conditional": truth.event, "joint": truth.joint,
                "active": np.where(known, active, -1), "state": np.where(known, truth.origin == HIGH, -1)}
    cache = {}
    for task in ("active", "state", "conditional", "joint", "duration", "warning"):
        methods = {k.split(":")[1]: v for k,v in pred.items() if k.startswith(task+":")}
        for pairing, name, valid in populations(task, methods):
            value = methods[name]
            base = dict(task=task, model=name, comparison=pairing, candidates=int(member.sum()))
            if task == "duration":
                for label, m in (("all", member), ("Medium", member & (truth.origin == MEDIUM)),
                                 ("High", member & (truth.origin == HIGH)),
                                 ("short", member & (minutes <= 30)),
                                 ("medium_range", member & (minutes > 30) & (minutes <= 60)),
                                 ("long", member & (minutes > 60))):
                    exact = m & complete
                    keep = exact & valid
                    error = value[keep] - minutes[keep]
                    row = dict(stratum=label, eligible=int(exact.sum()), issued=len(error),
                               coverage=ratio(len(error), int(exact.sum())),
                               mae=float(np.abs(error).mean()) if len(error) else None,
                               rmse=float(np.sqrt((error**2).mean())) if len(error) else None,
                               median_ae=float(np.median(np.abs(error))) if len(error) else None,
                               bias=float(error.mean()) if len(error) else None)
                    if label == "all":
                        row.update(censored=int((member & truth.censored).sum()),
                                   unknown_duration=int((member & active & ~complete & ~truth.censored).sum()),
                                   inactive=int((member & (truth.origin == 0)).sum()),
                                   unknown_origin=int((member & ~known).sum()))
                        if name == DURATION:
                            delivered = keep & (pred["active:"+DURATION] >= .5)
                            row["delivered"] = int(delivered.sum())
                            row["delivered_coverage"] = ratio(int(delivered.sum()), int(exact.sum()))
                    yield {**base, **row}
                continue
            if task == "warning":
                for population, labels in [("joint", truth.joint), ("eligible", truth.event)]:
                    subset = member if pairing == "issued" else member & valid
                    row = warning_stats(truth, labels, value, subset)
                    yield dict(**base, population=population, **row)
                continue
            for subset, m in ([("all", member), ("inferred", member & ~observed),
                               ("observed", member & observed)] if task in ("active","state") else [("all", member)]):
                y = outcomes[task]
                eligible = m & (y >= 0)
                keep = valid & eligible
                key = task, name, signature(keep)
                if key not in cache:
                    cache[key] = probabilities(y, value, keep)
                n = int(eligible.sum())
                row = dict(**base, stratum=subset, eligible=n, issued=int(keep.sum()),
                           positives=int((eligible & (y == 1)).sum()), coverage=ratio(int(keep.sum()), n),
                           population_rate=ratio(int((eligible & (y == 1)).sum()), n), **cache[key])
                if task == "active":
                    flagged = value[keep] >= .5
                    stats = binary_stats(active[keep], flagged)
                    row["classification"] = dict(**stats, accuracy=ratio(stats["tp"]+stats["tn"], stats["n"]),
                        system_recall=ratio(stats["tp"], row["positives"]))
                yield row

    recovery = {k.split(":")[1]: np.where(np.isfinite(v), v <= 30,
                np.where(pred["beyond"], 0, np.nan) if k == "duration:dropout_trajectory" else np.nan)
                for k,v in pred.items() if k.startswith("duration:")}
    eligible = member & truth.recovery
    for pairing, name, valid in populations("recovery", recovery):
        keep = eligible & valid
        stats = binary_stats(minutes[keep] <= 30, recovery[name][keep] == 1)
        yield dict(task="recovery30", model=name, comparison=pairing, eligible=int(eligible.sum()),
                   issued=stats["n"], coverage=ratio(stats["n"], int(eligible.sum())),
                   accuracy=ratio(stats["tp"]+stats["tn"], stats["n"]), **stats)


def lead_stats(leads):
    return dict(**distribution(leads), counts=[int((leads == m).sum()) for m in LEADS],
                at_least=[ratio(int((leads >= m).sum()), len(leads)) for m in LEADS])


def warning_stats(truth, labels, decision, member):
    y, d = labels[member], decision[member]
    row = performance(y, d)
    missed = row["unavailable_positive"]
    system = binary(row["tp"], row["fp"], row["tn"]+row["abstentions"]-missed, row["fn"]+missed)
    hits = member & (decision == 1) & (labels == 1)
    return dict(**row, system=system, issued=int((d == 1).sum()),
                negative_abstentions=row["abstentions"]-missed,
                false_already_high=int(((truth.origin == HIGH) & member & (decision == 1) & (labels >= 0)).sum()),
                uncertain_hits=int((hits & truth.uncertain).sum()),
                abstention_rate=ratio(row["abstentions"], row["known"]),
                lead=lead_stats(truth.lead[hits & ~truth.uncertain]))


def episode_rows(truth, predictions, group_masks):
    leads = {}
    for name, decision in predictions.items():
        summary, events = episodes(truth.states, truth.t, truth.lead, truth.uncertain, decision)
        _, opportunity = episodes(truth.states, truth.t, truth.lead, truth.uncertain, decision >= 0)
        starts, sensors = events.start.to_numpy(), events.sensor_index.to_numpy()
        key = np.minimum(starts-1, truth.t[-1])-truth.t[0], sensors
        lead = events.earliest_minutes.to_numpy()
        for group, member in group_masks.items():
            keep = member[key]
            detected = keep & np.isfinite(lead)
            count = int(keep.sum())
            n = int(detected.sum())
            warnings = events.warnings.to_numpy()
            row = dict(task="episodes", group=group, model=name, evaluable=count, detected=n,
                       missed=count-n, recall=ratio(n,count), duplicates=int(warnings[keep].sum())-n,
                       repeated=int((warnings[keep] > 1).sum()),
                       no_opportunity=int((opportunity.warnings.to_numpy()[keep] == 0).sum()),
                       useful_15=ratio(int((lead[keep] >= 15).sum()), count), lead=lead_stats(lead[detected]))
            if group == "overall":
                row.update(ambiguous=summary["ambiguous"], no_origin=summary["no_origin"])
            if group in leads:
                matched = detected & np.isfinite(leads[group])
                row["joint_lead_delta"] = distribution((leads[group]-lead)[matched])
            else:
                leads[group] = lead
            yield row


def score(truth, pred, online, member_masks=None):
    member_masks = groups(online) if member_masks is None else member_masks
    observed = online & (truth.origin != UNKNOWN)
    warnings = {}
    for key, value in pred.items():
        if key in ("fallback","beyond"):
            continue
        family, name = key.split(":")
        if family == "speed":
            yield from speed_rows(truth, value, member_masks, name)
        else:
            check(value.shape == truth.origin.shape and not np.isinf(value).any(), key)
            if family == "warning":
                check(np.isin(value, [-1,0,1]).all(), key)
                warnings[name] = value
            elif family == "duration":
                check(not (value < 5).any(), key)
            else:
                check(not ((value < 0) | (value > 1)).any(), key)
    for group, member in member_masks.items():
        for row in origin_rows(truth, pred, member, observed):
            yield dict(group=group, **row)
    yield from episode_rows(truth, warnings, member_masks)
