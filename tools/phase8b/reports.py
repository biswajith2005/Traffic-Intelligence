"""Paired comparisons, logical-cell ledger and across-seed summaries."""
import csv
from collections import defaultdict
import json
import os
import statistics
import time

import numpy as np

from .protocol import DEP, atomic, check, digest, encode, resources, sha
from .run import clean, load_predictions
from .predict import SPEED, WARNING
from .scoring import score, episode_rows


def comparisons(metas):
    lookup = {(c["method"],c["budget"],c["seed"],c["scenario"]):m
              for m in metas for c in [m["cell"]] if c["arm"] != "panel"}
    for m in metas:
        c = m["cell"]
        method, budget, seed, mode = (c[k] for k in ("method","budget","seed","scenario"))
        peers = []
        if c["arm"] == "failure":
            peers.append(("failed_minus_intact", (method,budget,seed,"intact")))
        elif c["arm"] == "placement":
            order = DEP["methods"]
            for other in order[order.index(method)+1:]:
                peers.append(("method_minus_method",(other,budget,seed,mode)))
            idx = DEP["budgets"].index(int(budget))
            if idx:
                peers.append(("budget_minus_previous",(method,str(DEP["budgets"][idx-1]),seed,mode)))
        for label,key in peers:
            if key in lookup:
                yield label,m,lookup[key]


def load_side(path, meta, n):
    source = path/meta["source"]
    record = json.loads((source/"done.json").read_bytes())
    check(digest(source/"predictions.npz") == record["files"]["predictions.npz"], "Damaged paired inputs")
    pred = load_predictions(source, True)
    raw = (path/meta["cell"]["cell"]/"schedule.bits").read_bytes()
    online = np.unpackbits(np.frombuffer(raw,dtype=np.uint8),bitorder="little",
                           count=(n+11)*207).reshape(n+11,207).astype(bool)
    return pred, online[11:]


def matched(truth, left, right):
    a, x = left
    b, y = right
    masks = dict(overall=np.ones_like(x), jointly_visible=x & y, jointly_hidden=~x & ~y)
    check(a.keys() == b.keys(), "Pair output mismatch")
    for k in a:
        if k.startswith("warning:"):
            common = (a[k] >= 0) & (b[k] >= 0)
            a[k][~common] = b[k][~common] = -1
        elif k not in ("fallback","speed:"+SPEED):
            common = np.isfinite(a[k]) & np.isfinite(b[k])
            a[k][~common] = b[k][~common] = np.nan
    # An episode is assigned using its last possible pre-onset origin, even for temporal schedules.
    warnings = {"left":a["warning:"+WARNING], "right":b["warning:"+WARNING]}
    joint = list(episode_rows(truth, warnings, masks))
    result = {}
    for side, data, online in [("left",a,x),("right",b,y)]:
        rows = []
        for row in score(truth, data, online, masks):
            if row.get("stratum") in ("observed","inferred") or row["task"] == "episodes":
                continue
            if row["task"] == "warning":
                # Both sides abstain outside the intersection. Use issued-only rates for the pair.
                row = {k:v for k,v in row.items() if not k.startswith("system")}
            rows.append(row)
        result[side] = rows
    return dict(**result, matched_opportunity_episodes=joint)


def pooled(rows, group, model=SPEED):
    return next(r["mae_mph"] for r in rows if r["task"]=="speed_severity" and
                r["group"]==group and r["lead"]=="pooled" and r["model"]==model)


def flatten(row, prefix=""):
    for name,value in row.items():
        key = prefix+name
        if isinstance(value,dict):
            yield from flatten(value,key+".")
        elif isinstance(value,list):
            yield from flatten({str(i):v for i,v in enumerate(value)},key+".")
        elif isinstance(value,(float,int)) or value is None:
            yield key,value


def stats(values):
    v = [x for x in values if x is not None]
    return dict(contributing=len(v), total=len(values), mean=statistics.mean(v) if v else None,
                sample_sd=statistics.stdev(v) if len(v)>1 else None)


def difference(left, right):
    return None if left is None or right is None else left-right


def summarize(directory, metas, truth, deadline=None):
    started = time.perf_counter()
    stats_by_seed = defaultdict(list)
    schedules = defaultdict(set)
    contrasts = defaultdict(list)
    fields = ("task","model","comparison","group","lead","population","stratum")
    summaries = []
    for m in metas:
        c = m["cell"]
        rows = json.loads((directory/c["cell"]/"metrics.json").read_bytes())
        if c["arm"]=="panel":
            group = "overall" if c["cell"]=="C001" else "hidden_at_origin"
            if c["cell"]=="C001" or (c["scenario"]=="hidden50" and c["seed"]!="42"):
                contrasts["dropout_minus_original_"+group].append(dict(
                    seed=c["seed"], left=c["cell"], right=c["cell"],
                    delta=difference(pooled(rows,group),pooled(rows,group,"original_attention"))))
            if c["seed"]=="42":
                continue
        condition = (c["arm"],c["method"],c["budget"],c["scenario"])
        schedules[condition].add(m["key"])
        for r in rows:
            if r.get("comparison","issued")!="issued":
                continue
            group = condition+tuple("" if isinstance(r.get(k),dict) else str(r.get(k,"")) for k in fields)
            for name, value in flatten({k:v for k,v in r.items() if k not in fields or
                                        (k=="lead" and isinstance(v,dict))}):
                stats_by_seed[group+(name,)].append(value)

    pairs = directory/"pairs"
    pairs.mkdir(exist_ok=True)
    paired = []
    for label,l,r in comparisons(metas):
        resources(deadline)
        lc, rc = l["cell"], r["cell"]
        file = pairs/(lc["cell"]+"-"+rc["cell"]+".json")
        identity = sha(encode([l["key"], r["key"], lc, rc]))
        seal = file.with_suffix(".seal")
        if seal.exists():
            check(digest(file) == seal.read_text(), "Damaged paired report")
            result = json.loads(file.read_bytes())
            check(result["identity"]==identity,"Mismatched comparison")
        else:
            start = time.perf_counter()
            values = matched(truth, load_side(directory,l,len(truth.t)), load_side(directory,r,len(truth.t)))
            result = clean(dict(identity=identity, contrast=label, left_cell=lc, right_cell=rc,
                                elapsed=time.perf_counter()-start, **values))
            atomic(file,encode(result))
            atomic(seal,digest(file).encode())
        delta = difference(pooled(result["left"],"overall"), pooled(result["right"],"overall"))
        paired.append(dict(file=file.name,sha256=digest(file),seconds=result["elapsed"]))
        if lc["budget"]=="5200" and (
                (label=="method_minus_method" and lc["method"]=="greedy") or
                (label=="failed_minus_intact" and lc["scenario"]=="fixed50")):
            name = (lc["method"]+"_minus_"+rc["method"] if label=="method_minus_method"
                    else lc["method"]+"_fixed50_minus_intact")
            contrasts[name].append(dict(left=lc["cell"],right=rc["cell"],seed=lc["seed"],delta=delta))
        with (directory/"progress.jsonl").open("ab") as stream:
            stream.write(encode(dict(phase="paired", **paired[-1]))+b"\n")
    for key, values in stats_by_seed.items():
        summaries.append((*key,len(schedules[key[:4]]),*stats(values).values()))
    temp = directory/"seed_summary.pending"
    with temp.open("w",newline="",encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["arm","method","budget","scenario",*fields,"metric","unique_schedules",
                         "contributing","total","mean","sample_sd"])
        writer.writerows(summaries)
    os.replace(temp,directory/"seed_summary.csv")
    primary = {key:dict(pairs=vals,**stats([v["delta"] for v in vals])) for key,vals in contrasts.items()}
    summary = dict(split="validation", cells=len(metas), distinct_masks=len({m["key"] for m in metas}),
                   reused=sum(m["cell"]["cell"]!=m["source"] for m in metas),
                   primary_mae_deltas=primary, comparisons=paired,
                   seed_summary_sha256=digest(directory/"seed_summary.csv"),
                   final_cell_seal=digest(directory/metas[-1]["cell"]["cell"]/"done.json"),
                   cells_detail=metas, elapsed=time.perf_counter()-started)
    atomic(directory/"summary.json",encode(summary))
    return summary
