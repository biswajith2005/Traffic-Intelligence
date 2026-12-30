"""Phase 8B summary layout with a held-out split tag and interruptible pair loop."""
import csv
from collections import defaultdict
import json
import os
import time

from tools.phase8b.protocol import atomic, check, digest, encode, sha
from tools.phase8b.reports import comparisons, difference, flatten, load_side, matched, pooled, stats
from tools.phase8b.run import clean


def summarize(directory, metas, truth, tick):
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
    for idx, (label,l,r) in enumerate(comparisons(metas)):
        tick("pairs", len(metas), idx)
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
    tick("summary", len(metas), len(paired))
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
    summary = dict(split="test", cells=len(metas), distinct_masks=len({m["key"] for m in metas}),
                   reused=sum(m["cell"]["cell"]!=m["source"] for m in metas),
                   primary_mae_deltas=primary, comparisons=paired,
                   seed_summary_sha256=digest(directory/"seed_summary.csv"),
                   final_cell_seal=digest(directory/metas[-1]["cell"]["cell"]/"done.json"),
                   cells_detail=metas, elapsed=time.perf_counter()-started)
    atomic(directory/"summary.json",encode(summary))
    return summary
