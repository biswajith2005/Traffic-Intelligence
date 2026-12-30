"""Execute the registered grid and audit its durable prefix without inference."""
import io
import time
from types import SimpleNamespace

import numpy as np

from tools.phase8b.protocol import (CELLS, CFG, DESIGN, BATCH, check, digest, encode, sha,
                                   signature, resources, packed)
from tools.phase8b.reports import comparisons
from tools.phase8b.run import Ledger, infer, load_predictions, coverage, identity, fingerprint
from tools.phase8b.scoring import Truth, score
from .release import MASKS, read
from .summary import summarize


class Grid(SimpleNamespace):
    def __len__(self):
        return len(self.starts)


def decode(raw, ids):
    spec = CFG["data"]
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        check(sorted(z.files) == ["inputs","mask","sensor_ids","timestamps"], "Unexpected archive")
        mph, mask, sensors, dates = (z[k] for k in ("inputs","mask","sensor_ids","timestamps"))
    check(mph.shape == mask.shape == (6854,207) and np.isfinite(mph).all()
          and np.isin(mask,[0,1]).all() and (mph[mask==1] > 0).all(), "Invalid observations")
    check(np.array_equal(ids,sensors) and len(set(ids)) == 207, "Sensor alignment")
    times = np.datetime64(spec["first_row"], "ns") + np.arange(len(mph))*np.timedelta64(5,"m")
    check(dates.dtype.kind == "M" and np.array_equal(dates,times), "Chronology mismatch")
    data = Grid(mph=mph, mask=mask.astype(np.uint8), sensor_ids=sensors.astype(str),
                times=times, starts=range(spec["origins"]))
    for field in (data.mph, data.mask, data.times, data.sensor_ids):
        field.setflags(write=False)
    return data


def schedule(record):
    key = record["schedule_sha256"]
    raw = (MASKS / (key+".bits")).read_bytes()
    check(sha(raw) == key, "Schedule hash mismatch")
    return np.unpackbits(np.frombuffer(raw,dtype=np.uint8),bitorder="little").reshape(6848,207).astype(bool)


def targets(t):
    return signature(t.flow.sensor_ids,t.t,t.origin,t.labels,t.minutes,t.joint)


def check_rows(rows, count):
    speeds = [r for r in rows if r["task"]=="speed_severity" and r["model"]=="dropout_attention"]
    check(len(speeds)==21, "Missing lead or population")
    for lead in [*CFG["data"]["leads_minutes"], "pooled"]:
        a,b,c = [next(r for r in speeds if r["group"]==g and r["lead"]==lead) for g in CFG["populations"]]
        check(a["candidates"] == count*207*(6 if lead=="pooled" else 1)
              and all(a[k] == b[k]+c[k] for k in ("candidates","valid_count","excluded")),
              "Coverage reconciliation failed")


def check_cell(ledger, m, record, metadata):
    check(m["source"] == record["prediction_source"]
          and m["files"]["schedule.bits"] == record["schedule_sha256"]
          and m["details"]["placement"] == record["placement"]
          and m["details"]["truth"] == metadata["truth"]
          and m["details"]["target_hash"] == metadata["target_hash"], "Checkpoint provenance mismatch")
    check_rows(read(ledger.path/m["cell"]["cell"]/"metrics.json"), metadata["count"])


def check_pairs(directory, metas, complete):
    pairs = directory/"pairs"
    found = []
    gap = False
    for label,l,r in comparisons(metas):
        lc, rc = l["cell"], r["cell"]
        f = pairs/(lc["cell"]+"-"+rc["cell"]+".json")
        seal = f.with_suffix(".seal")
        if not seal.exists():
            gap = True
            continue
        check(not gap and digest(f)==seal.read_text(), "Broken pair prefix")
        obj = read(f)
        check(obj["identity"]==sha(encode([l["key"],r["key"],lc,rc]))
              and obj["contrast"]==label and obj["left_cell"]==lc and obj["right_cell"]==rc
              and obj["left"] and obj["right"] and obj["matched_opportunity_episodes"],
              "Wrong paired comparison")
        found.append(dict(file=f.name, sha256=digest(f), seconds=obj["elapsed"]))
    check(len(found)==len(list(pairs.glob("*.seal"))), "Unexpected comparison")
    if complete:
        check(not gap and len(found)==270, "Incomplete comparisons")
    return found


def prefix(directory, inv, binding, complete=False, heartbeat=None):
    metadata = read(directory/"run.json")
    check(all(metadata[k]==v for k,v in binding.items()) and metadata["cells"]==CELLS
          and metadata["split"]=="test" and metadata["start"]==0 and metadata["count"]==CFG["data"]["origins"]
          and metadata["batch"]==BATCH and metadata["models"]==CFG["manifest_sha256"]
          and metadata["design"]==DESIGN and metadata["runner"]==fingerprint()["sha256"], "Incorrect run identity")
    ledger = Ledger(directory, metadata, True)
    metas = []
    for idx, (cell, record) in enumerate(zip(CELLS,inv["schedules"],strict=True)):
        if not (directory/cell["cell"]).exists():
            continue
        check(idx==len(metas), "Checkpoint gap")
        if heartbeat:
            heartbeat(idx)
        m = ledger.verify(cell,ledger.cache_key(schedule(record)))
        check_cell(ledger,m,record,metadata)
        metas.append(m)
    check({p.name for p in directory.glob("C*")}=={m["cell"]["cell"] for m in metas},
          "Unexpected condition")
    check(len(metas)==len(CELLS) or not (directory/"pairs").exists(), "Premature paired results")
    found = check_pairs(directory,metas,complete)
    if complete:
        summary = read(directory/"summary.json")
        check(len(metas)==230 and summary["cells"]==230 and len(ledger.cache)==151
              and summary["distinct_masks"]==151 and summary["reused"]==79 and summary["split"]=="test"
              and summary["cells_detail"]==metas and summary["final_cell_seal"]==ledger.previous
              and summary["seed_summary_sha256"]==digest(directory/"seed_summary.csv")
              and summary["comparisons"]==found, "Summary mismatch")
    return metadata,ledger,metas,len(found)


def condition(ledger, cell, record, models, data, truth, metadata, progress):
    begin = time.perf_counter()
    mask = schedule(record)
    key = ledger.cache_key(mask)
    panel = cell["arm"]=="panel"
    if key in ledger.cache:
        path = ledger.checked_source(ledger.cache[key])
        check((path/"schedule.bits").read_bytes()==packed(mask), "Prediction reuse mismatch")
        pred = load_predictions(path, not panel)
        times = dict(stack=0.,controls=0.)
        save = None
    else:
        pred,times = infer(models,data,0,mask,panel,progress)
        save = pred
    check(not panel or "speed:speed_xgboost" in pred, "Missing controls")
    progress(len(data),len(data))
    rows = list(score(truth,pred,mask[11:]))
    check_rows(rows,len(data))
    check(targets(truth)==metadata["target_hash"], "Targets changed")
    details = dict(**coverage(mask,record["placement"],truth,pred["fallback"]), **times,
                   truth=truth.fingerprint,target_hash=metadata["target_hash"],
                   compute_seconds=time.perf_counter()-begin,**resources())
    m = ledger.commit(cell,key,mask,save,rows,details)
    check_cell(ledger,m,record,metadata)
    ledger.log(phase="committed",cell=cell["cell"],source=m["source"],seal=ledger.previous)
    return m


def execute(directory, inv, binding, data, models, previous, tick):
    truth = Truth(data,models.flow,0,len(data))
    metadata = dict(identity(data,truth,0,len(data)), split="test", cells=CELLS,
                    target_hash=targets(truth), **binding)
    if previous:
        saved, ledger, metas, _ = previous
        check(saved==metadata, "Runtime, data or targets changed on resume")
    else:
        ledger, metas = Ledger(directory, metadata, False), []
    for i in range(len(metas),len(CELLS)):
        tick("condition",i,0)
        def progress(done, total):
            tick("scoring" if done==total else "inference",i,0,done)
        metas.append(condition(ledger,CELLS[i],inv["schedules"][i],models,data,truth,metadata,progress))
    summarize(directory,metas,truth,tick)
