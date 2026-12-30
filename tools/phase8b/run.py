"""A run has an immutable identity, an append-only log and one atomic checkpoint per cell."""
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np
import torch

from src.forecasting.scaler import SensorScaler
from src.forecasting.sequences import ForecastSequences
from .predict import Models, PRIMARY, batches
from .protocol import (BATCH, CELLS, CFG, DESIGN, HERE, ROOT, RT, Schedules, atomic, check,
                       digest, encode, packed, resources, sha, signature)
from .scoring import Truth, score


def clean(obj):
    if isinstance(obj, dict):
        return {key: clean(value) for key,value in obj.items()}
    if isinstance(obj, (tuple,list)):
        return [clean(value) for value in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def fingerprint():
    files = [*HERE.glob("*.py"), ROOT/"tools/verify_phase8a.py", ROOT/"backend/app/readiness.py",
             ROOT/"backend/app/config.py", ROOT/"tests/phase8b/test_runner.py"]
    hashes = {f.relative_to(ROOT).as_posix():digest(f) for f in sorted(files)}
    return dict(design=DESIGN, files=hashes, sha256=sha(encode(hashes)))


def setup():
    check(os.environ.get("PYTHONHASHSEED") == "42", "Launch with PYTHONHASHSEED=42")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(RT["torch_threads"])
    resources()
    data = ForecastSequences("validation", SensorScaler.load())
    check(len(data) == 3411 and data.mph.shape == data.mask.shape == (3428,207)
          and np.isin(data.mask,[0,1]).all() and np.isfinite(data.mph).all()
          and (data.mph[data.mask == 1] > 0).all(), "Validation input error")
    check(str(data.times[11])[:19] == "2012-05-23T08:05:00" and
          str(data.times[-7])[:19] == "2012-06-04T04:15:00", "Wrong validation clock")
    plans = Schedules()
    check(np.array_equal(plans.ids, data.sensor_ids), "Schedule catalog mismatch")
    return data, plans, Models()


def infer(models, data, start, mask, panel, report=lambda *args: None):
    n = len(mask)-11
    predictions = {}
    times = dict(stack=0., controls=0.)
    for i, batch in batches(data, start, mask):
        if (i // BATCH) % RT["resource_checks_every_batches"] == 0:
            report(i, n)
        before = time.perf_counter()
        output = models.proposed(batch)
        times["stack"] += time.perf_counter()-before
        if panel:
            before = time.perf_counter()
            output.update(models.controls(batch, output))
            times["controls"] += time.perf_counter()-before
        else:
            output = {k:output[k] for k in sorted(PRIMARY)}
        if not predictions:
            predictions = {k: np.empty((n,*v.shape[1:]),v.dtype) for k,v in output.items()}
        check(predictions.keys() == output.keys(), "Output schema changed between batches")
        for k, v in output.items():
            check(len(v) == len(batch), "Unexpected output length")
            predictions[k][i:i+len(batch)] = v
    return predictions, times


def identity(data, truth, start, count):
    return dict(runner=fingerprint()["sha256"], design=DESIGN, models=CFG["manifest_sha256"],
                split="validation", start=start, count=count, truth=truth.fingerprint,
                inputs=signature(data.mph, data.mask, data.times, data.sensor_ids),
                python=sys.version, hardware=platform.platform(), processor=platform.processor(),
                torch=torch.__version__, numpy=np.__version__, batch=BATCH, device="cpu",
                threads=torch.get_num_threads(), seed=42,
                native={k:os.getenv(k) for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")})


class Ledger:
    def __init__(self, directory, metadata, resume):
        self.path = directory
        self.key = sha(encode(metadata))
        if resume:
            check(digest(directory/"run.json") == self.key, "Resume identity mismatch")
        else:
            directory.mkdir(parents=True, exist_ok=False)
            atomic(directory/"run.json", encode(metadata))
        self.previous = self.key
        self.cache = {}

    def log(self, **fields):
        entry = dict(utc=datetime.now(timezone.utc).isoformat(), **fields)
        with (self.path/"progress.jsonl").open("ab") as log:
            log.write(encode(clean(entry))+b"\n")

    def cache_key(self, online):
        return sha(encode([self.key, online.shape])+packed(online))

    def verify(self, cell, key):
        path = self.path/cell["cell"]
        check(digest(path/"done.json") == (path/"seal").read_text(), "Checkpoint seal mismatch")
        meta = json.loads((path/"done.json").read_bytes())
        check(meta["cell"] == cell and meta["key"] == key and meta["previous"] == self.previous,
              "Checkpoint out of order or different inputs")
        check(meta["source"] == self.cache.get(key, cell["cell"]), "Incorrect prediction source")
        expected = {"metrics.json", "schedule.bits"}
        if meta["source"] == cell["cell"]:
            expected.add("predictions.npz")
        check(set(meta["files"]) == expected, "Missing checkpoint entries")
        for name in expected:
            check(digest(path/name) == meta["files"][name], "Damaged checkpoint " + name)
        self.cache[key] = meta["source"]
        self.previous = digest(path/"done.json")
        return meta

    def checked_source(self, name):
        path = self.path/name
        check(digest(path/"done.json") == (path/"seal").read_text(), "Damaged cache record")
        meta = json.loads((path/"done.json").read_bytes())
        check(digest(path/"predictions.npz") == meta["files"]["predictions.npz"], "Damaged predictions")
        return path

    def commit(self, cell, key, online, predictions, rows, details):
        name = cell["cell"]
        stage = self.path/("pending-"+name+"-"+uuid4().hex)
        stage.mkdir()
        atomic(stage/"schedule.bits", packed(online))
        atomic(stage/"metrics.json", encode(clean(rows)))
        if predictions is not None:
            with (stage/"predictions.npz").open("xb") as stream:
                np.savez(stream, **predictions)
                stream.flush()
                os.fsync(stream.fileno())
        hashes = {f.name:digest(f) for f in stage.iterdir()}
        meta = dict(cell=cell, key=key, source=self.cache.get(key,name), previous=self.previous,
                    files=hashes, details=details)
        atomic(stage/"done.json", encode(clean(meta)))
        atomic(stage/"seal", digest(stage/"done.json").encode())
        stage.rename(self.path/name)
        return self.verify(cell,key)


def load_predictions(path, proposed_only=False):
    with np.load(path/"predictions.npz", allow_pickle=False) as saved:
        return {key:saved[key] for key in (sorted(PRIMARY) if proposed_only else saved.files)}


def coverage(online, placement, truth, fallback):
    current = online[11:]
    deployed = placement["count"] if placement else 207
    return dict(placement=placement, failed_steps=int(deployed*len(online)-online.sum()) if placement else None,
                online_fraction=float(online.mean()), min_online=int(online.sum(1).min()),
                max_online=int(online.sum(1).max()), unavailable_history=int(fallback.sum()),
                unselected=207-deployed, failed_origins=int(deployed*len(current)-current.sum()) if placement else None,
                effective=int((current & (truth.origin >= 0)).sum()),
                visible_missing=int((current & (truth.origin < 0)).sum()))


def execute(directory, data, plans, models, start, n, resume=False, seconds=None, cells=CELLS):
    check(0 <= start < start+n <= len(data) == 3411, "Validation windows only")
    deadline = time.monotonic()+seconds if seconds is not None else None
    truth = Truth(data, models.flow, start, n)
    ledger = Ledger(directory, dict(**identity(data,truth,start,n), cells=cells), resume)
    expected = signature(truth.flow.sensor_ids,truth.t,truth.origin,truth.labels,truth.minutes,truth.joint)
    completed = [(directory/c["cell"]).exists() for c in cells]
    check(completed == sorted(completed, reverse=True), "Gap in checkpoint sequence")
    metas = []
    try:
        for cell in cells:
            resources(deadline)
            name = cell["cell"]
            begin = time.perf_counter()
            schedule, plan = plans.make(cell,len(data))
            mask = schedule[start:start+n+11]
            key = ledger.cache_key(mask)
            if (directory/name).exists():
                check(resume, "Already committed")
                metas.append(ledger.verify(cell,key))
                ledger.log(cell=name, phase="verified")
                continue
            def progress(done, total):
                ledger.log(cell=name, phase="inference", done=done, total=total, **resources(deadline))

            panel = cell["arm"] == "panel"
            if key in ledger.cache:
                progress(0,n)
                source = ledger.checked_source(ledger.cache[key])
                check((source/"schedule.bits").read_bytes() == packed(mask), "Reuse mismatch")
                pred = load_predictions(source, not panel)
                check(not panel or "speed:speed_xgboost" in pred, "Insufficient cache scope")
                times = dict(stack=0., controls=0.)
                save = None
            else:
                pred, times = infer(models,data,start,mask,panel,progress)
                save = pred
            ledger.log(cell=name, phase="scoring", **resources(deadline))
            rows = list(score(truth,pred,mask[11:]))
            hashes = signature(truth.flow.sensor_ids,truth.t,truth.origin,truth.labels,truth.minutes,truth.joint)
            check(hashes == expected, "Evaluation targets changed")
            details = dict(**coverage(mask,plan,truth,pred["fallback"]), **times,
                           truth=truth.fingerprint, target_hash=hashes,
                           compute_seconds=time.perf_counter()-begin, **resources(deadline))
            meta = ledger.commit(cell,key,mask,save,rows,details)
            metas.append(meta)
            ledger.log(cell=name, phase="committed", source=meta["source"], completed=len(metas),
                       seconds=time.perf_counter()-begin, seal=ledger.previous)
            del rows, pred, save
        ledger.log(phase="cells_verified", count=len(metas), final_seal=ledger.previous)
        return metas
    except BaseException as exc:
        ledger.log(phase="stopped", error=repr(exc), completed=len(metas))
        raise
