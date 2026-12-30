"""Read-only design inputs, resources and deterministic site schedules."""
import csv
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from backend.app.config import METADATA
from backend.app.placement import PlacementService
from backend.app.readiness import parse_catalog
from backend.app.robustness import schedule
from backend.app.schemas import PlacementSpec
from tools.verify_phase8a import ROOT, PLAN, LOCK, check, digest

DESIGN = "402daf99fa67fd8b4c9a6c0ee25bcd6ef6bd7f36698e9ac6aa3a28d93f0b0833"
check(digest(LOCK) == DESIGN, "Wrong Phase 8A lock")
CFG = json.loads((PLAN / "protocol.json").read_text())
DEP = CFG["deployment"]
RT = CFG["runtime"]
BATCH = RT["inference_batch"]
GROUPS = CFG["populations"]
LEADS = CFG["data"]["leads_minutes"]
OUT = ROOT / "outputs" / "phase8b"
HERE = Path(__file__).resolve().parent
with (PLAN / "cells.csv").open(newline="") as stream:
    CELLS = list(csv.DictReader(stream))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def signature(*arrays):
    h = hashlib.sha256()
    for value in arrays:
        a = np.ascontiguousarray(value)
        h.update(encode([a.dtype.str, a.shape]))
        h.update(a.tobytes())
    return h.hexdigest()


def atomic(path, raw):
    temp = path.with_name(path.name + ".pending")
    with temp.open("wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def memory():
    if sys.platform == "win32":
        import ctypes as c
        stats = (c.c_ulonglong * 8)()
        stats[0] = c.sizeof(stats)
        counters = (c.c_size_t * 12)()
        counters[0] = c.sizeof(counters)
        kernel = c.windll.kernel32
        if not (kernel.GlobalMemoryStatusEx(stats) and c.windll.psapi.GetProcessMemoryInfo(
                c.c_void_p(-1), counters, c.sizeof(counters))):
            raise OSError("Windows memory counters unavailable")
        return counters[2], counters[1], stats[2]
    fields = {}
    for file in ("/proc/self/status", "/proc/meminfo"):
        for line in Path(file).read_text().splitlines():
            key, _, value = line.partition(":")
            if key in ("VmRSS", "VmHWM", "MemAvailable"):
                fields[key] = int(value.split()[0]) * 1024
    return fields["VmRSS"], fields["VmHWM"], fields["MemAvailable"]


class ResourceStop(RuntimeError):
    pass


def resources(deadline=None, required_bytes=0):
    rss, peak, free = memory()
    disk = shutil.disk_usage(ROOT).free
    if deadline is not None and time.monotonic() >= deadline:
        raise ResourceStop("Time limit reached")
    if (rss > RT["max_process_rss_gib"] * 2**30 or free < RT["min_free_system_gib"] * 2**30
            or disk < RT["min_free_disk_gib"] * 2**30 + required_bytes):
        raise ResourceStop(f"Resource limit in bytes: RSS={rss}, free RAM={free}, free disk={disk}")
    return dict(rss=rss, peak_rss=peak, free_ram=free, free_disk=disk)


def packed(mask):
    return np.packbits(mask, bitorder="little").tobytes()


class Schedules:
    def __init__(self):
        catalog = parse_catalog((ROOT / METADATA).read_bytes())
        self.ids = [s.sensor_id for s in catalog.sensors]
        self.service = PlacementService(ROOT, catalog)
        with (ROOT / CFG["panel"]["masks"]).open() as stream:
            panel = list(csv.DictReader(stream))
        check([r["sensor_id"] for r in panel] == self.ids, "Mask order")
        self.panel = {k: np.array([int(r[k]) for r in panel], bool)
                      for k in panel[0] if k != "sensor_id"}
        self.plans = {}

    def make(self, cell, windows):
        if cell["arm"] == "panel":
            mask = self.panel[cell["availability_column"]]
            return np.broadcast_to(mask, (windows + 11, len(self.ids))), None
        spec = PlacementSpec(algorithm=cell["method"], budget=int(cell["budget"]), seed=int(cell["seed"]))
        key = (spec.algorithm, spec.seed, spec.budget)
        if key not in self.plans:
            self.plans[key] = self.service.plan(spec)
        plan = self.plans[key]
        check(len(plan.selected_ids) == spec.budget // 100, "Budget violation")
        config = SimpleNamespace(windows=windows, **{k: DEP[k] for k in
                                 ("multiple", "burst_pct", "burst_steps", "dropout_pct")})
        online = schedule(self.service.network, plan, config, cell["scenario"])
        check(online.shape == (windows + 11, 207) and not online[:, ~np.array(plan.availability)].any(),
              "Invalid schedule")
        cost = self.service.network.evaluate_selection(plan.selected_ids, spec.budget)
        return online, dict(ids=plan.selected_ids, **cost)

    def inventory(self, directory):
        """Only design dimensions and training-derived placement enter this routine."""
        directory.mkdir(parents=True, exist_ok=True)
        records = []
        sources = {}
        for cell in CELLS:
            online, plan = self.make(cell, CFG["data"]["origins"])
            raw = packed(online)
            key = sha(raw)
            name = directory / (key + ".bits")
            if not name.exists():
                atomic(name, raw)
            check(digest(name) == key, "Damaged mask file")
            records.append(dict(**cell, schedule_sha256=key, placement=plan,
                                prediction_source=sources.setdefault(key, cell["cell"])))
        manifest = dict(design=DESIGN, sensor_ids=self.ids, shape=[6848, 207],
                        packing="numpy.packbits, C order, little bit order", schedules=records,
                        unique=len(sources))
        raw = encode(manifest)
        path = directory / "inventory.json"
        if not path.exists():
            atomic(path, raw)
        check(digest(path) == sha(raw), "Schedule reproducibility failure")
        return sha(raw), len(sources)
