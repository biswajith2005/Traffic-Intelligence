"""Single writer, cooperative pause, read-only monitoring and time estimates."""
import json
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone

from .release import ROOT, read, check


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def writer(root):
    import msvcrt
    with (root/"writer.lock").open("a+b") as stream:
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as exc:
            raise RuntimeError("Campaign writer already active") from exc
        yield


def monitor(root, watch=False, stop=False):
    path = root/"status.json"
    if not path.exists():
        check(not stop,"No active evaluation")
        print("No campaign status recorded")
        return
    while True:
        obj = read(path)
        if obj["state"]=="running":
            try:
                with writer(root):
                    obj = read(path)
                    check(obj["state"]!="running", "Stale status. No writer holds the lock. Investigate before resume.")
            except RuntimeError:
                pass
        print(json.dumps(obj,indent=2), flush=True)
        if stop:
            check(obj["state"]=="running", "Campaign is not running")
            (root/("stop-"+obj["session"])).touch()
            print("Pause requested. Wait for paused status before resuming.")
        if not watch or obj["state"]!="running":
            return
        time.sleep(15)


class Pause(Exception):
    pass


class Progress:
    def __init__(self, root, inv, session):
        self.root, self.session = root, session
        self.begin = time.monotonic()
        self.deadline = self.begin+16*3600
        projection = read(ROOT/"outputs/phase8b/verification.json")["projection"]
        pairs = projection["paired_hours_slowest_scaled"]*3600
        cells = projection["with_reuse_hours"]*3600-pairs
        weights = [2 if r["arm"]=="panel" else 1 if r["prediction_source"]==r["cell"] else .09
                   for r in inv["schedules"]]
        self.seconds = [w*cells/sum(weights) for w in weights]
        self.pair_seconds = pairs/270
        self.cells = self.pairs = 0
        self.first = {}
        self.phase = "preparing"

    def save(self, state, **details):
        from tools.phase8b.protocol import atomic, encode
        obj = dict(utc=now(), session=self.session, pid=os.getpid(), state=state, phase=self.phase,
                   cells=self.cells, total_cells=230, pairs=self.pairs,total_pairs=270,
                   session_seconds=round(time.monotonic()-self.begin), **details)
        atomic(self.root/"status.json",encode(obj))
        with (self.root/"sessions.jsonl").open("ab") as f:
            f.write(encode(obj)+b"\n")
        if state!="running" or self.phase in ("condition","pairs","summary"):
            print(obj["utc"],state,self.phase,self.cells,self.pairs,details.get("eta_seconds",""),flush=True)

    def tick(self, phase, cells, pairs, origins=0):
        from tools.phase8b.protocol import resources
        self.phase, self.cells, self.pairs = phase,cells,pairs
        usage = resources(self.deadline)
        if (self.root/("stop-"+self.session)).exists():
            raise Pause()
        estimate = sum(self.seconds[cells:]) + (270-pairs)*self.pair_seconds
        if cells<230:
            estimate -= self.seconds[cells]*.85*origins/6837
        if phase in ("condition","pairs"):
            self.first.setdefault(phase,(time.monotonic(),estimate))
        stage = "pairs" if cells==230 else "condition"
        if stage in self.first:
            since, before = self.first[stage]
            if before-estimate>60:
                factor = (time.monotonic()-since)/(before-estimate)
                fixed = 270*self.pair_seconds if stage=="condition" else 0
                estimate = fixed + (estimate-fixed)*factor
        self.save("running", origins_processed=origins, eta_seconds=round(estimate), **usage)
