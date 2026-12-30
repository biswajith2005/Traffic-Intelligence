"""One release, one campaign. Read-only commands never enable the archive reader."""
import argparse
import getpass
import os
import random
import subprocess
import sys
from uuid import uuid4

from src.forecasting.verify_freeze import data_guard
from .operations import monitor, now, Pause, Progress, writer
from .release import (APPROVE, RUN, RELEASE, ROOT, acceptance, approval, check,
                      digest, preflight, read)


class Gate:
    def __init__(self):
        self.permit = None

    def guard(self, event, args):
        if event == "open" and self.permit is not None and args[0] == self.permit and args[1]=="r":
            check(args[2] & (os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_CREAT)==0, "Read only")
            self.permit = None
            return
        data_guard(event,args)

    def archive(self, launch, root, session):
        from tools.phase8b.protocol import CFG, sha
        check(launch["scope"]==APPROVE and launch["release"]==digest(RELEASE)
              and read(root/"authorization.json")==launch, "Missing authorization")
        relative = CFG["data"]["processed_file_after_authorization"]
        check(relative=="data/metr_la/processed/test.npz", "Unexpected archive path")
        path = ROOT / relative
        receipt = root/"input.json"
        if receipt.exists():
            sealed(receipt)
        access = root/"first-access.json"
        if not access.exists():
            seal(access, dict(path=relative, session=session, utc=now(), authorization=digest(root/"authorization.json")))
        check(sealed(access)["authorization"]==digest(root/"authorization.json"), "Access record mismatch")
        check(path.resolve(strict=True)==path, "Redirected archive")
        self.permit = str(path)
        try:
            with path.open("rb") as f:
                raw = f.read(64*2**20+1)
        finally:
            self.permit = None
        check(0<len(raw)<=64*2**20, "Unexpected input size")
        info = dict(path=relative,sha256=sha(raw),size=len(raw),access=digest(access))
        if receipt.exists():
            check(info==sealed(receipt), "Input changed. Quarantine and investigate.")
        else:
            seal(receipt,info)
        return raw


def seal(path, obj):
    from tools.phase8b.protocol import atomic, encode
    marker = path.with_suffix(".seal")
    check(not path.exists() and not marker.exists(), "Existing record " + path.name)
    atomic(path,encode(obj))
    atomic(marker,digest(path).encode())


def sealed(path):
    check(digest(path)==path.with_suffix(".seal").read_text(), "Broken seal " + path.name)
    return read(path)


def binding(root, release_hash):
    launch = sealed(root/"authorization.json")
    approved = (root/"acceptance.json").read_bytes()
    check(launch["release"]==release_hash and launch["scope"]==APPROVE
          and launch["acceptance"]==acceptance(approved,launch["reviewer"],release_hash),
          "Approval mismatch")
    access = sealed(root/"first-access.json")
    info = sealed(root/"input.json")
    check(access["authorization"]==digest(root/"authorization.json")
          and info["access"]==digest(root/"first-access.json")
          and info["path"]==access["path"]=="data/metr_la/processed/test.npz", "Input provenance mismatch")
    return dict(release=release_hash,approval=access["authorization"],
                archive=info["sha256"],receipt=digest(root/"input.json"),run_id=RUN.name)


def completion(root, inv, release_hash, heartbeat=None):
    from .campaign import prefix
    directory = root/"conditions"
    _,ledger,metas,pairs = prefix(directory,inv,binding(root,release_hash),True,heartbeat)
    return dict(release=release_hash, run=digest(directory/"run.json"), summary=digest(directory/"summary.json"),
                final_cell_seal=ledger.previous,cells=len(metas),unique=len(ledger.cache),pairs=pairs)


def verify(root, inv, release_hash):
    record = sealed(root/"complete.json")
    check(record["results"]==completion(root,inv,release_hash), "Completion mismatch")
    print("PASS completed result hashes", record["results"])
    print("Completion SHA-256", digest(root/"complete.json"))


def run(args, inv, raw_review, gate):
    import numpy as np
    import torch
    from tools.phase8b.protocol import atomic, encode, resources, sha, ResourceStop
    from tools.phase8b.predict import Models
    from .campaign import decode, execute, prefix

    resume = args.action=="resume"
    if not resume:
        RUN.mkdir(parents=True,exist_ok=False)
    with writer(RUN):
        check(not (RUN/"complete.json").exists(), "Campaign already completed")
        session = uuid4().hex
        directory = RUN/"conditions"
        progress = Progress(RUN,inv,session)
        revision = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
        auth = dict(utc=now(),reviewer=args.reviewer,operator=getpass.getuser(),release=args.release,
                    scope=args.authorize,acceptance=sha(raw_review),session=session,
                    action=args.action,revision=revision,command=sys.argv)
        if resume:
            launch = sealed(RUN/"authorization.json")
            check(launch["release"]==args.release and launch["scope"]==APPROVE
                  and launch["reviewer"]==args.reviewer and launch["acceptance"]==sha(raw_review)
                  and (RUN/"acceptance.json").read_bytes()==raw_review, "Different campaign approval")
            check(not (RUN/"first-access.json").exists() or (RUN/"input.json").exists(),
                  "Unresolved first access. Stop for review.")
            seal(RUN/("resume-"+session+".json"),auth)
        else:
            atomic(RUN/"acceptance.json",raw_review)
            seal(RUN/"authorization.json",auth)
            launch = auth
        try:
            progress.tick("preparing",0,0)
            previous = None
            if directory.exists():
                previous = prefix(directory,inv,binding(RUN,args.release),
                                  heartbeat=lambda n: progress.tick("checking",n,0))
                progress.tick("verified",len(previous[2]),previous[3])
            used = sum((directory/m["source"]/"predictions.npz").stat().st_size
                       for m in (previous[2] if previous else []) if m["source"]==m["cell"]["cell"])
            resources(progress.deadline,max(0,35*2**30-used))
            if (directory/"summary.json").exists():
                results = completion(RUN,inv,args.release,lambda n: progress.tick("final_audit",230,270))
                seal(RUN/"complete.json",dict(utc=now(),results=results))
                progress.save("complete",exit_code=0,completion_sha256=digest(RUN/"complete.json"))
                return 0
            random.seed(42)
            np.random.seed(42)
            torch.manual_seed(42)
            torch.set_num_threads(1)
            models = Models()
            check(np.array_equal(models.flow.sensor_ids,inv["sensor_ids"]), "Wrong sensor order")
            resources(progress.deadline,max(0,35*2**30-used))
            raw = gate.archive(launch,RUN,session)
            data = decode(raw,inv["sensor_ids"])
            del raw
            execute(directory,inv,binding(RUN,args.release),data,models,previous,progress.tick)
            results = completion(RUN,inv,args.release,lambda n: progress.tick("final_audit",230,270))
            seal(RUN/"complete.json",dict(utc=now(),results=results))
            progress.save("complete",exit_code=0,completion_sha256=digest(RUN/"complete.json"))
        except (Pause,KeyboardInterrupt,ResourceStop) as exc:
            progress.save("paused",exit_code=75,reason=repr(exc))
            return 75
        except BaseException as exc:
            progress.save("review_required",exit_code=1,reason=repr(exc))
            raise
    return 0


def main():
    gate = Gate()
    sys.addaudithook(gate.guard)
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    sub = parser.add_subparsers(dest="action",required=True)
    sub.add_parser("status").add_argument("--watch",action="store_true")
    sub.add_parser("stop")
    for action in ("preflight","start","resume","verify"):
        p = sub.add_parser(action,allow_abbrev=False)
        p.add_argument("--release",required=True)
        if action in ("start","resume"):
            p.add_argument("--reviewer",required=True)
            p.add_argument("--authorize",required=True)
        if action=="resume":
            p.add_argument("--technical-interruption-reviewed",action="store_true",required=True)
    args = parser.parse_args()
    if args.action in ("status","stop"):
        monitor(RUN,getattr(args,"watch",False),args.action=="stop")
        return 0
    if args.action in ("start","resume"):
        raw_review = approval(args,digest(RELEASE))
        check(RUN.exists()==(args.action=="resume"),"Wrong campaign state")
    inv = preflight(args.release)
    if args.action=="preflight":
        print("SEALED preflight only. Application acceptance and explicit approval required separately.")
    elif args.action=="verify":
        verify(RUN,inv,args.release)
    else:
        return run(args,inv,raw_review,gate)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
