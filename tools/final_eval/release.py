"""Sealed release inputs. No path to the held-out file is inspected here."""
import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

from tools.verify_phase8a import ROOT, LOCK, check, digest

RELEASE = ROOT / "configs/evaluation/phase8b_release.json"
OUT = ROOT / "outputs/final_evaluation"
RUN = OUT / "TI-8A-v1/release-01"
ACCEPTANCE = OUT / "acceptance.json"
MASKS = ROOT / "outputs/phase8b/runs/masks"
APPROVE = "AUTHORIZE TI-8A-v1 release-01 HELD-OUT EVALUATION"
PINS = {
    "configs/forecasting/phase8a/SHA256SUMS": "402daf99fa67fd8b4c9a6c0ee25bcd6ef6bd7f36698e9ac6aa3a28d93f0b0833",
    "configs/forecasting/model_freeze.json": "5002ef4e57311f8c965d362324f53a2e818eae2419908e8dfa9d193b00383ecd",
    "outputs/phase8b/runner.json": "6ceb45b9e2291a7b9e1d650f5d2ad68b6aeb3077ba25d23f6bb6d7b81fb67a34",
    "outputs/phase8b/verification.json": "0d21a512254dea86bc9882ce6bb350024cf6caf1659cbb86dad9b8d104c28141",
    "outputs/phase8b/runs/masks/inventory.json": "adb8eb39c9b287abf4d77129ef39f99de1d29e066ef644a661dd9cb778f185ab",
}


def read(path):
    return json.loads(path.read_bytes())


def describe():
    for name, expected in PINS.items():
        check(digest(ROOT / name) == expected, "Release dependency changed " + name)
    bundle = [*Path(__file__).parent.glob("*.py"), ROOT / "tests/final_eval/test_release.py", OUT/".gitignore",
              ROOT / "configs/evaluation/acceptance.template.json", ROOT / "docs/phase8b_release.md"]
    freeze = read(ROOT / "configs/forecasting/model_freeze.json")
    protocol = read(LOCK.parent / "protocol.json")
    packages = [*freeze["packages"], "pydantic", "fastapi", "threadpoolctl", "joblib"]
    return dict(
        schema=1, protocol="TI-8A-v1", run_id=RUN.name, state="sealed_pending_review",
        test_access_authorized=False, execution_authorized=False,
        base_revision="d08fd703d950e6d8c2afda00af250fe39b7028f7",
        adapter={f.relative_to(ROOT).as_posix():digest(f) for f in sorted(bundle)}, pins=PINS,
        runner=read(ROOT / "outputs/phase8b/runner.json")["sha256"],
        design=protocol["data"], runtime=protocol["runtime"], warning=protocol["rules"]["warning"],
        conditions=230, distinct_predictions=151, exact_reuses=79, matched_pairs=270,
        schedule_binding="Ordered inventory entries bind deployments, sensor IDs and complete packed grids",
        resources=dict(working_gib=35, session_hours=16, projected_hours=11.788183670285745),
        environment=dict(python=sys.version, platform=platform.platform(), processor=platform.processor(),
                         native={k:os.getenv(k) for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")},
                         packages={k:version(k) for k in packages}),
        authorization=dict(approval=APPROVE, requires="Named reviewer, A01-A10 passes, trusted release SHA-256",
                           scope="One campaign, fresh approval on every resume, no refitting or tuning",
                           acceptance=ACCEPTANCE.relative_to(ROOT).as_posix()),
        output=RUN.relative_to(ROOT).as_posix())


def acceptance(raw, reviewer, release_hash):
    info = json.loads(raw)
    check(reviewer.strip() and info["reviewer"] == reviewer and info["release_sha256"] == release_hash,
          "Review identity or digest mismatch")
    check(set(info["cases"]) == {f"A{i:02}" for i in range(1, 11)}, "Missing application checks")
    for name, case in info["cases"].items():
        check(case["status"] == "pass" and all(isinstance(case[k],str) and case[k].strip()
              for k in ("environment","command","evidence","ticket")), "Unapproved case " + name)
    return hashlib.sha256(raw).hexdigest()


def approval(args, release_hash):
    check(args.authorize == APPROVE and args.release == release_hash, "Explicit release approval required")
    raw = ACCEPTANCE.read_bytes()
    acceptance(raw, args.reviewer, release_hash)
    return raw


def preflight(expected):
    check(expected == digest(RELEASE), "Release digest mismatch")
    check(os.getenv("PYTHONHASHSEED") == "42", "Set PYTHONHASHSEED=42 before launching")
    manifest = read(RELEASE)
    check(manifest == describe(), "Adapter, environment or release mismatch")
    subprocess.run([sys.executable, "-B", "-m", "tools.phase8b", "verify"], cwd=ROOT, check=True)
    from tools.phase8b.protocol import CELLS, Schedules, packed, sha, resources
    from tools.phase8b.reports import comparisons
    from tools.phase8b.run import fingerprint
    check(fingerprint()["sha256"] == manifest["runner"], "Runner mismatch")
    inv = read(MASKS / "inventory.json")
    plans = Schedules()
    check(inv["sensor_ids"] == plans.ids and inv["shape"] == [6848,207]
          and inv["design"] == digest(LOCK), "Incorrect schedule catalog")
    seen = {}
    for cell, record in zip(CELLS, inv["schedules"], strict=True):
        online, placement = plans.make(cell, 6837)
        raw = packed(online)
        key = sha(raw)
        check(record == dict(**cell, schedule_sha256=key, placement=placement,
                             prediction_source=seen.setdefault(key, cell["cell"])),
              "Schedule or deployment changed " + cell["cell"])
        check((MASKS / (key+".bits")).read_bytes() == raw, "Damaged schedule " + key)
    pairs = list(comparisons([dict(cell=c) for c in CELLS]))
    check(len(CELLS)==230 and len(seen)==151 and len(pairs)==270, "Wrong evaluation grid")
    print("PASS release, 230 conditions, 151 distinct schedules, 79 reuses, 270 pairs", flush=True)
    print("Resources (bytes)", resources(required_bytes=0 if RUN.exists() else 35*2**30), flush=True)
    return inv
