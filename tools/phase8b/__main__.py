"""Only validation and training-derived schedules are permitted in this preparation CLI."""
import argparse
import json
import re
import sys
import time

from src.forecasting.verify_freeze import data_guard

sys.addaudithook(data_guard)

from tools.verify_phase8a import verify
from .benchmark import benchmark, parity
from .protocol import CELLS, OUT, RT, Schedules, atomic, check, encode, resources
from .reports import summarize
from .run import execute, fingerprint, setup
from .scoring import Truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inventory","verify","benchmark","rehearse","validation"))
    parser.add_argument("--run-id")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--seconds", type=int)
    args = parser.parse_args()
    if args.seconds is not None and (args.seconds <= 0 or args.action not in ("rehearse","validation")):
        parser.error("Time limits apply to positive-duration validation runs")
    if args.resume and args.action not in ("rehearse","validation"):
        parser.error("Only condition runs can be resumed")
    if args.action in ("rehearse","validation","benchmark"):
        if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}",args.run_id or ""):
            parser.error("Provide a unique --run-id")
    verify()
    lock = fingerprint()
    seal = OUT/"runner.json"
    if seal.exists():
        check(json.loads(seal.read_bytes()) == lock, "Runner fingerprint changed")
    print("Runner SHA-256",lock["sha256"],flush=True)
    if args.action == "verify":
        check(seal.exists(),"Runner fingerprint unavailable")
        return
    resources()
    if args.action == "inventory":
        result = Schedules().inventory(OUT/"runs"/"masks")
        print("Schedule inventory SHA-256 and unique grids",result)
        return
    root = OUT/"runs"/"validation"/args.run_id
    data, plans, models = setup()
    if args.action == "benchmark":
        root.mkdir(parents=True, exist_ok=False)
        inventory, unique = plans.inventory(OUT/"runs"/"masks")
        tested = parity(data,plans,models)
        atomic(root/"parity.json",encode(tested))
        result = benchmark(data,plans,models,root,unique)
        result.update(split="validation", parity_checks=len(tested), runner=lock,
                      schedule_inventory_sha256=inventory)
        atomic(root/"benchmark.json",encode(result))
        print(result["full_hours"],result["reuse_hours"],result["prediction_and_row_gib"])
        return

    cells = CELLS
    if args.action == "rehearse":
        cells = [CELLS[i-1] for i in (1,3,5,21,36,41,46,81,100,102,103,104)]
    deadline = time.monotonic()+args.seconds if args.seconds else None
    resources(deadline, required_bytes=args.count * len(cells) * 100_000)
    metas = execute(root,data,plans,models,args.start,args.count,args.resume,args.seconds,cells)
    report = summarize(root,metas,Truth(data,models.flow,args.start,args.count),deadline)
    print("Validation cells",report["cells"],"reused",report["reused"],
          "paired reports",len(report["comparisons"]),"seal",report["final_cell_seal"])


if __name__ == "__main__":
    main()
