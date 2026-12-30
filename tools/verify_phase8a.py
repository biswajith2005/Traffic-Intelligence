"""Check the Phase 8A design lock without running experiments or opening the holdout."""
import csv
import hashlib
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "configs/forecasting/phase8a"
LOCK = PLAN / "SHA256SUMS"
FILES = (
    "configs/forecasting/phase8a/protocol.json",
    "configs/forecasting/phase8a/cells.csv",
    "docs/phase8a_evaluation_protocol.md",
    "tools/verify_phase8a.py",
    "configs/forecasting/model_freeze.json",
    "examples/member3_forecasting.py",
    "backend/app/placement.py",
    "backend/app/robustness.py",
    "backend/app/robustness_schemas.py",
    "backend/app/schemas.py",
    "backend/app/forecasting.py",
    "src/camera_network.py",
    "src/optimize_camera_placement.py",
    "src/camera_failure_simulation.py",
    "requirements-backend.txt",
    "requirements-vision.txt",
    "frontend/package-lock.json",
    "frontend/verify-api.mjs",
    "frontend/verify-workspace.mjs",
    "frontend/verify-replay.mjs",
    "frontend/verify-forecast.mjs",
    "frontend/verify-lab.mjs",
    "frontend/verify-placement.mjs",
    "frontend/verify-vision.mjs",
)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


def verify():
    expected = [digest(ROOT / name) + "  " + name for name in FILES]
    check(LOCK.read_text(encoding="ascii").splitlines() == expected, "Phase 8A lock mismatch")
    print("PASS design and dependency hashes", len(expected), "lock SHA-256", digest(LOCK))
    cfg = json.loads((PLAN / "protocol.json").read_text(encoding="utf-8"))
    check(cfg["test_access_authorized"] is False and cfg["execution_authorized"] is False,
          "Access gates must remain closed")
    check(cfg["manifest_sha256"] == digest(ROOT / "configs/forecasting/model_freeze.json"),
          "Wrong model freeze")
    from src.forecasting.verify_freeze import MANIFEST, audit, configuration, data_guard, read_json
    sys.addaudithook(data_guard)
    manifest = read_json(MANIFEST)
    audit(manifest)
    configuration(manifest)

    d = cfg["data"]
    n = d["rows"] - d["history_steps"] - len(d["leads_minutes"]) + 1
    step = timedelta(minutes=d["interval_minutes"])
    first = datetime.fromisoformat(d["first_row"])
    for field, offset in [("first_origin", 11), ("last_origin", n + 10), ("last_row", n + 16)]:
        check((first + offset * step).isoformat() == d[field], field)
    check(n == d["origins"] == 6837 and n + 11 == d["input_schedule_rows"] and
          n * 207 == d["origin_sensor_cells"] and n * 207 * 6 == d["speed_cells"], "Design counts")
    w = cfg["rules"]["warning"]
    primary = read_json(ROOT / "models/forecasting/coverage_aware_early_warning.json")["primary"]
    check(primary == dict(strategy="shared", policy=w["policy"], cuts=[w["coverage_raw"]], variant="raw")
          and w["xgboost_sigmoid"] == manifest["registry"]["xgboost_warning"]["threshold"]
          and w["historical"] == manifest["registry"]["historical_warning"]["threshold"], "Warning rules")

    panel, deployment = cfg["panel"], cfg["deployment"]
    check(panel["masks"] in manifest["availability_panels"], "Unregistered panel")
    header, *values = rows(ROOT / panel["masks"])
    schedule = []
    for seed in [panel["anchor_seed"], *panel["replicate_seeds"]]:
        levels = panel["anchor_outages_pct"] if seed == panel["anchor_seed"] else panel["partial_pct"]
        for pct in levels:
            column = f"visible_{seed}_{pct}"
            j = header.index(column)
            bits = [row[j] for row in values]
            check(len(bits) == 207 and set(bits) <= {"0", "1"} and
                  bits.count("0") == round(207 * pct / 100), column)
            schedule.append(["panel", "network", "", str(seed), f"hidden{pct}", column,
                             "all_controls_and_proposed"])
    price = deployment["costs"]["installation"] + deployment["costs"]["annual_maintenance"]
    check([b // price for b in deployment["budgets"]] == deployment["selected_counts"], "Budget counts")
    for arm, budgets, modes in [
        ("placement", deployment["budgets"], ["intact"]),
        ("failure", [deployment["failure_budget"]], deployment["failures"]),
    ]:
        for budget in budgets:
            for method in deployment["methods"]:
                for seed in deployment["seeds"]:
                    for mode in modes:
                        schedule.append([arm, method, str(budget), str(seed), mode, "", "proposed_only"])
    actual = rows(PLAN / "cells.csv")[1:]
    check([[f"C{i:03}", *row] for i, row in enumerate(schedule, 1)] == actual, "Cell list differs")
    counts = {arm: sum(row[0] == arm for row in schedule) for arm in deployment["cells_by_arm"]}
    check(counts == deployment["cells_by_arm"] and len(schedule) == deployment["total_logical_cells"]
          and len(set(map(tuple, schedule))) == len(schedule), "Missing or duplicate conditions")
    print("PASS planned grid arithmetic, warning settings, archived mask counts and logical cells", counts)
    print("Phase 8A only. No holdout or experiment authorized.")


if __name__ == "__main__":
    verify()
