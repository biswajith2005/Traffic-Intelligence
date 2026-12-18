"""Read-only freeze checks. Run with python -B -m src.forecasting.verify_freeze."""
import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "configs/forecasting/model_freeze.json"
MODELS = ROOT / "models/forecasting"
REPORTS = ROOT / "outputs/forecasting"
DATA = ROOT / "data/metr_la"
ALLOWED_DATA = {"graph_sensor_locations.csv", "processed/free_flow.npz",
                "processed/sequences/scaler.npz", "processed/train.npz", "processed/validation.npz"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def data_guard(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        path = Path(args[0].decode() if isinstance(args[0], bytes) else args[0])
        if path.name.lower() in ("test.npz", "metr-la.h5"):
            raise PermissionError("Reserved data access blocked")
        if "metr_la" in path.parts:
            path = path.resolve()
            if path.is_relative_to(DATA) and path.relative_to(DATA).as_posix() not in ALLOWED_DATA:
                raise PermissionError("Unexpected data access")


def audit(m):
    check(m["schema_version"] == 1 and m["status"] == "frozen" and m["hash_algorithm"] == "SHA-256",
          "Incompatible freeze manifest")
    errors = []
    if sys.version.split()[0] != m["python"]:
        errors.append("Python version differs from " + m["python"])
    for name, expected in m["packages"].items():
        try:
            actual = version(name)
            if actual != expected:
                errors.append(f"{name} {actual}, expected {expected}")
        except PackageNotFoundError:
            errors.append(f"Missing dependency {name}")
    files = m["artifacts"]
    for key, item in files.items():
        try:
            path = (ROOT / key).resolve()
            if not path.is_relative_to(ROOT) or (path.is_relative_to(DATA) and
                    path.relative_to(DATA).as_posix() not in ALLOWED_DATA):
                errors.append(f"Disallowed path {key}")
                continue
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != item["sha256"] or path.stat().st_size != item["bytes"]:
                errors.append(f"Fingerprint mismatch {key}")
        except OSError as exc:
            errors.append(f"{key} unavailable: {exc}")
    if errors:
        raise ValueError("\n".join(errors))
    print("PASS SHA-256", len(files), dict(Counter(v["kind"] for v in files.values())))
    print("PASS Python", m["python"], "and", len(m["packages"]), "pinned packages")
    registry = m["registry"]
    referenced = set()
    for name, item in registry.items():
        referenced.update(item["artifacts"])
        check(set(item["depends_on"]) <= registry.keys(), f"Unknown dependency in {name}")
        check(set(item["artifacts"]) <= files.keys(), f"Missing artifact mapping for {name}")
        check(item["source"] in files, f"Untracked implementation for {name}")
    check(all(k in referenced for k, f in files.items() if f["kind"] == "model"),
          "Unregistered model artifact")
    check(m["proposed"] == ["speed","severity","probability","duration","warning"] and
          set(m["proposed"]) == {k for k, v in registry.items() if v["role"] == "proposed"},
          "Proposed registry differs")
    check(registry["xgboost_warning"]["threshold"] == .120 and
          registry["historical_warning"]["threshold"] == .160, "Control registry differs")
    check(m["seed"] == 42 and m["severity_codes"] == {
        "-1":"Unknown", "0":"Low", "1":"Medium", "2":"High"}, "Seed or severity codes changed")
    print("PASS registry", len(registry), "entries")


def configuration(m):
    import numpy as np
    import pandas as pd
    import torch
    from .config import TargetConfig, WindowConfig
    from .scaler import SensorScaler
    from .targets import FreeFlow
    from .congestion_duration import COLUMNS
    from .features import FEATURES
    from .coverage_aware_probability import WIDTH
    from .train_gru_attention_dropout import CHECKPOINT

    torch.set_num_threads(1)
    check(m["window"] == asdict(WindowConfig()) == dict(history=12, horizon=6, interval_minutes=5, stride=1),
          "Window mismatch")
    check(m["thresholds"] == asdict(TargetConfig()) == dict(free_flow_quantile=.95,
          low_ratio=.75, medium_ratio=.5), "Severity mismatch")
    flow, scaler = FreeFlow.load(), SensorScaler.load()
    ids = flow.sensor_ids
    check(len(set(ids)) == len(ids) == m["sensors"] == 207, "Sensor count or uniqueness")
    metadata = pd.read_csv(DATA/"graph_sensor_locations.csv", dtype={"sensor_id": str})
    np.testing.assert_array_equal(metadata.sensor_id, ids)
    np.testing.assert_array_equal(metadata["index"], np.arange(207))
    np.testing.assert_array_equal(scaler.sensor_ids, ids)
    check(flow.config == TargetConfig() and np.isfinite(scaler.mean).all() and
          np.isfinite(scaler.scale).all() and (scaler.scale > 0).all(), "Scaler or references")
    check(CHECKPOINT == MODELS/"gru_attention_dropout.pt", "Incorrect attention dependency")
    reports = {}
    for stem, mirror in m["configuration_reports"].items():
        cfg = read_json(MODELS/(stem+".json"))
        stored = read_json(REPORTS/mirror)
        check(all(stored[k] == v for k, v in cfg.get("report", cfg).items()), f"Report mismatch {stem}")
        reports[stem] = cfg
    primary = dict(variant="raw", strategy="shared", cuts=[.119], policy="threshold")
    warning = reports["coverage_aware_early_warning"]
    check(primary == m["warning"] == warning["primary"] == warning["alternatives"]["f2"]
          and warning["horizon_minutes"] == 30, "Warning policy changed")
    check(reports["early_warning"]["Sigmoid"]["f2"] == .120 and
          reports["early_warning"]["Historical"]["f2"] == .160, "Control thresholds changed")
    for name in ("gru", "gru_attention", "gru_attention_dropout"):
        cfg = reports[name]
        state = torch.load(MODELS/(name+".pt"), map_location="cpu", weights_only=True)
        check(cfg["window"] == m["window"] and cfg["architecture"] == state["architecture"]
              and cfg["best_epoch"] == state["epoch"] and cfg["seed"] == 42, name+" metadata")
        history = pd.read_csv(REPORTS/name/"training_history.csv")
        best = history.loc[history.validation_loss.idxmin()]
        check(best.epoch == state["epoch"] and np.isclose(best.validation_loss, cfg["best_loss"]),
              name+" selection")
        for key, expected in (("ids", ids), ("mean", scaler.mean), ("scale", scaler.scale)):
            np.testing.assert_array_equal(state[key], expected, err_msg=name+" "+key)
    for stem in ("coverage_aware_probability", "coverage_aware_duration"):
        cfg = reports[stem]
        history = pd.read_csv(REPORTS/stem/"training_history.csv")
        saved = torch.load(MODELS/(stem+".pt"), map_location="cpu", weights_only=True)
        if stem.endswith("probability"):
            check(saved["calibration"] == cfg["calibration"] and cfg["inputs"] == WIDTH == 110,
                  "Onset calibration or width")
            check(history.groupby("head").apply(lambda g: int(g.loc[g.selection.idxmin(),"epoch"])).to_dict()
                  == cfg["epochs"], "Probability epoch mismatch")
        else:
            check(cfg["winner"] == saved["loss"] == "mae" and
                  list(saved["calibration"]) == cfg["state_calibration"], "Duration settings")
            check(history[history.kind != "state"].sort_values("selection").iloc[0].kind == "mae",
                  "Duration loss selection mismatch")
        with np.load(MODELS/(stem+".npz"), allow_pickle=False) as ref:
            np.testing.assert_array_equal(ref["ids"], ids)
            if stem.endswith("probability"):
                for key in ("state", "onset"):
                    check(ref[key].shape == (24,207) and ((ref[key]>=0)&(ref[key]<=1)).all(), key+" prior")
            else:
                check(ref["mean"].shape == (207,) and (ref["mean"]>=5).all(), "Duration prior")
    check(reports["onset"]["features"] == reports["duration"]["features"] ==
          m["control_duration_onset_features"] == COLUMNS and
          reports["xgboost"]["features"] == m["speed_features"] == FEATURES, "Tree feature names differ")
    for path in m["availability_panels"]:
        table = pd.read_csv(ROOT/path, dtype={"sensor_id":str})
        np.testing.assert_array_equal(table.sensor_id, ids)
        for key in table.columns[1:]:
            parts = key.split("_")
            seed = 42 if len(parts)==2 else int(parts[1])
            expected = np.ones(207, int)
            expected[np.random.default_rng(seed).permutation(207)[:round(207*int(parts[-1])/100)]] = 0
            np.testing.assert_array_equal(table[key], expected)
    print("PASS window, 207 IDs, scaler, free flow, configurations, report mirrors and research masks")
    return flow


class SyntheticSeries:
    def __len__(self):
        return len(self.starts)


def inference(m, flow):
    import numpy as np
    from .config import WindowConfig
    from .historical_average import HistoricalAverage, persistence
    from .gru_model import GRUForecast
    from .gru_attention_model import AttentionForecast
    from .xgboost_model import XGBoostForecast
    from .congestion_severity import predict_severity
    from .coverage_aware_probability import CoverageProbability
    from .coverage_aware_duration import CoverageDuration
    from .coverage_aware_early_warning import CoverageWarning, PolicyState
    from .congestion_duration import DurationModel
    from .severe_probability import OnsetModel
    from .early_warning import EarlyWarning
    from .targets import classify_ratios

    ids = flow.sensor_ids
    origins = np.datetime64("2024-01-01T12:00","ns")+np.arange(3)*np.timedelta64(5,"m")
    times = origins[:,None]+np.arange(1,7)*np.timedelta64(5,"m")
    x = np.tile(flow.mph, (3,12,1))
    x[:, -1, :4] *= [.85,.60,.30,.45]
    mask = np.ones_like(x, dtype=np.uint8)
    mask[0, :4, 8] = 0
    availability = np.ones_like(mask)
    availability[1, :, 3::2] = 0
    availability[1, 3:6, 2] = 0
    availability[2] = 0
    args = x, mask, ids, origins, availability
    speed_args = x, mask, ids, times, availability
    ha = HistoricalAverage.load()
    reference = ha.predict(times, ids)
    check(ha.min_count == 1 and ha.table.shape == (2016,207) and np.isfinite(ha.table).all(),
          "Historical fallback table")
    series = SyntheticSeries()
    series.config, series.starts, series.sensor_ids = WindowConfig(), range(1), ids
    series.times = origins[0]+np.arange(-11,7)*np.timedelta64(5,"m")
    series.mph = np.vstack((x[0], np.full((6,207), np.nan)))
    series.mask = np.vstack((mask[0], np.zeros((6,207), dtype=np.uint8)))
    tree = XGBoostForecast.load()
    for result in (tree.predict(series), persistence(series, ha)):
        check(result.shape == (1,6,207) and np.isfinite(result).all(), "Speed baseline")
    gru = GRUForecast.load()
    original = AttentionForecast.load()
    dropout = AttentionForecast.load(path=MODELS/"gru_attention_dropout.pt")
    for model in (AttentionForecast(gru.model, gru.scaler, ha), original, dropout):
        mph, used = model.predict(*speed_args, return_fallback=True)
        check(mph.shape == (3,6,207) and np.isfinite(mph).all(), "Neural speed output")
        check(used.tolist() == [False, False, True], "Fallback flags")
        np.testing.assert_array_equal(mph[2], reference[2])
    severity = predict_severity(mph, ids, flow, times)
    check(severity.valid.all() and severity.labels.shape == mph.shape, "Severity invalid")
    edges = np.array([.75, .7499, .50, .4999])
    np.testing.assert_array_equal(classify_ratios(edges, np.ones(4, bool), flow.config), [0,1,1,2])
    boundary = np.tile(flow.mph,(1,6,1))
    boundary[0,:,0] *= [.8,.6,.4,-1,np.nan,np.inf]
    check(predict_severity(boundary, ids, flow).labels[0,:,0].tolist() == [0,1,2,2,-1,-1],
          "Severity classification")
    duration_control = DurationModel.load()
    old_duration = duration_control.predict(*args, forecast=original)
    check(len(old_duration) == 3*3*207 and old_duration.point_valid.any(), "Duration control")
    onset = OnsetModel.load()
    np.testing.assert_array_equal(onset.flow.sensor_ids, ids)
    np.testing.assert_array_equal(onset.flow.mph, flow.mph)
    check(onset.flow.config == flow.config and onset.table.shape == (207,2,24), "Onset references")
    old = EarlyWarning.load(model=onset).predict(*args)
    check(old.threshold.eq(.120).all() and old.prediction_valid.any(), "Control warning")
    for booster, count in ((tree.model, len(m['speed_features'])),
                           (duration_control.regressor, 52), (onset.classifier, 52)):
        check(booster.n_features_in_ == count, "Tree feature width")
    print("PASS Historical Average, persistence, three XGBoost models, GRU, both attention models and controls")

    probability = CoverageProbability.load()
    duration = CoverageDuration.load()
    warning = CoverageWarning.load()
    p, d, w = [obj.predict(*args) for obj in (probability, duration, warning)]
    for key, frame in (("probability",p), ("duration",d), ("warning",w)):
        check(list(frame.columns) == m["schemas"][key], key+" schema")
        np.testing.assert_array_equal(frame.sensor_id, np.tile(ids, 3))
        np.testing.assert_array_equal(frame.origin, np.repeat(origins,207))
        check(not frame.prediction_valid.iloc[414:].any(), key+" outage")
    for frame in (p, w):
        check(frame.horizon_minutes.eq(30).all(), "Horizon")
        for field in ("current_high_probability","conditional_onset_probability","joint_onset_probability"):
            check(frame[field].dropna().between(0,1).all() and frame[field].iloc[414:].isna().all(),
                  field+" bounds/outage")
        hidden = frame.availability.eq("hidden") & frame.prediction_valid
        np.testing.assert_allclose(frame.joint_onset_probability[hidden],
            (1-frame.current_high_probability[hidden])*frame.conditional_onset_probability[hidden])
    calibrated, raw, *_ = probability.estimate(*args)
    for result, values in ((p, calibrated), (w, raw)):
        for name, expected in zip(("current_high_probability", "conditional_onset_probability",
                                   "joint_onset_probability"), values):
            np.testing.assert_allclose(result[name], expected.ravel(), equal_nan=True)
    check(w.variant.eq("raw").all() and w.warning_status.iloc[2] == "already_severe" and
          w.warning_status.iloc[414:].eq("insufficient_data").all(), "Warning status")
    for source, col in (("joint","joint_onset_probability"), ("conditional","conditional_onset_probability")):
        rows = w[w.source == source]
        check(len(rows)>0 and rows.threshold.eq(.119).all(), "Cutoff or warning source")
        np.testing.assert_array_equal(rows.warning_score, rows[col])
        np.testing.assert_array_equal(rows.warning_status.eq("early_warning"), rows[col]>=.119)
    z = np.array([[.11899, .119]])
    check(PolicyState().apply(z, np.full_like(z,.119), np.zeros_like(z), np.ones_like(z,bool),
          origins[:1],"threshold").tolist()==[[0,1]], "Inclusive threshold")
    minutes = d[d.prediction_valid].conditional_minutes
    check(d.prediction_valid.iloc[:3].tolist()==[False,True,True] and d.prediction_valid.iloc[210]
          and np.isfinite(minutes).all() and minutes.ge(5).all()
          and d.congestion_probability.dropna().between(0,1).all(), "Duration semantics")
    check(d.conditional_recovery.notna().equals(d.prediction_valid), "Recovery validity")
    perturbed = x.copy()
    perturbed[(mask==0)|(availability==0)] = 777.
    np.testing.assert_array_equal(mph, dropout.predict(perturbed, *speed_args[1:]))
    for obj, baseline in ((probability,p),(duration,d),(warning,w)):
        check(obj.predict(perturbed, *args[1:]).equals(baseline), "Hidden input perturbation changed results")
    print("PASS synthetic CPU inference: full, partial/time-varying, complete outage, hidden perturbation")
    print("PASS mph (3,6,207), severity, 621 rows per head, calibrated reporting, raw shared >=0.119")


def main():
    sys.addaudithook(data_guard)
    m = read_json(MANIFEST)
    audit(m)
    flow = configuration(m)
    inference(m, flow)
    print("PASS freeze verification. No dataset loader, training or evaluation invoked.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"FAIL {type(exc).__name__}: {exc}") from exc
