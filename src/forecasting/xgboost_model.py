"""Shared direct multi-horizon speed regression."""
import json
import time
from pathlib import Path

import numpy as np
import xgboost as xgb

from .config import RANDOM_SEED
from .data_loader import ROOT
from .features import FEATURES, FeatureBuilder
from .preprocess import PROCESSED
from .scaler import SensorScaler
from .sequences import ForecastSequences

MODEL_DIR = ROOT / "models" / "forecasting"
DEFAULTS = dict(objective="reg:squarederror", tree_method="hist", device="cpu",
                random_state=RANDOM_SEED, n_jobs=4, n_estimators=120, max_depth=8,
                learning_rate=0.08, min_child_weight=10, max_bin=128,
                subsample=0.9, colsample_bytree=1.0, reg_lambda=1.0, reg_alpha=0.0)


def sample_training(data, per_group, seed=RANDOM_SEED):
    if per_group < 1:
        raise ValueError("Expected a positive sample budget")
    rng = np.random.default_rng(seed)
    origins = np.asarray(data.starts) + data.config.history - 1
    eligible = 0
    groups = []
    for step in range(data.config.horizon):
        valid = data.mask[origins + step + 1].T.copy()
        for sensor, observed in enumerate(valid):
            candidates = np.flatnonzero(observed)
            eligible += len(candidates)
            if len(candidates):
                chosen = rng.choice(candidates, min(per_group, len(candidates)), replace=False)
                groups.append(np.column_stack((chosen, np.full_like(chosen, step),
                                               np.full_like(chosen, sensor))))
    if not groups:
        raise ValueError("No observed training targets")
    return np.concatenate(groups), eligible


class XGBoostForecast:
    def __init__(self, per_group=512, **parameters):
        self.per_group = per_group
        self.params = {**DEFAULTS, **parameters}
        self.model = xgb.XGBRegressor(**self.params)

    def fit(self, directory=PROCESSED, availability=None):
        start = time.perf_counter()
        data = ForecastSequences("train", SensorScaler.load(Path(directory) / "sequences" / "scaler.npz"),
                                 directory=directory)
        self.sensor_ids = data.sensor_ids
        builder = FeatureBuilder(data, availability)
        indices, eligible = sample_training(data, self.per_group, self.params["random_state"])
        windows, steps, sensors = indices.T
        targets = builder.origins[windows] + steps + 1
        y = data.mph[targets, sensors].astype(np.float32)
        x = np.empty((len(y), len(FEATURES)), dtype=np.float32)
        for first in range(0, len(y), 32768):
            batch = slice(first, first + 32768)
            x[batch] = builder.rows(windows[batch], steps[batch], sensors[batch])
        fit_start = time.perf_counter()
        self.model.fit(x, y)
        end = time.perf_counter()
        self.report = dict(version=xgb.__version__, parameters=self.params, per_group=self.per_group,
                           eligible=eligible, sampled=len(y), features=len(FEATURES),
                           matrix_mib=x.nbytes / 2**20, full_matrix_gib=len(data)*data.config.horizon*
                           len(self.sensor_ids)*len(FEATURES)*4 / 2**30,
                           fit_seconds=end-fit_start, training_seconds=end-start,
                           sensors=int(np.unique(sensors).size),
                           days=int(np.unique(data.times[targets].astype("datetime64[D]")).size),
                           target_mph_bins_0_30_50_inf=np.histogram(y, [0, 30, 50, np.inf])[0].tolist())
        return self

    def predict_batches(self, data, availability=None, batch_size=32):
        if batch_size < 1 or not np.array_equal(data.sensor_ids, self.sensor_ids):
            raise ValueError("Check batch size and training sensor order")
        builder = FeatureBuilder(data, availability)
        for first in range(0, len(data), batch_size):
            shape = (min(batch_size, len(data)-first), data.config.horizon, len(self.sensor_ids))
            windows, steps, sensors = np.indices(shape).reshape(3, -1)
            x = builder.rows(windows + first, steps, sensors)
            yield first, self.model.predict(x).reshape(shape)

    def predict(self, data, availability=None, batch_size=32):
        result = np.empty((len(data), data.config.horizon, len(self.sensor_ids)), dtype=np.float32)
        for first, batch in self.predict_batches(data, availability, batch_size):
            result[first:first + len(batch)] = batch
        return result

    def save(self, directory=MODEL_DIR):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save_model(directory / "xgboost.ubj")
        metadata = dict(report=self.report, sensor_ids=self.sensor_ids.tolist(), features=FEATURES,
                        booster_config=json.loads(self.model.get_booster().save_config()))
        (directory / "xgboost.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")

    @classmethod
    def load(cls, directory=MODEL_DIR):
        folder = Path(directory)
        meta = json.loads((folder / "xgboost.json").read_text(encoding="utf8"))
        if meta["features"] != FEATURES:
            raise ValueError("Incompatible feature schema")
        report = meta["report"]
        obj = cls(report["per_group"], **report["parameters"])
        obj.model.load_model(folder / "xgboost.ubj")
        obj.sensor_ids = np.asarray(meta["sensor_ids"])
        obj.report = report
        return obj


def main():
    import sys
    model = XGBoostForecast().fit()
    if sys.platform == "win32":
        import ctypes as c
        # PROCESS_MEMORY_COUNTERS starts with two DWORDs followed by PeakWorkingSetSize.
        counters = (c.c_size_t * 12)()
        if c.windll.psapi.GetProcessMemoryInfo(c.c_void_p(-1), c.byref(counters), c.sizeof(counters)):
            model.report["training_peak_working_set_mib"] = counters[8 // c.sizeof(c.c_size_t)] / 2**20
    model.save()
    print(model.report)


if __name__ == "__main__":
    main()
