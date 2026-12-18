"""Fresh Task 8 architecture, random whole-sensor outages during training."""
import argparse
from itertools import islice
from dataclasses import asdict
import json
import random
import time

import numpy as np
import pandas as pd
import torch

from .config import RANDOM_SEED
from .evaluate_severity import load_masks
from .gru_attention_model import AttentionConfig, AttentionGRU, CHECKPOINT as CONTROL, OUTPUT as TASK8
from .gru_model import WINDOW, WindowDataset
from .scaler import SensorScaler
from .sequences import ForecastSequences
from .train_gru import memory, run_epoch, save_checkpoint

CHECKPOINT = CONTROL.with_name("gru_attention_dropout.pt")
OUTPUT = TASK8.parent / "gru_attention_dropout"
LEVELS = (0, 25, 50, 75)


def sample_masks(rng, batch, sensors):
    levels = rng.choice(LEVELS, size=batch)
    counts = np.rint(levels*sensors/100).astype(int)
    order = rng.random((batch, sensors)).argsort(axis=1)
    return levels, order >= counts[:, None]


def apply_mask(batch, available):
    history, clock, target, valid = batch
    enabled = torch.as_tensor(available, device=history.device, dtype=torch.bool)
    if enabled.ndim == 1:
        enabled = enabled[None, :]
    visible = (history[..., 1] == 1) & enabled[:, None, :]
    speed = history[..., 0].masked_fill(~visible, 0.)
    return torch.stack((speed, visible), dim=-1), clock, target, valid


def batches(loader, rng=None, fixed=None, counts=None):
    for batch in loader:
        available = fixed
        if rng is not None:
            levels, available = sample_masks(rng, len(batch[0]), batch[0].shape[2])
            for pct in LEVELS:
                counts[str(pct)] += int((levels == pct).sum())
        yield apply_mask(batch, available)


def train(smoke=False):
    start = time.perf_counter()
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    rng = np.random.default_rng(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.enable_cudnn_sdp(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1 if device == "cuda" else 4)
    scaler = SensorScaler.load()
    masks = load_masks(scaler.sensor_ids)
    training = WindowDataset(ForecastSequences("train", scaler), device).loader(32, True)
    validation = WindowDataset(ForecastSequences("validation", scaler), device).loader(32)
    arch = AttentionConfig()
    model = AttentionGRU(len(scaler.sensor_ids), arch).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    report = dict(smoke=smoke, seed=RANDOM_SEED, architecture=asdict(arch), window=asdict(WINDOW),
                  device=device, hardware=torch.cuda.get_device_name() if device == "cuda" else "CPU",
                  torch=str(torch.__version__), threads=torch.get_num_threads(), optimizer="Adam",
                  lr=.001, clip=1., batch_size=32, max_epochs=12, patience=4, workers=0,
                  loss="masked standardized MAE", selection="mean pre-fallback loss across Task 8 masks",
                  hidden_percent=LEVELS, sampling="iid uniform per window, fresh locations each epoch")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    best, best_epoch, history = np.inf, 0, []
    print(device, flush=True)
    for epoch in range(1, 2 if smoke else 13):
        then = time.perf_counter()
        counts = dict.fromkeys(map(str, LEVELS), 0)
        loader = batches(training, rng=rng, counts=counts)
        loss, n, seen = run_epoch(model, islice(loader, 12) if smoke else loader, optimizer)
        trained = time.perf_counter()
        losses = {}
        for pct in LEVELS:
            val = batches(validation, fixed=masks[pct])
            score, valid, checked = run_epoch(model, val, limit=3 if smoke else None)
            losses[f"val_{pct}"] = score
        objective = float(np.mean(list(losses.values())))
        if not np.isfinite(objective):
            raise ValueError("Nonfinite validation objective")
        row = dict(epoch=epoch, train_loss=loss, validation_loss=objective, **losses,
                   train_windows=seen, train_targets=n, validation_windows=checked,
                   validation_targets=valid, train_seconds=trained-then,
                   epoch_seconds=time.perf_counter()-then,
                   **{f"windows_{k}": v for k,v in counts.items()})
        history.append(row)
        print(row, flush=True)
        if objective < best:
            best, best_epoch = objective, epoch
            if not smoke:
                save_checkpoint(model, scaler, arch, epoch, CHECKPOINT)
        if not smoke:
            pd.DataFrame(history).to_csv(OUTPUT/"training_history.csv", index=False)
        report.update(**memory(device), elapsed_seconds=time.perf_counter()-start,
                      best_epoch=best_epoch, best_loss=best, last=row)
        content = json.dumps(report, indent=2)
        (OUTPUT/("smoke.json" if smoke else "training_report.json")).write_text(content, encoding="utf8")
        if not smoke:
            CHECKPOINT.with_suffix(".json").write_text(content, encoding="utf8")
        if epoch-best_epoch >= 4:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    train(parser.parse_args().smoke)
