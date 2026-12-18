"""Train on METR-LA train windows. Select checkpoints by validation loss."""
import argparse
import json
import random
import sys
import time
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch

from .config import RANDOM_SEED
from .gru_model import Architecture, CHECKPOINT, OUTPUT, WINDOW, SensorGRU, WindowDataset
from .scaler import SensorScaler
from .sequences import ForecastSequences


def masked_loss(prediction, target, valid):
    difference = torch.where(valid.bool(), prediction - target, 0.)
    return difference.abs().sum() / valid.sum().clamp_min(1)


def save_checkpoint(model, scaler, architecture, epoch, path=CHECKPOINT):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(weights=model.state_dict(), architecture=asdict(architecture), epoch=epoch,
                    ids=scaler.sensor_ids.tolist(), mean=scaler.mean.tolist(),
                    scale=scaler.scale.tolist()), path)


def run_epoch(model, loader, optimizer=None, clip=1., limit=None):
    model.train(optimizer is not None)
    weighted, count, windows = 0., 0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for i, (history, clock, target, mask) in enumerate(loader):
            if limit is not None and i >= limit:
                break
            windows += len(history)
            n = int(mask.sum())
            if not n:
                continue
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            loss = masked_loss(model(history, clock), target, mask)
            if optimizer is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
                optimizer.step()
            weighted += loss.item() * n
            count += n
    if count == 0:
        raise ValueError("No valid targets in epoch")
    return weighted/count, count, windows


def memory(device):
    stats = {}
    if sys.platform == "win32":
        import ctypes as c
        counters = (c.c_size_t * 12)()
        if c.windll.psapi.GetProcessMemoryInfo(c.c_void_p(-1), c.byref(counters), c.sizeof(counters)):
            stats["peak_working_set_mib"] = counters[8 // c.sizeof(c.c_size_t)] / 2**20
    if device == "cuda":
        stats.update(peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                     peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    return stats


def train(model_class, architecture, checkpoint, output, max_epochs=None, cpu_threads=4):
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epochs", type=int, default=max_epochs or 20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--clip", type=float, default=1.)
    args = parser.parse_args()
    if args.epochs < 1 or (max_epochs and args.epochs > max_epochs):
        parser.error("Epoch count outside the training budget")
    started = time.perf_counter()
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    torch.set_num_threads(cpu_threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scaler = SensorScaler.load()
    train = WindowDataset(ForecastSequences("train", scaler), device).loader(args.batch_size, True)
    val = WindowDataset(ForecastSequences("validation", scaler), device).loader(args.batch_size)
    model = model_class(len(scaler.sensor_ids), architecture).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    report = dict(**vars(args), cpu_threads=cpu_threads, device=device, torch=str(torch.__version__), seed=RANDOM_SEED,
                  hardware=torch.cuda.get_device_name() if device == "cuda" else "CPU",
                  architecture=asdict(architecture), window=asdict(WINDOW), optimizer="Adam",
                  loss="masked standardized MAE", workers=0, sensors=len(scaler.sensor_ids),
                  parameters=sum(p.numel() for p in model.parameters()))
    output.mkdir(parents=True, exist_ok=True)
    best, best_epoch, history = float("inf"), 0, []
    for epoch in range(1, (1 if args.smoke else args.epochs)+1):
        start = time.perf_counter()
        loss, count, seen = run_epoch(model, train, optimizer, args.clip, 12 if args.smoke else None)
        train_time = time.perf_counter() - start
        score, valid, checked = run_epoch(model, val, limit=3 if args.smoke else None)
        record = dict(epoch=epoch, train_loss=loss, validation_loss=score, train_windows=seen,
                      validation_windows=checked, train_targets=count, validation_targets=valid,
                      train_seconds=train_time, epoch_seconds=time.perf_counter()-start)
        history.append(record)
        print(record, flush=True)
        if score < best:
            best, best_epoch = score, epoch
            if not args.smoke:
                save_checkpoint(model, scaler, architecture, epoch, checkpoint)
        if not args.smoke:
            pd.DataFrame(history).to_csv(output / "training_history.csv", index=False)
        if epoch - best_epoch >= args.patience:
            break
    report.update(**memory(device), elapsed_seconds=time.perf_counter()-started,
                  best_epoch=best_epoch, best_loss=best, last=history[-1])
    filename = "smoke.json" if args.smoke else "training_report.json"
    content = json.dumps(report, indent=2)
    (output / filename).write_text(content, encoding="utf8")
    if not args.smoke:
        checkpoint.with_suffix(".json").write_text(content, encoding="utf8")
    print(report)


def main():
    train(SensorGRU, Architecture(), CHECKPOINT, OUTPUT)


if __name__ == "__main__":
    main()
