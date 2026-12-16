"""Fit two small heads, select epochs, then calibrate on a later block."""
from copy import deepcopy
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression

from .coverage_aware_probability import CoverageProbability, OUTPUT, CHECKPOINT, WIDTH
from .severe_probability import block, RANDOM_SEED, GRID
from .targets import HIGH
from .train_gru_attention_dropout import sample_masks


def historical(d, t, origin, y):
    hour = d.index.hour.to_numpy()[t]
    def frequency(target):
        valid = target >= 0
        base = target[valid].mean()
        hits = np.where(valid, target, 0)
        sensor = (hits.sum(0)+50*base)/(valid.sum(0)+50)
        return np.stack([(hits[hour == h].sum(0)+50*sensor)/(valid[hour == h].sum(0)+50)
                         for h in range(24)])
    return frequency(np.where(origin < 0, -1, origin == HIGH)), frequency(y)


def dataset(model, name, seed):
    d, mask, t, origin, y, report = block(name, model.flow)
    rng = np.random.default_rng(seed)
    levels, available = sample_masks(rng, len(t), len(d.columns))
    if name == "fit":
        state, onset = historical(d, t, origin, y)
        np.savez(CHECKPOINT.with_suffix(".npz"), state=state, onset=onset, ids=model.flow.sensor_ids)
        sensors = rng.random(available.shape).argsort(axis=1)[:, :48]
    else:
        sensors = np.broadcast_to(np.arange(len(d.columns)), available.shape)
    x = np.empty((*sensors.shape, WIDTH), np.float32)
    for i in range(0, len(t), 32):
        sl = slice(i, i+32)
        past = t[sl, None]+np.arange(1-GRID.history, 1)
        features, _, _, live, _, _ = model.features(d.values[past], mask.values[past],
                d.columns, d.index[t[sl]], available[sl, None, :].repeat(GRID.history, 1))
        x[sl] = features[np.arange(len(features))[:, None], sensors[sl]]
        y[sl][~live] = -1
        origin[sl][~live] = -1
    key = np.arange(len(t))[:, None], sensors
    hidden = ~available[key]
    state_target = np.where(hidden & (origin[key] >= 0), origin[key] == HIGH, -1)
    target = y[key]
    report.update(mask_seed=seed, scenarios=np.bincount(levels//25, minlength=4).tolist(),
                  sampled=int(target.size), state_labels=int((state_target >= 0).sum()),
                  state_high=int((state_target == 1).sum()), onset_labels=int((target >= 0).sum()),
                  onset_positive=int((target == 1).sum()))
    print(report, flush=True)
    arrays = dict(x=x.reshape(-1, WIDTH), state=state_target.ravel(), onset=target.ravel(),
                  hidden=hidden.ravel())
    return {k: torch.as_tensor(v, device=model.device) for k, v in arrays.items()}, report


def fit_head(head, name, train, selection, history):
    optimizer = torch.optim.Adam(head.parameters(), lr=.002)
    rows = torch.where(train[name] >= 0)[0]
    keep = selection[name] >= 0
    vx, vy = selection["x"][keep], selection[name][keep].float()
    best = np.inf
    for epoch in range(1, 13):
        head.train()
        order = rows[torch.randperm(len(rows), device=rows.device)]
        total = 0.
        for ids in order.split(4096):
            optimizer.zero_grad(set_to_none=True)
            z = head(train["x"][ids]).flatten()
            loss = F.binary_cross_entropy_with_logits(z, train[name][ids].float())
            loss.backward()
            optimizer.step()
            total += loss.item()*len(ids)
        head.eval()
        with torch.no_grad():
            score = F.binary_cross_entropy_with_logits(head(vx).flatten(), vy).item()
        history.append(dict(head=name, epoch=epoch, train=total/len(rows), selection=score))
        if score < best:
            best, winner, weights = score, epoch, deepcopy(head.state_dict())
    head.load_state_dict(weights)
    return winner


@torch.no_grad()
def calibrate(model, data):
    reports = []
    for group in ("state", "observed", "estimated"):
        name = "state" if group == "state" else "onset"
        keep = data[name] >= 0
        if name == "onset":
            keep &= data["hidden"] == (group == "estimated")
        y = data[name][keep].cpu().numpy()
        z = model.heads[name](data["x"][keep]).cpu().numpy().astype(float)
        lr = LogisticRegression(max_iter=500).fit(z, y)
        model.calibration[group] = [float(lr.coef_[0, 0]), float(lr.intercept_[0])]
        reports.append(dict(group=group, n=len(y), positive=int(y.sum())))
    return reports


def main():
    start = perf_counter()
    torch.manual_seed(RANDOM_SEED)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.deterministic = True
    OUTPUT.mkdir(parents=True, exist_ok=True)
    model = CoverageProbability(device)
    train, a = dataset(model, "fit", 42)
    selection, b = dataset(model, "selection", 43)
    history = []
    winners = {k: fit_head(head, k, train, selection, history) for k, head in model.heads.items()}
    del train, selection
    calibration, c = dataset(model, "calibration", 44)
    groups = calibrate(model, calibration)
    model.save()
    pd.DataFrame(history).to_csv(OUTPUT/"training_history.csv", index=False)
    report = dict(seed=RANDOM_SEED, device=device, torch=str(torch.__version__), blocks=[a,b,c],
                  calibration=model.calibration, calibration_groups=groups, epochs=winners,
                  inputs=WIDTH, hidden=[48,16], activation="ReLU", batch=4096, lr=.002,
                  optimizer="Adam", loss="binary cross entropy", elapsed_seconds=perf_counter()-start)
    content = json.dumps(report, indent=2)
    for path in (CHECKPOINT.with_suffix(".json"), OUTPUT/"training.json"):
        path.write_text(content, encoding="utf8")
    print(winners, groups, report["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    main()
