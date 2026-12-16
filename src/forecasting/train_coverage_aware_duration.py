"""Train duration candidates within disjoint chronological blocks."""
import json
from copy import deepcopy
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import torch
from torch.nn import functional as F

from .congestion_duration import DELTA, GRID, target_counts
from .coverage_aware_duration import CHECKPOINT, OUTPUT, CoverageDuration, duration_point, network
from .evaluate_gru_attention import fixed_masks
from .preprocess import load_split
from .severe_probability import BLOCKS, RANDOM_SEED
from .targets import MEDIUM, remaining_duration, severity_labels
from .train_gru_attention_dropout import sample_masks


def duration_block(name, flow):
    split, start, end = BLOCKS[name]
    data, mask = (frame.iloc[start:end] for frame in load_split(split))
    if not np.array_equal(data.columns, flow.sensor_ids):
        raise ValueError("Sensor order mismatch")
    states = severity_labels(data.values, mask.values, flow)
    minutes, censored = remaining_duration(states, DELTA)
    t = np.arange(GRID.history-1, len(data)-GRID.horizon)
    counts = target_counts(states[t], minutes[t], censored[t])
    report = dict(block=name, start=str(data.index[0]), end=str(data.index[-1]),
                  first_origin=str(data.index[t[0]]), last_origin=str(data.index[t[-1]]),
                  windows=len(t), **counts)
    return data, mask, t, states, minutes[t], censored[t], report


def dev_masks(n, sensors, seed):
    panel = np.stack([available for pct, available in fixed_masks(sensors, seed) if pct < 100])
    return panel[np.arange(n) % len(panel)]


def dataset(model, name):
    data, mask, t, states, minutes, censored, report = duration_block(name, model.flow)
    rng = np.random.default_rng(RANDOM_SEED)
    origin = states[t]
    if name == "fit":
        levels, available = sample_masks(rng, len(t), len(data.columns))
        report["scenario_counts"] = np.bincount(levels//25, minlength=4).tolist()
        complete = np.isfinite(minutes)
        # Offline reference conditional on activity, pooled across active severity.
        mean = (np.nansum(minutes, axis=0, dtype=float)+50*np.nanmean(minutes, dtype=float))/(complete.sum(0)+50)
        np.savez(CHECKPOINT.with_suffix(".npz"), ids=model.flow.sensor_ids, mean=mean)
    else:
        available = dev_masks(len(t), data.columns, {"selection": 403, "calibration": 404}[name])
    state_keep = (origin >= 0) & ~available
    if name == "fit":
        state_keep &= rng.random(state_keep.shape) < .35
    duration_keep = np.isfinite(minutes) | censored
    if name == "calibration":
        duration_keep[:] = False
    elapsed = (len(data)-1-t[:, None])*DELTA
    duration = np.where(censored, elapsed, minutes)
    buffers = {key: [] for key in ("state_x", "state", "x", "duration", "censored")}
    for i in range(0, len(t), 32):
        sl = slice(i, i+32)
        past = t[sl, None]+np.arange(1-GRID.history, 1)
        features, _, _, live, _, _ = model.extractor.features(
            data.values[past], mask.values[past], data.columns, data.index[t[sl]],
            np.broadcast_to(available[sl, None, :], data.values[past].shape))
        a, b = state_keep[sl] & live, duration_keep[sl] & live
        buffers["state_x"].append(features[a])
        buffers["state"].append((origin[sl][a] >= MEDIUM).astype(np.float32))
        buffers["x"].append(features[b])
        buffers["duration"].append(duration[sl][b].astype(np.float32))
        buffers["censored"].append(censored[sl][b])
    arrays = {k: torch.as_tensor(np.concatenate(v), device=model.device) for k,v in buffers.items()}
    report.update(state_rows=len(arrays["state"]), active_state_rows=int(arrays["state"].sum()),
                  duration_rows=len(arrays["duration"]), censored_rows=int(arrays["censored"].sum()))
    print(report, flush=True)
    return arrays, report


def regression_loss(output, minutes, censored, kind):
    if kind == "lognormal":
        sigma = .05 + F.softplus(output[:, 1])
        z = (torch.log(minutes/60)-output[:, 0])/sigma
        observed = .5*z.square()+sigma.log()
        survival = .5*torch.erfc(z/np.sqrt(2))
        return torch.where(censored, -survival.clamp_min(1e-12).log(), observed).mean()
    if censored.any():
        raise ValueError("Point losses require completed cases")
    estimate = duration_point(output, kind)/60
    if kind == "mae":
        return F.l1_loss(estimate, minutes/60)
    return F.smooth_l1_loss(estimate, minutes/60, beta=.5)


def fit(kind, train, selection, history, device):
    torch.manual_seed(RANDOM_SEED)
    state = kind == "state"
    net = network(2 if kind == "lognormal" else 1).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=.002)
    xkey, ykey = ("state_x", "state") if state else ("x", "duration")
    x, y = train[xkey], train[ykey]
    rows = torch.arange(len(y), device=device)
    if kind in ("mae", "smooth"):
        rows = rows[~train["censored"]]
    vx, vy = selection[xkey], selection[ykey]
    if not state:
        keep = ~selection["censored"]
        vx, vy = vx[keep], vy[keep]
    best = np.inf
    for epoch in range(1, 13):
        net.train()
        total = 0.
        for idx in rows[torch.randperm(len(rows), device=device)].split(4096):
            optimizer.zero_grad(set_to_none=True)
            out = net(x[idx])
            if state:
                loss = F.binary_cross_entropy_with_logits(out[:, 0], y[idx])
            else:
                loss = regression_loss(out, y[idx], train["censored"][idx], kind)
            loss.backward()
            optimizer.step()
            total += loss.item()*len(idx)
        net.eval()
        with torch.no_grad():
            output = net(vx)
            if state:
                score = F.binary_cross_entropy_with_logits(output[:, 0], vy).item()
            else:
                score = F.l1_loss(duration_point(output, kind), vy).item()
        history.append(dict(kind=kind, epoch=epoch, train=total/len(rows), selection=score))
        if score < best:
            best, winner, weights = score, epoch, deepcopy(net.state_dict())
    net.load_state_dict(weights)
    print(kind, winner, best, flush=True)
    return net, dict(epoch=winner, score=best, rows=len(rows))


def main():
    start = perf_counter()
    torch.manual_seed(RANDOM_SEED)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    model = CoverageDuration(device)
    train, a = dataset(model, "fit")
    selection, b = dataset(model, "selection")
    history, candidates = [], {}
    model.state_head, candidates["state"] = fit("state", train, selection, history, device)
    best = np.inf
    for kind in ("mae", "smooth", "lognormal"):
        net, candidates[kind] = fit(kind, train, selection, history, device)
        if candidates[kind]["score"] < best:
            best, model.loss, model.duration_head = candidates[kind]["score"], kind, net
    del train, selection
    calibration, c = dataset(model, "calibration")
    with torch.no_grad():
        z = model.state_head(calibration["state_x"]).cpu().numpy().astype(float)
    lr = LogisticRegression(max_iter=500).fit(z, calibration["state"].cpu().numpy())
    model.calibration = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    model.save()
    report = dict(blocks=[a,b,c], candidates=candidates, winner=model.loss, seed=RANDOM_SEED,
                  architecture=[110,96,48], lr=.002, optimizer="Adam", batch=4096, epochs=12,
                  state_calibration=model.calibration, device=device, torch=str(torch.__version__),
                  elapsed_seconds=perf_counter()-start)
    pd.DataFrame(history).to_csv(OUTPUT/"training_history.csv", index=False)
    for path in (CHECKPOINT.with_suffix(".json"), OUTPUT/"training.json"):
        path.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(model.loss, report["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    main()
