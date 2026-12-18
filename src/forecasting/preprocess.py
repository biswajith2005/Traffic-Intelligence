"""Causal input preparation. Run with python -m src.forecasting.preprocess."""
from pathlib import Path

import numpy as np
import pandas as pd

from .data_loader import DATA, load_metr_la

PROCESSED = DATA / "processed"


def observation_mask(raw):
    return (np.isfinite(raw) & (raw > 0)).astype("uint8")


def split_rows(size):
    train = round(size * 0.7)
    test = round(size * 0.2)
    return {"train": slice(0, train), "validation": slice(train, size - test),
            "test": slice(size - test, size)}


def prepare(raw):
    if not raw.index.is_monotonic_increasing or not raw.index.is_unique:
        raise ValueError("Expected unique chronological rows")
    previous = None
    for name, rows in split_rows(len(raw)).items():
        part = raw.iloc[rows]
        if part.empty:
            raise ValueError("Each split needs at least one timestamp")
        mask = observation_mask(part)
        inputs = part.where(mask.eq(1)).ffill()
        # Only the last available state crosses a chronological boundary.
        if previous is not None:
            inputs = inputs.fillna(previous)
        inputs = inputs.fillna(0.0)
        previous = inputs.iloc[-1]
        yield name, inputs, mask


def load_split(name, directory=PROCESSED):
    with np.load(Path(directory) / f"{name}.npz", allow_pickle=False) as arrays:
        times = pd.DatetimeIndex(arrays["timestamps"], name="timestamp")
        ids = pd.Index(arrays["sensor_ids"], name="sensor_id")
        return tuple(pd.DataFrame(arrays[key], index=times, columns=ids)
                     for key in ("inputs", "mask"))


def save_splits(raw, directory=PROCESSED):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, inputs, mask in prepare(raw):
        np.savez_compressed(directory / f"{name}.npz", inputs=inputs.to_numpy(),
                            mask=mask.to_numpy(), timestamps=inputs.index.to_numpy(),
                            sensor_ids=np.asarray(inputs.columns, dtype=str))
        print(name, inputs.shape, inputs.index[0], inputs.index[-1],
              "masked", int((mask == 0).to_numpy().sum()),
              "cold starts", int((inputs == 0).to_numpy().sum()))


if __name__ == "__main__":
    save_splits(load_metr_la())
