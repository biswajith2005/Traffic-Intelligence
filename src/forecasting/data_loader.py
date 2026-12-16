"""Read the original DCRNN fixed-format HDF5 without changing it."""
from pathlib import Path

import numpy as np
import pandas as pd
import tables

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "metr_la"


def load_metr_la(directory=DATA):
    directory = Path(directory)
    with tables.open_file(directory / "metr-la.h5", mode="r") as file:
        group = file.root.df
        labels = group.axis0.read()
        if not np.array_equal(labels, group.block0_items.read()):
            raise ValueError("Speed columns disagree with the HDF5 sensor axis")
        sensors = pd.Index(np.char.decode(labels, "utf-8"), name="sensor_id")
        times = pd.to_datetime(group.axis1.read(), unit="ns").rename("timestamp")
        speeds = group.block0_values.read()

    metadata = pd.read_csv(directory / "graph_sensor_locations.csv", dtype={"sensor_id": str})
    if speeds.shape != (34272, 207) or speeds.shape != (len(times), len(sensors)):
        raise ValueError("Unexpected METR-LA dimensions")
    if not sensors.is_unique or not sensors.equals(pd.Index(metadata.sensor_id)):
        raise ValueError("Sensor IDs or ordering disagree with metadata")
    if not np.array_equal(metadata["index"], np.arange(len(sensors))):
        raise ValueError("Incorrect metadata indices")
    if not (metadata.latitude.between(-90, 90).all() and metadata.longitude.between(-180, 180).all()):
        raise ValueError("Invalid sensor coordinates")
    expected = pd.date_range("2012-03-01", periods=34272, freq="5min", unit="ns")
    if not times.equals(expected):
        raise ValueError("Unexpected timestamps or gaps in the five-minute grid")
    return pd.DataFrame(speeds, index=times, columns=sensors)
