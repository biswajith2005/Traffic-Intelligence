import numpy as np
import pandas as pd
import pytest

from src.forecasting.data_loader import DATA, load_metr_la
from src.forecasting.preprocess import load_split, prepare, save_splits


@pytest.fixture(scope="module")
def raw():
    return load_metr_la()


@pytest.fixture
def sample():
    return pd.DataFrame({
        "52": [0, np.nan, 11, 0, -1, 99, 0, np.inf, 0, 3],
        "03": [7, 0, 0, 0, 0, -np.inf, 0, 0, 5, 0]},
        index=pd.date_range("2020-01-01", periods=10, freq="5min", name="timestamp")
    ).rename_axis(columns="sensor_id")


def combined(frame):
    _, inputs, masks = zip(*prepare(frame))
    return pd.concat(inputs), pd.concat(masks)


def test_source(raw):
    assert raw.shape == (34272, 207)
    expected = pd.date_range("2012-03-01", "2012-06-27 23:55", freq="5min", unit="ns")
    assert raw.index.equals(expected)
    meta = pd.read_csv(DATA / "graph_sensor_locations.csv", dtype={"sensor_id": str})
    assert list(raw.columns) == list(meta.sensor_id)
    assert raw.columns.is_unique


def test_mask_and_carry_across_both_boundaries(sample):
    inputs, masks = combined(sample)
    assert masks["52"].tolist() == [0, 0, 1, 0, 0, 1, 0, 0, 0, 1]
    assert masks["03"].tolist() == [1, 0, 0, 0, 0, 0, 0, 0, 1, 0]
    assert inputs["52"].tolist() == [0, 0, 11, 11, 11, 99, 99, 99, 99, 3]
    assert inputs["03"].tolist() == [7]*8 + [5, 5]
    assert np.isfinite(inputs).all().all()


@pytest.mark.parametrize("cut", range(1, 10))
def test_future_cannot_change_prefix(sample, cut):
    changed = sample.copy()
    changed.iloc[cut:] = 44
    for original, modified in zip(combined(sample), combined(changed)):
        pd.testing.assert_frame_equal(original.iloc[:cut], modified.iloc[:cut])


def test_reject_out_of_order(sample):
    with pytest.raises(ValueError, match="chronological"):
        list(prepare(sample.iloc[::-1]))


def test_saved_splits(raw, tmp_path):
    save_splits(raw, tmp_path)
    start = 0
    for name, size in [("train", 23990), ("validation", 3428), ("test", 6854)]:
        inputs, mask = load_split(name, tmp_path)
        source = raw.iloc[start:start + size]
        assert inputs.shape == mask.shape == (size, 207)
        for frame in (inputs, mask):
            assert frame.columns.equals(raw.columns)
            assert frame.index.equals(source.index)
        assert inputs.index[0] == source.index[0]
        if start:
            assert inputs.index[0] > raw.index[start - 1]
        valid = np.isfinite(source.to_numpy()) & (source.to_numpy() > 0)
        assert mask.to_numpy().dtype == np.uint8
        np.testing.assert_array_equal(mask.to_numpy(), valid)
        assert np.isfinite(inputs.to_numpy()).all()
        np.testing.assert_array_equal(inputs.to_numpy()[valid], source.to_numpy()[valid])
        start += size
    assert start == len(raw)
