import numpy as np
import pandas as pd
import pytest
import torch

from src.forecasting.evaluate_gru_attention import fixed_masks
from src.forecasting.gru_attention_model import AttentionConfig, AttentionForecast, AttentionGRU
from src.forecasting.gru_model import WindowDataset
from src.forecasting.historical_average import HistoricalAverage
from src.forecasting.masked_attention import MaskedAttention
from src.forecasting.preprocess import save_splits
from src.forecasting.scaler import SensorScaler
from src.forecasting.sequences import ForecastSequences
from src.forecasting.train_gru import masked_loss, save_checkpoint


@pytest.fixture
def sample(tmp_path):
    torch.manual_seed(42)
    raw = pd.DataFrame(np.random.default_rng(42).uniform(5, 65, size=(120, 4)),
                       columns=["50", "03", "23", "14"],
                       index=pd.date_range("2020-01-01", periods=120, freq="5min"))
    raw.iloc[8:13, 1] = 0
    save_splits(raw, tmp_path)
    scaler = SensorScaler.fit_training(tmp_path)
    data = ForecastSequences("train", scaler, directory=tmp_path)
    arch = AttentionConfig()
    model = AttentionGRU(4, arch)
    forecast = AttentionForecast(model, scaler, HistoricalAverage().fit(tmp_path))
    return data, forecast, arch


def test_masked_memory_and_unmasked_queries():
    torch.manual_seed(42)
    layer = MaskedAttention().eval()
    tokens = torch.randn(2, 207, 64, requires_grad=True)
    visible = torch.zeros((2, 207), dtype=torch.bool)
    visible[0, :2] = True
    output = layer(tokens, visible)
    assert output.shape == tokens.shape and torch.isfinite(output).all()
    altered = tokens.detach().clone()
    altered[0, 2] *= -100
    other = layer(altered, visible)
    torch.testing.assert_close(output[0, [0, 1, 3]], other[0, [0, 1, 3]])
    # A hidden query can receive visible information, never hidden neighbors' data.
    output[0, 3, 0].backward()
    assert tokens.grad[0, :2].abs().sum() > 0
    assert tokens.grad[0, 2].abs().sum() == 0
    assert torch.isfinite(tokens.grad).all()
    torch.testing.assert_close(output[1], layer.norm(tokens[1]))


def test_history_and_mask_isolation(sample):
    data, forecast, _ = sample
    external = np.ones_like(data.mask)
    external[:, 0] = 0
    external[7:10, 2] = 0
    ds = WindowDataset(data, availability=external)
    x, clock, y, mask = ds[[0, 1]]
    np.testing.assert_array_equal(mask[0], data[0].target_mask)
    assert not x[:, :, 0].any() and not x[0, 8:, 1].any()
    assert x[0, :8, 1, 1].all()
    original = forecast.model(x, clock)
    perturbed = x.clone()
    perturbed[..., 0][x[..., 1] == 0] = 777
    torch.testing.assert_close(original, forecast.model(perturbed, clock))
    data.values = data.values.copy()
    data.values[12:] += 100
    changed = WindowDataset(data, availability=external)[[0]]
    assert torch.equal(changed[0][0], x[0]) and torch.equal(changed[1][0], clock[0])
    assert not torch.equal(changed[2][0], y[0])
    forecast.model.train()
    x[1] = 0
    prediction = forecast.model(x, clock)
    assert prediction.shape == (2, 6, 4) and torch.isfinite(prediction).all()
    masked_loss(prediction, y, mask).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in forecast.model.parameters())


def test_mixed_fallback_reload_and_timestamps(sample, tmp_path):
    data, forecast, arch = sample
    rows = np.arange(3)[:, None] + np.arange(12)
    history = data.mph[rows]
    mask = data.mask[rows].copy()
    mask[2] = 0
    times = np.stack([data[i].target_times for i in range(3)])
    availability = np.ones_like(mask)
    availability[0] = 0
    availability[1, :, 0] = 0
    availability[1, 3:7, 2] = 0
    args = mask, data.sensor_ids, times, availability
    predictions, flags = forecast.predict(history, *args, batch_size=2, return_fallback=True)
    assert flags.tolist() == [True, False, True]
    np.testing.assert_array_equal(predictions[flags], forecast.fallback.predict(times[flags]))
    assert np.isfinite(predictions[1, :, 0]).all()
    history[(availability == 0) | (mask == 0)] = 9999
    path = tmp_path / "attention.pt"
    save_checkpoint(forecast.model, forecast.scaler, arch, 1, path)
    loaded = AttentionForecast.load(path, fallback=forecast.fallback)
    np.testing.assert_allclose(loaded.predict(history, *args), predictions, atol=1e-5)
    fixed = np.zeros(4)
    np.testing.assert_array_equal(loaded.predict(history, mask, data.sensor_ids, times, fixed),
                                  forecast.fallback.predict(times))
    with pytest.raises(ValueError, match="order"):
        loaded.predict(history, mask, data.sensor_ids[::-1], times)
    with pytest.raises(ValueError, match="timestamps"):
        loaded.predict(history, mask, data.sensor_ids, times[:, ::-1])


def test_coverage_selection():
    ids = np.arange(207)
    masks = dict(fixed_masks(ids))
    assert [int(v.sum()) for v in masks.values()] == [207, 155, 103, 52, 0]
    for pct, repeated in fixed_masks(ids):
        np.testing.assert_array_equal(masks[pct], repeated)
        if pct:
            assert np.all(repeated <= masks[pct - 25])
