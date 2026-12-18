import numpy as np
import pytest
import torch

from src.forecasting.gru_attention_model import AttentionConfig, AttentionForecast, AttentionGRU
from src.forecasting.scaler import SensorScaler
from src.forecasting.train_gru import masked_loss, save_checkpoint
from src.forecasting.train_gru_attention_dropout import CHECKPOINT, CONTROL, LEVELS, apply_mask, sample_masks
from src.forecasting.evaluate_severity import load_masks
from src.forecasting.sequences import ForecastSequences


def test_seed_and_proportions():
    levels, mask = sample_masks(np.random.default_rng(42), 4096, 207)
    repeat = sample_masks(np.random.default_rng(42), 4096, 207)
    np.testing.assert_array_equal(levels, repeat[0])
    np.testing.assert_array_equal(mask, repeat[1])
    for level, expected in zip(LEVELS, [0, 52, 104, 155]):
        subset = mask[levels == level]
        assert .22 < len(subset)/len(mask) < .28
        assert ((~subset).sum(axis=1) == expected).all()
        if level:
            assert subset.any(axis=0).all() and (~subset).any(axis=0).all()


def test_whole_window_dropout_and_supervision():
    x = torch.ones(2, 12, 4, 2)
    x[0, 4, 1, 1] = 0
    y = torch.ones(2, 6, 4)
    valid = torch.ones_like(y, dtype=torch.bool)
    valid[0, 1, 1] = False
    clock = torch.randn(2, 6, 4)
    keep = np.array([[0, 1, 1, 1], [1, 1, 0, 1]])
    masked, dates, target, mask = apply_mask((x, clock, y, valid), keep)
    assert not masked[0, :, 0].any() and not masked[1, :, 2].any()
    assert not masked[0, 4, 1].any() and masked[0, 3, 1].all()
    assert mask is valid and target is y and dates is clock
    assert valid.sum() == 47 and mask[0, :, 0].all()
    perturbed = x.clone()
    perturbed[..., 0][masked[..., 1] == 0] = 10000
    altered = apply_mask((perturbed, clock, y, valid), keep)[0]
    torch.testing.assert_close(masked, altered)
    model = AttentionGRU(4)
    output = model(masked, dates)
    output.retain_grad()
    masked_loss(output, y, mask).backward()
    assert output.grad[0, :, 0].abs().sum() > 0 and output.grad[0, 1, 1] == 0
    assert torch.isfinite(output).all()


class ConstantFallback:
    def predict(self, times, ids):
        return np.full((*times.shape, len(ids)), 47.)


def test_external_visibility_checkpoint_and_fallback(tmp_path):
    torch.manual_seed(42)
    ids = np.array(["a", "b", "c", "d"])
    scaler = SensorScaler(ids, np.full(4, 50.), np.ones(4))
    arch = AttentionConfig()
    forecast = AttentionForecast(AttentionGRU(4, arch), scaler, ConstantFallback())
    checkpoint = tmp_path/"experiment.pt"
    save_checkpoint(forecast.model, scaler, arch, 1, checkpoint)
    restored = AttentionForecast.load(checkpoint, fallback=ConstantFallback())
    x = np.full((3, 12, 4), 42.)
    mask = np.ones_like(x)
    mask[1, 4, 1] = 0
    available = np.ones_like(mask)
    available[0] = 0
    available[1, :, 0] = 0
    available[2, 4:10, 3] = 0
    times = np.datetime64("2020-01-01") + np.arange(18).reshape(3, 6)*np.timedelta64(5, "m")
    args = mask, ids, times, available
    expected, used = forecast.predict(x, *args, return_fallback=True)
    assert used.tolist() == [True, False, False]
    assert (expected[0] == 47).all() and np.isfinite(expected).all()
    x[(mask == 0) | (available == 0)] = 1000
    np.testing.assert_allclose(restored.predict(x, *args), expected)
    fixed = np.array([1, 0, 1, 0])
    np.testing.assert_allclose(restored.predict(x, mask, ids, times, fixed),
                               restored.predict(x, mask, ids, times, np.broadcast_to(fixed, x.shape)))
    with pytest.raises(ValueError):
        restored.predict(x, mask, ids[::-1], times, fixed)


@pytest.mark.skipif(not CHECKPOINT.exists(), reason="Requires completed dropout training")
@pytest.mark.parametrize("path", [CONTROL, CHECKPOINT])
def test_real_checkpoint_validation(path):
    forecast = AttentionForecast.load(path=path, device="cpu")
    data = ForecastSequences("validation", forecast.scaler)
    indices = (0, 420, 2150)
    batch = [data[i] for i in indices]
    x = np.stack([data.mph[i:i+12] for i in indices])
    mask = np.stack([window.input_mask for window in batch])
    times = np.stack([window.target_times for window in batch])
    available = load_masks(data.sensor_ids)
    args = mask, data.sensor_ids, times
    pred = forecast.predict(x, *args, available[50])
    assert pred.shape == (3, 6, 207) and np.isfinite(pred).all()
    x[:, :, ~available[50]] += 500
    np.testing.assert_array_equal(forecast.predict(x, *args, available[50]), pred)
    np.testing.assert_array_equal(forecast.predict(x, *args, available[100]),
                                  forecast.fallback.predict(times))
