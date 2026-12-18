import numpy as np
import pandas as pd
import pytest
import torch

from src.forecasting.gru_model import Architecture, GRUForecast, SensorGRU, WindowDataset, channels
from src.forecasting.preprocess import save_splits
from src.forecasting.scaler import SensorScaler
from src.forecasting.sequences import ForecastSequences
from src.forecasting.train_gru import masked_loss, run_epoch, save_checkpoint


@pytest.fixture
def sample(tmp_path):
    torch.manual_seed(42)
    speeds = np.random.default_rng(42).uniform(5, 70, size=(120, 3))
    speeds[8:12, 1] = 0
    frame = pd.DataFrame(speeds, index=pd.date_range("2024-01-01", periods=120, freq="5min"),
                         columns=["52", "03", "19"])
    save_splits(frame, tmp_path)
    scaler = SensorScaler.fit_training(tmp_path)
    data = ForecastSequences("train", scaler, directory=tmp_path)
    arch = Architecture(hidden=8, layers=2)
    return data, scaler, SensorGRU(3, arch), arch


def test_masked_loss_and_empty():
    pred = torch.tensor([1., 3., 9.], requires_grad=True)
    y = torch.tensor([3., 4., float("nan")])
    loss = masked_loss(pred, y, torch.tensor([True, True, False]))
    assert loss.item() == 1.5
    loss.backward()
    assert pred.grad.tolist() == [-.5, -.5, 0.]
    assert masked_loss(pred, y, torch.zeros(3, dtype=torch.bool)).item() == 0


def test_shapes_alignment_and_gradients(sample):
    data, _, model, _ = sample
    dataset = WindowDataset(data)
    x, clock, y, valid = next(iter(dataset.loader(4)))
    assert x.shape == (4, 12, 3, 2) and clock.shape == (4, 6, 4)
    assert model.encode(x).shape == (4, 3, 8)
    np.testing.assert_array_equal(y[3], data[3].targets)
    np.testing.assert_array_equal(valid[3], data[3].target_mask)
    np.testing.assert_array_equal(x[0, 8:, 1], 0)
    assert clock[0, 0, 0].item() == pytest.approx(np.sin(np.pi/12))
    assert data[0].target_times[0] == data[0].origin + np.timedelta64(5, "m")
    pred = model(x, clock)
    assert pred.shape == (4, 6, 3)
    masked_loss(pred, y, valid).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_hidden_history_and_target_independence(sample):
    data, scaler, model, _ = sample
    forecast = GRUForecast(model, scaler)
    hidden = np.ones((12, 3))
    hidden[4:, 0] = 0
    hidden[:, 2] = 0
    history = data.mph[None, :12].copy()
    args = data.mask[None, :12], data.sensor_ids, data[0].target_times[None]
    before = forecast.predict(history, *args, hidden)
    history[0, (hidden == 0) | (data.mask[:12] == 0)] = 9999
    np.testing.assert_array_equal(before, forecast.predict(history, *args, hidden))
    absent = forecast.predict(history, *args, np.zeros(3))
    assert np.isfinite(absent).all()
    assert not channels(history, args[0], np.zeros(3)).any()
    dataset = WindowDataset(data, availability=np.zeros(3))
    np.testing.assert_array_equal(dataset[0][3], data[0].target_mask)
    prior = WindowDataset(data)[0]
    data.values = data.values.copy()
    data.values[12:] += 1000
    changed = WindowDataset(data)[0]
    assert torch.equal(prior[0], changed[0]) and torch.equal(prior[1], changed[1])
    assert not torch.equal(prior[2], changed[2])
    with pytest.raises(ValueError, match="order"):
        forecast.predict(history, args[0], data.sensor_ids[::-1], args[2])
    with pytest.raises(ValueError, match="timestamps"):
        forecast.predict(history, args[0], data.sensor_ids, args[2][:, ::-1])


def test_training_reload_and_batching(sample, tmp_path):
    data, scaler, model, arch = sample
    loader = WindowDataset(data).loader(8)
    loss, count, seen = run_epoch(model, loader, torch.optim.Adam(model.parameters()))
    assert np.isfinite(loss) and count > 0 and seen == len(data)
    path = tmp_path / "best.pt"
    save_checkpoint(model, scaler, arch, 1, path)
    restored = GRUForecast.load(path)
    rows = np.arange(5)[:, None] + np.arange(12)
    args = data.mph[rows], data.mask[rows], data.sensor_ids, data.times[rows[:, :6]+12]
    expected = GRUForecast(model, scaler).predict(*args)
    np.testing.assert_array_equal(expected, restored.predict(*args))
    np.testing.assert_allclose(expected, restored.predict(*args, batch_size=2), atol=1e-5)
    x, clock, _, _ = next(iter(loader))
    with torch.no_grad():
        mph = scaler.inverse_transform(model(x, clock).numpy())
    np.testing.assert_allclose(expected, mph[:5], atol=1e-5)
