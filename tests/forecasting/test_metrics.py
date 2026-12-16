import numpy as np
import pytest

from src.forecasting.metrics import SpeedMetrics, masked_metrics


def test_masked_errors():
    result = masked_metrics([10, 20, 2, np.nan, -5], [8, 24, 800, 8, 1], [1, 1, 0, 1, 1])
    assert result["valid_count"] == result["mape_count"] == 2
    assert result["mae_mph"] == 3
    assert result["rmse_mph"] == pytest.approx(np.sqrt(10))
    assert result["mape_pct"] == pytest.approx(20)


def test_empty_and_zero_denominator():
    empty = masked_metrics([1], [np.nan], [0])
    assert empty["valid_count"] == 0
    assert all(np.isnan(empty[k]) for k in ("mae_mph", "rmse_mph", "mape_pct"))
    zero = masked_metrics([0], [2], [1])
    assert zero["mae_mph"] == 2 and zero["mape_count"] == 0
    assert np.isnan(zero["mape_pct"])


def test_pooled_counts_and_errors():
    pooled = SpeedMetrics().update([2], [4], [1]).update([2, 4], [2, 4], [1, 1])
    assert pooled.result() == masked_metrics([2, 2, 4], [4, 2, 4], [1, 1, 1])
    with pytest.raises(ValueError):
        masked_metrics([1], [np.inf], [1])
    with pytest.raises(ValueError):
        masked_metrics([1], [2, 3], [1])
