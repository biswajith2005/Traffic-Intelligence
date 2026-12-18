"""Masked speed errors with mergeable totals for pooled evaluation."""
from dataclasses import dataclass

import numpy as np


@dataclass
class SpeedMetrics:
    count: int = 0
    absolute: float = 0.
    squared: float = 0.
    percentage: float = 0.
    percentage_count: int = 0

    def update(self, truth, prediction, mask):
        truth, prediction, mask = map(np.asarray, (truth, prediction, mask))
        if truth.shape != prediction.shape or truth.shape != mask.shape:
            raise ValueError("Truth, predictions and masks must have identical shapes")
        valid = (mask == 1) & np.isfinite(truth) & (truth >= 0)
        actual = truth[valid].astype(float)
        error = np.abs(prediction[valid].astype(float) - actual)
        if not np.isfinite(error).all():
            raise ValueError("Non-finite prediction for a valid target")
        positive = actual > 0
        self.count += actual.size
        self.absolute += error.sum()
        self.squared += np.square(error).sum()
        self.percentage += (error[positive] / actual[positive]).sum()
        self.percentage_count += int(positive.sum())
        return self

    def result(self):
        return dict(valid_count=self.count, mape_count=self.percentage_count,
                    mae_mph=self.absolute / self.count if self.count else np.nan,
                    rmse_mph=np.sqrt(self.squared / self.count) if self.count else np.nan,
                    mape_pct=100 * self.percentage / self.percentage_count
                    if self.percentage_count else np.nan)


def masked_metrics(truth, prediction, mask):
    return SpeedMetrics().update(truth, prediction, mask).result()
