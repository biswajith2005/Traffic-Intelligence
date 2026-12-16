"""Causal onset decisions from the frozen coverage-aware probability estimator."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .congestion_severity import CLASSES
from .coverage_aware_probability import CHECKPOINT, CoverageProbability, digest
from .severe_probability import GRID, LIMIT, MODELS, ROOT
from .targets import HIGH, UNKNOWN

CONFIG = MODELS / "coverage_aware_early_warning.json"
OUTPUT = ROOT / "outputs" / "forecasting" / "coverage_aware_early_warning"
POLICIES = ("threshold", "confirm", "hysteresis", "rising", "cooldown")
LEVELS = np.array([0, 25, 50, 75])


def operational_score(probabilities, state, live):
    _, conditional, joint = probabilities
    score = np.where(state == UNKNOWN, joint, conditional)
    score = np.where(live & (state != HIGH), score, np.nan)
    if np.any((score < 0) | (score > 1)):
        raise ValueError("Invalid onset probability")
    return score


def thresholds(config, state, enabled):
    cuts = np.asarray(config["cuts"], float)
    if not np.all((cuts > 0) & (cuts <= 1)):
        raise ValueError("Thresholds must lie in (0,1]")
    if config["strategy"] == "shared":
        return np.full(state.shape, cuts[0])
    if config["strategy"] == "split":
        return np.where(state == UNKNOWN, cuts[1], cuts[0])
    if config["strategy"] != "coverage":
        raise ValueError("Unknown threshold strategy")
    pct = 100*(1-enabled.mean(axis=1))
    index = np.abs(pct[:, None]-LEVELS).argmin(axis=1)
    return np.broadcast_to(cuts[index, None], state.shape)


class PolicyState:
    """One independent chronological stream. Loss of a decision resets that sensor."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.last = None
        self.previous = False
        self.remaining = 0

    def apply(self, score, cut, state, live, origins, policy):
        if policy not in POLICIES:
            raise ValueError("Unknown temporal policy")
        dates = np.asarray(origins, dtype="datetime64[ns]")
        severe = live & (state == HIGH)
        valid = live & ~severe & np.isfinite(score)
        above = valid & (score >= cut)
        output = np.where(severe, 0, np.where(valid, above, -1)).astype(np.int8)
        if policy == "threshold":
            return output
        for i, stamp in enumerate(dates):
            if self.last is not None:
                if stamp <= self.last:
                    raise ValueError("Temporal decisions require increasing origins")
                if stamp-self.last != np.timedelta64(GRID.interval_minutes, "m"):
                    self.reset()
            hit = above[i]
            if policy == "confirm":
                issue = hit & self.previous
            elif policy == "rising":
                issue = hit & np.logical_not(self.previous)
            elif policy == "hysteresis":
                issue = hit | (valid[i] & self.previous & (score[i] >= .8*cut[i]))
            else:
                issue = hit & (self.remaining == 0)
                self.remaining = np.where(~valid[i], 0, np.where(issue, 2, np.maximum(0, self.remaining-1)))
            self.previous = issue if policy == "hysteresis" else hit
            self.last = stamp
            output[i, valid[i]] = issue[valid[i]]
        return output


class CoverageWarning:
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.reset()

    def reset(self):
        self.stream = PolicyState()

    def save(self, path=CONFIG):
        Path(path).write_text(json.dumps(self.config, indent=2), encoding="utf8")

    @classmethod
    def load(cls, path=CONFIG, device="cpu"):
        config = json.loads(Path(path).read_text(encoding="utf8"))
        if config["probability_hash"] != digest(CHECKPOINT) or config["horizon_minutes"] != LIMIT:
            raise ValueError("Probability checkpoint or horizon mismatch")
        return cls(CoverageProbability.load(device=device), config)

    def predict(self, history_mph, mask, sensor_ids, origins, availability=None):
        calibrated, raw, state, enabled, live, _, _ = self.model.estimate(
            history_mph, mask, sensor_ids, origins, availability)
        params = self.config["primary"]
        probs = calibrated if params["variant"] == "calibrated" else raw
        q, c, j = probs
        score = operational_score(probs, state, live)
        cut = thresholds(params, state, enabled)
        decision = self.stream.apply(score, cut, state, live, origins, params["policy"])
        seen = state != UNKNOWN
        status = np.select([decision < 0, state == HIGH, decision == 1],
                           ["insufficient_data", "already_severe", "early_warning"], default="no_warning")
        current = np.where(seen, np.array(CLASSES + ("Unknown",))[state],
                           np.where(~live, "unknown", np.where(q >= .5, "estimated_high", "estimated_non_high")))
        return pd.DataFrame(dict(sensor_id=np.tile(sensor_ids, len(q)), origin=np.repeat(origins, len(sensor_ids)),
            availability=np.where(~enabled, "hidden", np.where(seen, "observed", "missing")).ravel(),
            current_state=current.ravel(), state_source=np.where(seen, "observed",
                np.where(live, "estimated", "unknown")).ravel(),
            current_high_probability=q.ravel(), conditional_onset_probability=c.ravel(),
            joint_onset_probability=j.ravel(), warning_score=score.ravel(),
            threshold=np.where(np.isfinite(score), cut, np.nan).ravel(),
            warning_status=status.ravel(), prediction_valid=(decision >= 0).ravel(),
            source=np.where(~live, "no_visible_history", np.where(state == HIGH, "observed_high",
                np.where(seen, "conditional", "joint"))).ravel(),
            uncertainty=np.where(~live, "abstain", np.where(seen,"observed","latent_state")).ravel(),
            variant=params["variant"], horizon_minutes=LIMIT))
