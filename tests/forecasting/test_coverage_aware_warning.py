import itertools

import numpy as np
import pandas as pd
import pytest

from src.forecasting.coverage_aware_early_warning import (CONFIG, CoverageWarning, PolicyState,
    operational_score, thresholds)
from src.forecasting.early_warning import sweep
from src.forecasting.evaluate_coverage_aware_warning import episode_stats, window_stats
from src.forecasting.select_coverage_aware_warning import (Population, episodes, event_rows,
    first_high, pooled_optimum)


def dates(n):
    return pd.date_range("2012", periods=n, freq="5min")


def test_latent_joint_and_observed_boundaries():
    state = np.array([[0, 1, 2, -1, -1, -1]])
    live = np.array([[1,1,1,1,1,0]], bool)
    c = np.array([[.2,.19,np.nan,.8,.8,np.nan]])
    q = np.array([[0,0,1,.9,.75,np.nan]])
    joint = np.where(state == 2, 0, (1-q)*c)
    score = operational_score((q,c,joint), state, live)
    assert np.isnan(score[0,2]) and score[0,3] == pytest.approx(.08)
    cut = thresholds(dict(strategy="split", cuts=[.2,.2]), state, live)
    decision = PolicyState().apply(score, cut, state, live, dates(1), "threshold")
    assert decision.tolist() == [[1,0,0,0,1,-1]]
    with pytest.raises(ValueError):
        thresholds(dict(strategy="shared", cuts=[1.5]), state, live)


@pytest.mark.parametrize("policy, expected", [
    ("threshold", [1,1,0,1,1,1]),
    ("confirm", [0,1,0,0,1,1]),
    ("hysteresis", [1,1,1,1,1,1]),
    ("rising", [1,0,0,1,0,0]),
    ("cooldown", [1,0,0,1,0,0])])
def test_causal_temporal_policies(policy, expected):
    values = np.array([.5,.5,.42,.7,.6,.6])[:,None]
    def run(stream, a, times):
        return stream.apply(a, np.full_like(a,.5), np.zeros_like(a),
                            np.ones_like(a,bool), times, policy).ravel().tolist()
    assert run(PolicyState(), values, dates(6)) == expected
    stream = PolicyState()
    assert run(stream, values[:3], dates(3)) == expected[:3]
    assert run(stream, values[3:], dates(6)[3:]) == expected[3:]
    assert run(stream, values[:1], dates(9)[8:]) == expected[:1]
    stream.reset()
    assert run(stream, values[:2], dates(2)) == expected[:2]


def test_missing_and_severe_reset_confirmation():
    score = np.full((6,1), .8)
    state = np.array([0,0,2,0,-1,0])[:,None]
    live = np.ones_like(state, bool)
    live[4] = False
    assert PolicyState().apply(score, score, state, live, dates(6), "confirm").ravel().tolist() == [
        0,1,0,0,-1,0]


def test_joint_false_alarm_lead_and_duplicates():
    states = np.zeros((26,2), int)
    states[15:17,0] = 2
    states[13,1] = -1
    states[15,1] = 2
    t,y = event_rows(states)
    lead, uncertain = first_high(states, t)
    pop = Population(states,t,y,np.where(states[t]==2,0,y),lead,uncertain,dates(len(t)))
    d = np.zeros_like(y)
    d[:2] = 1
    d[4,0] = 1
    d[3,1] = -1
    loc = np.ones(2,bool)
    row = window_stats(pop,d,loc)
    assert row["high_false"] == row["fp"] == 1
    assert row["uncertain_hits"] == 2 and row["unavailable_positive"] == 1
    assert row["system_recall"] < row["recall"]
    _, details = episodes(states,t,lead,uncertain,d)
    result = episode_stats(details,loc)
    assert result["episodes"] == 2 and result["detected"] == 1
    assert result["duplicates"] == 1 and result["mean_lead"] == 20
    assert result["at_least_20"] == 1 and result["at_least_25"] == 0


def test_pooled_optimum_against_brute_force():
    tables = [sweep([0,1,0,1], p).iloc[[100,300,500,700]] for p in
              ([.2,.4,.1,.5], [.6,.5,.4,.7])]
    for beta in (1,2):
        def objective(pair):
            tp = sum(row.tp for row in pair)
            return (1+beta**2)*tp/(4*beta**2+sum(row.warnings for row in pair))
        brute = max(map(objective, itertools.product(*(list(t.itertuples()) for t in tables))))
        assert pooled_optimum(tables,beta)[1][f"f{beta}"] == pytest.approx(brute)


@pytest.mark.skipif(not CONFIG.exists(), reason="Needs selected Improvement 5 configuration")
def test_saved_inference_without_hidden_or_future_values(tmp_path):
    system = CoverageWarning.load()
    ids = system.model.flow.sensor_ids
    x = np.tile(system.model.flow.mph, (3,18,1))
    x[:,11,:2] *= .2
    ext = np.ones_like(x[:,:12])
    ext[:,:,0] = 0
    ext[0,4:8,2] = 0
    ext[2] = 0
    obs = np.ones_like(ext)
    obs[0,-1,3] = 0
    args = obs, ids, dates(3), ext
    before = system.predict(x[:,:12], *args)
    x[:,12:] = 10
    x[:,:12][(ext==0)|(obs==0)] = 1000
    path = tmp_path/"warning.json"
    system.save(path)
    restored = CoverageWarning.load(path)
    after = restored.predict(x[:,:12], *args)
    pd.testing.assert_frame_equal(before, after)
    assert before.loc[0,"state_source"] == "estimated"
    assert before.loc[0,"source"] == before.loc[3,"source"] == "joint"
    assert before.loc[0,"warning_score"] == before.loc[0,"joint_onset_probability"]
    assert before.loc[1,"warning_status"] == "already_severe"
    assert before.loc[2,"source"] == "conditional"
    assert before.loc[2,"warning_score"] == before.loc[2,"conditional_onset_probability"]
    outage = before.iloc[-len(ids):]
    assert outage.warning_status.eq("insufficient_data").all()
    assert not outage.prediction_valid.any() and outage.warning_score.isna().all()
    fixed = np.arange(len(ids)) % 2 == 0
    system.reset()
    a = system.predict(x[:,:12], obs, ids, dates(3), fixed)
    system.reset()
    b = system.predict(x[:,:12], obs, ids, dates(3), np.broadcast_to(fixed,ext.shape[1:]))
    pd.testing.assert_frame_equal(a,b)
