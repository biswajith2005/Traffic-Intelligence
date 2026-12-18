from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.forecasting.early_warning import CONFIG, EarlyWarning, decisions, select, sweep
from src.forecasting.evaluate_early_warning import (episodes, event_rows, first_high, partitions,
                                                    performance, load_split)


def test_inclusive_threshold():
    assert decisions([0, .119, .12, .121, 1, np.nan], .12).tolist() == [0, 0, 1, 1, 1, -1]
    for value in (-.01, 1.01, np.inf, -np.inf, np.nan):
        with pytest.raises(ValueError):
            decisions([.3], value)
        if not np.isnan(value):
            with pytest.raises(ValueError):
                decisions([value], .3)


def test_selection_and_known_labels():
    table = sweep([0, 1, -1, 0, 1], [.1, .2, .6, .3, .9])
    row = table.iloc[200]
    assert (row.tp, row.fp, row.tn, row.fn) == (2, 1, 1, 0)
    assert row.f2 == pytest.approx(10/11)
    assert row.false_per_1000 == 250
    assert select(table) == dict(f2=.2, f1=.2, precision=.9)


def test_status_and_config(tmp_path):
    frame = pd.DataFrame(dict(probability=[.12, .11, np.nan, np.nan, np.nan],
                              prediction_valid=[True, True, False, False, False],
                              eligibility=["eligible", "eligible", "already_severe", "unknown", "eligible"],
                              availability=["observed"]*3+["missing", "observed"]))
    model = SimpleNamespace(predict=lambda *args: frame)
    system = EarlyWarning(model, dict(horizon_minutes=30, Sigmoid=dict(f2=.12)))
    path = tmp_path/"settings.json"
    system.save(path)
    loaded = EarlyWarning.load(path, model)
    assert loaded.config == system.config
    out = loaded.predict(None, None, None, None)
    assert out.warning_status.tolist() == ["early_warning", "no_warning", "already_severe",
                                           "insufficient_data", "insufficient_data"]
    assert out.abstention_reason.tolist()[-2:] == ["missing_origin", "probability_unavailable"]


def test_lead_alignment_and_uncertainty():
    states = np.zeros((24, 4), int)
    states[17, :2] = 2
    states[13, 1] = -1
    states[18, 2] = 2
    states[12, 3] = 2
    states[13, 3] = -1
    t, y = event_rows(states)
    lead, uncertain = first_high(states, t)
    assert y[0].tolist() == [1, 1, 0, 1]
    assert lead[0].tolist() == [30, 30, 0, 5]
    assert uncertain[0].tolist() == [False, True, False, False]


def test_distinct_runs_and_repeats():
    states = np.zeros((32, 2), int)
    states[16:19, 0] = 2
    states[19, 0] = 1
    states[20, 0] = 2
    states[15, 1] = -1
    states[16:18, 1] = 2
    states[-1, 1] = 2
    t, y = event_rows(states)
    decision = np.zeros_like(y)
    decision[:4] = 1
    summary, rows = episodes(states, t, *first_high(states, t), decision)
    assert summary["ambiguous"] == 2
    assert summary["evaluable"] == 2
    assert summary["detected"] == summary["missed"] == summary["repeated"] == 1
    assert summary["extra_warnings"] == 3
    assert rows.earliest_minutes.iloc[0] == 25
    assert np.isnan(rows.earliest_minutes.iloc[1])


def test_abstention_counts_against_system_recall():
    result = performance(np.array([1, 1, 0, 0, -1]), np.array([1, -1, 0, -1, 1]))
    assert result["recall"] == 1
    assert result["system_recall"] == result["coverage"] == .5
    assert result["unavailable_positive"] == result["unresolved_warnings"] == 1


def test_partition_boundaries():
    data = pd.DataFrame(index=pd.date_range("2020", periods=3428, freq="5min"))
    (a, _), (b, _) = partitions(data, data)
    ta, tb = [event_rows(np.zeros((len(x), 1)))[0] for x in (a, b)]
    assert len(ta) == 1135 and len(tb) == 1107
    assert a.index[ta[-1]+6] < b.index[tb[0]-11]


@pytest.mark.skipif(not CONFIG.exists(), reason="Requires saved Task 12 artifacts")
def test_real_validation_history_only():
    system = EarlyWarning.load()
    _, (data, mask) = partitions(*load_split("validation"))
    x = np.stack([data.values[:12], data.values[1:13]])
    observed = np.stack([mask.values[:12], mask.values[1:13]])
    available = np.ones_like(x, bool)
    available[:, :, ::2] = False
    available[:, :5] = False
    args = observed, data.columns, data.index[11:13], available
    before = system.predict(x, *args)
    x[~available | (observed == 0)] = 999
    after = system.predict(x, *args)
    pd.testing.assert_frame_equal(before, after)
    assert before.prediction_valid.any()
    hidden = before[before.availability == "hidden"]
    assert len(hidden) == 208 and hidden.probability.isna().all()
    assert (hidden.warning_status == "insufficient_data").all()
    assert len(before) == 414
