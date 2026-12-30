from types import SimpleNamespace

import numpy as np
import pytest

from src.forecasting.targets import FreeFlow
from tools.phase8b.predict import batches, SPEED
from tools.phase8b.protocol import CELLS, resources, ResourceStop
from tools.phase8b.run import Ledger
from tools.phase8b.scoring import (Truth, groups, lead_stats, warning_stats, probabilities,
                                   speed_rows, episode_rows, origin_rows)


class Grid(SimpleNamespace):
    def __len__(self):
        return len(self.starts)


@pytest.fixture
def grid():
    ids = np.array(["1","2","3","4"])
    flow = FreeFlow(ids,np.full(4,60.))
    x = np.full((32,4),50.)
    x[19:21,0] = 10
    x[11:16,1] = 35
    x[11:,2] = 20
    x[11:14,3] = 35
    mask = np.ones_like(x, dtype=bool)
    mask[13,3] = False
    data = Grid(sensor_ids=ids, mph=x, mask=mask, starts=range(15),
                times=np.datetime64("2012-01-01")+np.arange(32)*np.timedelta64(5,"m"))
    return data, Truth(data,flow,0,15)


def test_masked_stream_and_severity(grid):
    data,t = grid
    p = t.speed.copy()
    p[t.labels < 0] = 1000
    p[t.labels >= 0] += 3
    visible = np.ones((15,4),bool)
    visible[8:,2] = False
    rows = list(speed_rows(t,p,groups(visible),SPEED))
    pooled = [r for r in rows if r["lead"]=="pooled"]
    assert len(rows)==21 and pooled[0]["valid_count"]==int((t.labels>=0).sum())
    assert pooled[0]["valid_count"]==sum(r["valid_count"] for r in pooled[1:])
    assert pooled[0]["mae_mph"]==pooled[0]["rmse_mph"]==3
    assert pooled[0]["macro_f1"]==pooled[0]["high_recall"]==1
    assert pooled[0]["mape_pct"]==pytest.approx((300/t.speed[t.labels>=0]).mean())
    p[0,0,0] = np.nan
    with pytest.raises(ValueError):
        list(speed_rows(t,p,groups(visible),SPEED))


def test_duration_gaps_and_recovery(grid):
    _,t = grid
    assert t.minutes[0,1]==25 and t.censored[0,2] and not t.censored[0,3]
    assert np.isnan(t.minutes[0,3]) and np.isnan(t.minutes[0,0])
    v = t.minutes + 5
    rows = list(origin_rows(t,{"duration:fixture":v},np.ones_like(t.active),t.active))
    assert rows[0]["mae"]==rows[0]["rmse"]==rows[0]["median_ae"]==5
    assert rows[0]["unknown_duration"]==2
    assert rows[-1]["task"]=="recovery30" and rows[-1]["fn"]==0


def test_episode_spans_batch_and_warning_abstentions(grid):
    _,t = grid
    d = np.zeros_like(t.origin)
    d[5:8,0] = 1
    d[0,2] = 1
    d[4,0] = -1
    all_sites = np.ones_like(t.active)
    rows = list(episode_rows(t,{"model":d},groups(all_sites)))
    assert rows[0]["detected"]==1 and rows[0]["duplicates"]==2
    assert rows[0]["lead"]["mean"]==15 and rows[0]["ambiguous"]==1
    r = warning_stats(t,t.joint,d,all_sites)
    assert r["false_already_high"]==1 and r["unavailable_positive"]==1
    assert r["system"]["recall"]==pytest.approx(3/6)
    assert r["recall"]==pytest.approx(3/5)
    assert lead_stats(np.array([5,10,30]))["at_least"][-1]==pytest.approx(1/3)


def test_unknown_onset_time(grid):
    data,t = grid
    data.mask[18,0] = False
    t = Truth(data,t.flow,0,15)
    assert t.event[5,0] == 1 and t.uncertain[5,0]
    assert t.event[1,0] == -1
    assert t.event[0,2] == -1 and t.joint[0,2] == 0


def test_exact_calibration():
    y = np.array([0,1,0,1])
    p = np.array([0.,.9,.1,1.])
    r = probabilities(y,p,np.ones(4,bool))
    assert r["ap"]==r["roc_auc"]==1 and r["ece"]==pytest.approx(.05)
    assert r["brier"]==pytest.approx(.005)
    assert r["log_loss"]==pytest.approx(-np.log(.9)/2)
    assert r["reliability"][-1]["count"]==2
    assert probabilities(y,p,y==2)["ap"] is None


def test_overlapping_inputs_and_continuous_mask(grid):
    data,t = grid
    online = np.ones((26,4),bool)
    online[6:15,0] = False
    parts = list(batches(data,0,online))
    assert [len(batch) for _,batch in parts] == [8,7]
    for offset,batch in parts:
        x,_,_,dates,availability = batch.inputs()
        for j,origin in enumerate(dates):
            np.testing.assert_array_equal(availability[j],online[offset+j:offset+j+12])
            assert data.times[offset+j+11]==origin
    assert not parts[1][1].online[0,0]


def test_chain_and_corruption(tmp_path):
    p = tmp_path/"checkpoints"
    ledger = Ledger(p,{"test_case":1},False)
    mask = np.ones((12,4),bool)
    key = ledger.cache_key(mask)
    ledger.commit(CELLS[0],key,mask,{"a":np.ones(3)},[],{})
    second = Ledger(p,{"test_case":1},True)
    second.verify(CELLS[0],key)
    assert second.commit(CELLS[1],key,mask,None,[],{})["source"]=="C001"
    assert second.cache_key(~mask)!=key
    assert second.cache_key(mask.reshape(4,12))!=key
    with pytest.raises(ValueError):
        Ledger(p,{"test_case":2},True)
    (p/"C001"/"predictions.npz").write_bytes(b"corruption")
    with pytest.raises(ValueError):
        Ledger(p,{"test_case":1},True).verify(CELLS[0],key)


def test_runtime_and_memory_limits(monkeypatch):
    with pytest.raises(ResourceStop):
        resources(deadline=0)
    monkeypatch.setattr("tools.phase8b.protocol.memory",lambda:(1,2,0))
    with pytest.raises(ResourceStop):
        resources()


def test_issued_and_paired_counts(grid):
    _, t = grid
    known = t.event >= 0
    pred = np.full(t.origin.shape,.2)
    partial = pred.copy()
    partial[:,0] = np.nan
    rows = list(origin_rows(t, {"conditional:heads":pred,"conditional:tree":partial},
                            np.ones_like(known), known))
    assert rows[0]["issued"] == known.sum()
    assert rows[1]["issued"] == rows[2]["issued"] == rows[3]["issued"] == known[:,1:].sum()
    assert rows[2]["comparison"] == "paired:tree"


def test_beyond_is_a_bound(grid):
    _,t = grid
    pred = {"duration:dropout_trajectory":np.full_like(t.minutes,np.nan),
            "beyond":np.ones_like(t.active)}
    rows = list(origin_rows(t,pred,np.ones_like(t.active),t.active))
    assert rows[0]["issued"] == 0 and rows[0]["mae"] is None
    assert rows[-1]["issued"] == t.recovery.sum()
    assert rows[-1]["fn"] == int((t.minutes <= 30).sum())


def test_failure_mask_does_not_change_truth(grid):
    _,t = grid
    y = t.speed.copy()
    masks = groups(np.zeros_like(t.active))
    rows = list(speed_rows(t,y,masks,SPEED))
    assert rows[6]["valid_count"] == rows[-1]["valid_count"] > 0
    assert rows[13]["valid_count"] == 0 and np.isnan(rows[13]["mae_mph"])
    assert not t.minutes.flags.writeable and not t.speed.flags.writeable


def test_control_rows_are_causal(grid):
    from src.forecasting.features import FeatureBuilder
    data,_ = grid
    online = np.ones((26,4),bool)
    online[:12,0] = False
    batch = next(batches(data,0,online))[1]
    idx = np.zeros(4,int),np.full(4,5),np.arange(4)
    before = FeatureBuilder(batch,batch.online).rows(*idx)
    batch.mph[12:] = 777
    batch.mph[:12,0] = 999
    np.testing.assert_array_equal(before,FeatureBuilder(batch,batch.online).rows(*idx))
