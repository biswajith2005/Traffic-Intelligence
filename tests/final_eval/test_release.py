"""Synthetic fixtures only. No CLI campaign action or real archive access."""
import io
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src.forecasting.verify_freeze import data_guard

sys.addaudithook(data_guard)

from src.forecasting.targets import FreeFlow
from tools.final_eval import release, campaign as c
from tools.final_eval.__main__ import Gate, seal, sealed
from tools.final_eval.operations import Pause, Progress, monitor, writer
from tools.phase8b.predict import PRIMARY
from tools.phase8b.protocol import sha, packed, encode


def test_approval_fails_closed(tmp_path,monkeypatch):
    evidence = tmp_path/"review.json"
    monkeypatch.setattr(release,"ACCEPTANCE",evidence)
    args = SimpleNamespace(release="synthetic",reviewer="fixture",authorize="")
    with pytest.raises(ValueError):
        release.approval(args,"synthetic")
    args.authorize = release.APPROVE
    with pytest.raises(ValueError):
        release.approval(args,"wrong")
    info = release.read(release.ROOT/"configs/evaluation/acceptance.template.json")
    info.update(release_sha256="synthetic",reviewer="fixture")
    evidence.write_bytes(encode(info))
    with pytest.raises(ValueError,match="A01"):
        release.approval(args,"synthetic")
    for case in info["cases"].values():
        case.update(status="pass",command="fixture",environment="fixture",ticket="fixture",evidence="fixture")
    evidence.write_bytes(encode(info))
    assert release.approval(args,"synthetic")==encode(info)
    args.reviewer = "different"
    with pytest.raises(ValueError):
        release.approval(args,"synthetic")


def test_guard_synthetic_events_only():
    gate = Gate()
    event = ("synthetic/test.npz","r",0)
    with pytest.raises(PermissionError):
        gate.guard("open",event)
    gate.permit = event[0]
    with pytest.raises(PermissionError):
        gate.guard("open",(event[0],"w",1))
    gate.guard("open",event)
    with pytest.raises(PermissionError):
        gate.guard("open",event)


def test_seals(tmp_path):
    file = tmp_path/"record.json"
    seal(file,{"fixture":1})
    assert sealed(file)=={"fixture":1}
    with pytest.raises(ValueError):
        seal(file,{})
    file.write_bytes(b"{}")
    with pytest.raises(ValueError):
        sealed(file)


@pytest.mark.skipif(sys.platform!="win32",reason="Windows campaign lock")
def test_writer(tmp_path):
    with writer(tmp_path):
        with pytest.raises(RuntimeError):
            with writer(tmp_path):
                pytest.fail("parallel writer")
    with writer(tmp_path):
        pass


def test_session_stop_and_deadline(tmp_path,monkeypatch):
    rows = [dict(arm="placement",cell="sample",prediction_source="sample")]*230
    tracker = Progress(tmp_path,{"schedules":rows},"a")
    tracker.tick("inference",0,0,256)
    status = release.read(tmp_path/"status.json")
    assert status["eta_seconds"]>0 and status["origins_processed"]==256
    with writer(tmp_path):
        monitor(tmp_path,stop=True)
    with pytest.raises(ValueError,match="Stale"):
        monitor(tmp_path)
    with pytest.raises(Pause):
        tracker.tick("condition",1,0)
    second = Progress(tmp_path,{"schedules":rows},"b")
    second.tick("condition",1,0)
    second.deadline = 0
    with pytest.raises(RuntimeError,match="Time limit"):
        second.tick("condition",1,0)


def test_synthetic_archive_alignment():
    ids = np.arange(207).astype(str)
    values = np.full((6854,207),60,dtype=np.float32)
    obs = np.ones_like(values,dtype=np.uint8)
    times = np.datetime64(c.CFG["data"]["first_row"],"ns")+np.arange(len(obs))*np.timedelta64(5,"m")

    def fixture():
        buf = io.BytesIO()
        np.savez(buf,sensor_ids=ids,inputs=values,mask=obs,timestamps=times)
        return buf.getvalue()

    data = c.decode(fixture(),ids)
    assert len(data)==6837 and data.starts[-1]+17==6853 and not data.mph.flags.writeable
    with pytest.raises(ValueError,match="Sensor"):
        c.decode(fixture(),ids[::-1])
    obs[0,0]=2
    with pytest.raises(ValueError,match="Invalid"):
        c.decode(fixture(),ids)
    obs[0,0]=0
    times[-1]=times[-2]
    with pytest.raises(ValueError,match="Chronology"):
        c.decode(fixture(),ids)


def test_resume_reuse_pair_and_corruption(tmp_path,monkeypatch):
    cells = [c.CELLS[20],c.CELLS[25]]
    n = 9
    ids = np.arange(207).astype(str)
    x = np.full((n+17,207),55.)
    x[14:17,:4] = 10
    grid = c.Grid(starts=range(n), sensor_ids=ids, mph=x, mask=np.ones_like(x,dtype=np.uint8),
                  times=np.datetime64("2000-01-01")+np.arange(len(x))*np.timedelta64(5,"m"))
    models = SimpleNamespace(flow=FreeFlow(ids,np.full(207,60.)))
    hidden = np.zeros((n+11,207),bool)
    inv = dict(schedules=[dict(schedule_sha256=sha(packed(hidden)),placement={"count":0},
                               prediction_source="C021") for _ in cells])
    monkeypatch.setattr(c,"CELLS",cells)
    monkeypatch.setitem(c.CFG["data"],"origins",n)
    monkeypatch.setattr(c,"schedule",lambda record:hidden)
    calls = []

    def fixture(*args):
        calls.append(True)
        out = {k:np.full((n,207),np.nan) for k in PRIMARY}
        out["speed:dropout_attention"]=np.full((n,6,207),48.)
        out["warning:coverage_raw"]=np.full((n,207),-1,dtype=np.int8)
        out["fallback"]=np.ones(n,bool)
        return out,dict(stack=0.,controls=0.)

    monkeypatch.setattr(c,"infer",fixture)
    directory = tmp_path/"fixture"
    binding = dict(run_id="fixture")
    def pause(phase,i,*rest):
        if phase=="condition" and i==1:
            raise Pause()
    with pytest.raises(Pause):
        c.execute(directory,inv,binding,grid,models,None,pause)
    previous = c.prefix(directory,inv,binding)
    assert len(previous[2])==1
    c.execute(directory,inv,binding,grid,models,previous,lambda *args:None)
    assert len(calls)==1
    assert c.prefix(directory,inv,binding)[3]==1
    result = release.read(directory/"summary.json")
    assert result["reused"]==1 and result["split"]=="test"
    with pytest.raises(ValueError):
        c.prefix(directory,inv,dict(run_id="wrong"))
    pair = next((directory/"pairs").glob("*.json"))
    pair.write_bytes(b"{}")
    with pytest.raises(ValueError,match="pair"):
        c.prefix(directory,inv,binding)
    (directory/"C021/predictions.npz").write_bytes(b"damaged")
    with pytest.raises(ValueError,match="Damaged"):
        c.prefix(directory,inv,binding)


def test_full_completion_audit_on_tiny_synthetic_checkpoints(tmp_path,monkeypatch):
    from tools.final_eval import __main__ as cli
    from tools.phase8b.protocol import digest

    # Exercise the full ledger topology without constructing real forecasts or approval records.
    binding = {"run_id":"synthetic"}
    monkeypatch.setattr(cli,"binding",lambda *_:binding)
    monkeypatch.setitem(c.CFG["data"],"origins",1)
    directory = tmp_path/"conditions"
    metadata = dict(**binding,cells=c.CELLS,split="test",start=0,count=1,batch=c.BATCH,
                    models=c.CFG["manifest_sha256"],design=c.DESIGN,
                    runner=c.fingerprint()["sha256"],truth="fixture",target_hash="fixture")
    ledger = c.Ledger(directory,metadata,False)
    masks, records, metas = {}, [], []
    monkeypatch.setattr(c,"schedule",lambda row:masks[row["schedule_sha256"]])
    for i,cell in enumerate(c.CELLS):
        mask = np.zeros((12,207),bool)
        mask[:,i%151]=True
        digest_mask = sha(packed(mask))
        masks[digest_mask]=mask
        key = ledger.cache_key(mask)
        rec = dict(placement=None,schedule_sha256=digest_mask,
                   prediction_source=ledger.cache.get(key,cell["cell"]))
        records.append(rec)
        rows = [dict(task="speed_severity",model="dropout_attention",lead=h,group=g,
                     candidates=n,excluded=n,valid_count=0)
                for h in [5,10,15,20,25,30,"pooled"]
                for g,k in zip(c.CFG["populations"],[207,1,206])
                for n in [k*(6 if h=="pooled" else 1)]]
        pred = None if key in ledger.cache else {"synthetic":np.array([i])}
        metas.append(ledger.commit(cell,key,mask,pred,rows,
                                  dict(truth="fixture",target_hash="fixture",placement=None)))
    pairs = directory/"pairs"
    pairs.mkdir()
    for label,l,r in c.comparisons(metas):
        a,b = l["cell"],r["cell"]
        seal(pairs/(a["cell"]+"-"+b["cell"]+".json"),
             dict(identity=sha(encode([l["key"],r["key"],a,b])),contrast=label,
                  left_cell=a,right_cell=b,left=[1],right=[1],matched_opportunity_episodes=[1],elapsed=0))
    csv = directory/"seed_summary.csv"
    csv.write_text("synthetic")
    summary = dict(cells=230,distinct_masks=151,reused=79,split="test",cells_detail=metas,
                   final_cell_seal=ledger.previous,seed_summary_sha256=digest(csv),
                   comparisons=c.check_pairs(directory,metas,True))
    (directory/"summary.json").write_bytes(encode(summary))
    inv = {"schedules":records}
    results = cli.completion(tmp_path,inv,"fixture")
    assert results["unique"]==151 and results["pairs"]==270
    seal(tmp_path/"complete.json",dict(results=results))
    cli.verify(tmp_path,inv,"fixture")
    csv.write_text("damaged")
    with pytest.raises(ValueError,match="Summary mismatch"):
        cli.verify(tmp_path,inv,"fixture")
