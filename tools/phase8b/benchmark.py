"""Cold preflight parity and uncached Phase 8A validation timings."""
import io
import time
import statistics

import numpy as np

from src.forecasting.congestion_severity import predict_severity
from src.forecasting.evaluate_severity import confusion
from src.forecasting.metrics import masked_metrics
from .predict import batches, SPEED, DURATION, WARNING, RISK, TASKS, PRIMARY
from .protocol import BATCH, CFG, CELLS, RT, atomic, check, digest, encode, resources
from .run import clean, infer
from .scoring import Truth, score

CASES = (CELLS[0], CELLS[2], CELLS[4])


def parity(data, plans, models):
    checks = []
    for cell in (*CASES, next(c for c in CELLS if c["scenario"] == "dropout")):
        full, _ = plans.make(cell,len(data))
        for index in RT["preflight_validation_indices"]:
            offset = min(index,len(data)-BATCH)
            selected = index-offset
            online = full[offset:offset+11+BATCH]
            pred, _ = infer(models,data,offset,online,True)
            single = next(batches(data,index,full[index:index+12]))[1]
            x, obs, ids, dates, avail = single.inputs()
            direct = models.stack.predict(x,obs,ids,dates,avail)
            errors = []
            def compare(key, values):
                row = pred[key][selected]
                np.testing.assert_allclose(row,values,atol=RT["acceptance"]["api_absolute_tolerance"],
                                           rtol=RT["acceptance"]["relative_tolerance"],equal_nan=True)
                errors.append(float(np.max(np.nan_to_num(np.abs(row-values)))))
            compare("speed:"+SPEED, direct["mph"][0])
            check(pred["fallback"][selected] == direct["fallback"][0], "Fallback mismatch")
            labels = predict_severity(pred["speed:"+SPEED][selected],ids,models.flow).labels
            np.testing.assert_array_equal(labels,direct["severity"].labels[0])
            for part, name in (("warning",WARNING),("probability",RISK)):
                for task,col in TASKS.items():
                    compare(task+":"+name,direct[part][col].to_numpy())
            compare("duration:"+DURATION,direct["duration"].conditional_minutes.to_numpy())
            compare("active:"+DURATION,direct["duration"].congestion_probability.to_numpy())
            w = direct["warning"]
            np.testing.assert_array_equal(pred["warning:"+WARNING][selected],
                                          np.where(w.prediction_valid,w.warning_status=="early_warning",-1))
            reference = models.controls(single, {"fallback":direct["fallback"],"speed:"+SPEED:direct["mph"]})
            for key, values in reference.items():
                if key.startswith("warning:") or key == "beyond":
                    np.testing.assert_array_equal(pred[key][selected],values[0])
                else:
                    compare(key, values[0])
            # Change only unavailable history, keeping the genuine and external masks intact.
            changed = np.where(avail & (obs == 1), x, 9999.)
            safe = models.stack.predict(changed,obs,ids,dates,avail)
            np.testing.assert_array_equal(safe["mph"],direct["mph"])
            for k in ("warning","duration","probability"):
                check(safe[k].equals(direct[k]), "Hidden measurement leak in "+k)
            checks.append(dict(cell=cell["cell"],index=index,maximum_absolute_difference=max(errors),
                               fallback=bool(direct["fallback"][0])))
    return checks


def storage_bytes(n, panel):
    # Uncompressed numpy arrays, without file headers. The measured sample supplies actual dtypes.
    return sum(v.nbytes for v in panel.values()) / n


def benchmark(data, plans, models, path, unique):
    n = RT["benchmark_validation_count"]
    start = RT["benchmark_validation_start"]
    truth = Truth(data,models.flow,start,n)
    samples = []
    for cell in CASES:
        full, _ = plans.make(cell,len(data))
        mask = full[start:start+n+11]
        infer(models,data,start,mask[:11+RT["warmup_origins"]],True)
        for trial in range(RT["repeats"]):
            resources()
            t = time.perf_counter()
            plans.make(cell,len(data))
            setup = time.perf_counter()-t
            cpu = time.process_time()
            before = time.perf_counter()
            outputs,times = infer(models,data,start,mask,True,lambda *_:resources())
            infer_time = time.perf_counter()-before
            core = {k:outputs[k] for k in sorted(PRIMARY)}
            elapsed = {}
            for task, values in (("stack",core),("panel",outputs)):
                begin = time.perf_counter()
                rows = list(score(truth,values,mask[11:]))
                elapsed[task+"_scoring"] = time.perf_counter()-begin
                pooled = next(r for r in rows if r["task"]=="speed_severity" and
                              r["group"]=="overall" and r["model"]==SPEED and r["lead"]=="pooled")
                mph = values["speed:"+SPEED]
                direct = masked_metrics(truth.speed,mph,truth.labels>=0)
                for k,v in direct.items():
                    np.testing.assert_allclose(pooled[k],v,rtol=1e-10)
                labels = predict_severity(mph,data.sensor_ids,models.flow).labels
                np.testing.assert_array_equal(pooled["confusion"],confusion(truth.labels,labels)[:,:3])
                begin = time.perf_counter()
                raw = io.BytesIO()
                np.savez(raw,**values)
                encoded = encode(clean(rows))
                atomic(path/"timing.npz",raw.getbuffer())
                atomic(path/"timing.json",encoded)
                digest(path/"timing.npz")
                digest(path/"timing.json")
                elapsed[task+"_io"] = time.perf_counter()-begin
                elapsed[task+"_bytes_per_origin"] = storage_bytes(n,values)
                elapsed[task+"_metrics_bytes"] = len(encoded)
            sample = dict(cell=cell["cell"],trial=trial+1,origins=n,setup=setup,**times,
                          inference=infer_time,cpu_seconds=time.process_time()-cpu,**elapsed,**resources())
            samples.append(sample)
            print(cell["cell"], trial+1, f"stack {times['stack']:.3f}s, controls {times['controls']:.3f}s",
                  flush=True)
            atomic(path/"samples.json", encode(samples))
    return estimates(samples,unique)


def estimates(samples,unique):
    n = CFG["data"]["origins"]
    count = RT["benchmark_validation_count"]
    scale = n / count
    summary = {}
    for cell in CASES:
        group = [s for s in samples if s["cell"]==cell["cell"]]
        summary[cell["cell"]] = {k:dict(median=statistics.median(s[k] for s in group),
                                     slowest=max(s[k] for s in group))
                                 for k in ("stack","controls","inference","stack_scoring","panel_scoring",
                                           "stack_io","panel_io","setup")}
    def maximum(expr):
        return max(expr(s) for s in samples)
    base = maximum(lambda s:s["inference"]-s["controls"]+s["stack_scoring"])
    extra = maximum(lambda s:s["controls"]+max(0,s["panel_scoring"]-s["stack_scoring"]))
    io_seconds = 230*maximum(lambda s:s["setup"]+scale*s["panel_io"])
    conservative = scale*(230*base+20*extra)+io_seconds
    reusable = (230-unique)*scale*maximum(lambda s:s["stack"])
    size = maximum(lambda s:(unique-20)*(n*s["stack_bytes_per_origin"]+s["stack_metrics_bytes"])+
                   20*(n*s["panel_bytes_per_origin"]+s["panel_metrics_bytes"])+
                   (230-unique)*s["stack_metrics_bytes"])
    return dict(times_seconds=summary, logical_cells=230, unique_schedules=unique,
                full_hours=conservative/3600, reuse_hours=(conservative-reusable)/3600,
                prediction_and_row_gib=size/2**30, peak_rss=max(s["peak_rss"] for s in samples),
                min_free_ram=min(s["free_ram"] for s in samples), min_free_disk=min(s["free_disk"] for s in samples))
