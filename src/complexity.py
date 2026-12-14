"""Analytical counters and isolated timing/memory studies for the NumPy MLP."""
from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as dt
import gc
import io
import json
import math
import os
import platform
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import build_examples, extract_step_features, generate_instance, normalize_coords
from src.mlp import MLP
from src.optimizers import OPTIMIZER_NAMES, Adam, AdaGrad, RMSprop, SGD, SGDMomentum, get_optimizer
from src.solvers import solve_held_karp, solve_nearest_neighbour, solve_nn_two_opt

OPT_COLORS = {"sgd": "#4477AA", "momentum": "#EE6677", "rmsprop": "#228833",
              "adagrad": "#CCBB44", "adam": "#AA3377"}
OPT_LABELS = {"sgd": "SGD", "momentum": "SGD + Momentum", "rmsprop": "RMSprop",
              "adagrad": "AdaGrad", "adam": "Adam"}
OPT_CLASSES = {"sgd": SGD, "momentum": SGDMomentum, "rmsprop": RMSprop,
               "adagrad": AdaGrad, "adam": Adam}
OPT_OPS = {"sgd": 2, "momentum": 4, "rmsprop": 9, "adagrad": 7, "adam": 14}


def analytic_counts(layer_sizes):
    """Return exact dense MAC and parameter counts for layer widths."""
    widths = [int(x) for x in layer_sizes]
    if len(widths) < 2 or any(x <= 0 for x in widths):
        raise ValueError("layer_sizes must contain at least two positive widths")
    macs = sum(a * b for a, b in zip(widths[:-1], widths[1:]))
    parameters = sum(a * b + b for a, b in zip(widths[:-1], widths[1:]))
    return {"macs": int(macs), "parameters": int(parameters)}


def timer(fn, repeats=30):
    """Warm once, then collect `repeats` perf_counter samples after garbage collection."""
    if repeats < 1:
        raise ValueError("repeats must be at least one")
    gc.collect()
    fn()
    gc.collect()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    a = np.asarray(samples, dtype=np.float64)
    return {"repeats": int(repeats), "median_s": float(np.median(a)),
            "q25_s": float(np.quantile(a, .25)), "q75_s": float(np.quantile(a, .75)),
            "samples_s": samples}


def log_log_fit(x, y):
    """Least-squares fit log(y)=slope*log(x)+intercept, with R squared."""
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    lx, ly = np.log(x[valid]), np.log(y[valid])
    if lx.size < 2:
        return {"slope": float("nan"), "intercept": float("nan"), "r2": float("nan")}
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    denom = float(np.sum((ly - ly.mean()) ** 2))
    r2 = 1.0 - float(np.sum((ly - pred) ** 2)) / denom if denom > 0 else 1.0
    return {"slope": float(slope), "intercept": float(intercept), "r2": float(r2)}


def linear_time_fit(macs, seconds):
    """Fit seconds=a+b*MACs; return R squared and implied 2-FLOP/MAC GFLOP/s."""
    x = np.asarray(macs, dtype=np.float64); y = np.asarray(seconds, dtype=np.float64)
    if x.size < 2 or np.unique(x).size < 2:
        return {"intercept": float("nan"), "slope": float("nan"), "r2": float("nan"),
                "effective_gflops": float("nan")}
    slope, intercept = np.polyfit(x, y, 1); pred = intercept + slope * x
    denom = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum((y - pred) ** 2)) / denom if denom > 0 else 1.0
    return {"intercept": float(intercept), "slope": float(slope), "r2": float(r2),
            "effective_gflops": float(2.0 / slope / 1e9) if slope > 0 else float("nan")}


def forward_cache_bytes(cache, include_input=True):
    """Count unique ndarray payload bytes in a forward cache, deduplicating aliases."""
    total = 0; seen = set()
    for key, value in cache.items():
        if key == "A0" and not include_input:
            continue
        ptr = int(value.__array_interface__["data"][0])
        if ptr not in seen:
            total += int(value.nbytes); seen.add(ptr)
    return total


def expected_cache_bytes(layer_sizes, batch_size, include_input=True):
    widths = [int(v) for v in layer_sizes]
    if include_input:
        elements = widths[0] + 2 * sum(widths[1:-1]) + widths[-1]
    else:
        elements = 2 * sum(widths[1:-1]) + widths[-1]
    return int(8 * int(batch_size) * elements)


def _summary_row(experiment, varied, result, repeats, macs=None, parameters=None, **extra):
    row = {"experiment": experiment, "varied_value": varied, "repeats": int(result["repeats"]),
           "median_s": result["median_s"], "q25_s": result["q25_s"], "q75_s": result["q75_s"]}
    if macs is not None: row["predicted_macs"] = int(macs)
    if parameters is not None: row["parameters"] = int(parameters)
    row.update(extra)
    return row


def _save_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _fit_row(experiment, metric, fit_type, range_used, values):
    return {"experiment": experiment, "metric": metric, "fit_type": fit_type,
            "range_used": range_used, "slope": values.get("slope"),
            "intercept": values.get("intercept"), "r2": values.get("r2"),
            "effective_gflops": values.get("effective_gflops", "")}


def _fit_measurements(name, rows, metric):
    x = np.asarray([r["varied_value"] for r in rows], dtype=float)
    y = np.asarray([r["median_s"] for r in rows], dtype=float)
    fits = []
    fits.append(_fit_row(name, metric, "log_log_all", f"all {len(rows)} points", log_log_fit(x, y)))
    if len(y):
        keep = y > 10.0 * np.min(y)
        if int(keep.sum()) >= 2:
            fits.append(_fit_row(name, metric, "log_log_compute_dominated",
                                 f"time > 10 x minimum ({int(keep.sum())} points)",
                                 log_log_fit(x[keep], y[keep])))
        else:
            fits.append(_fit_row(name, metric, "log_log_compute_dominated",
                                 "not fitted: fewer than 2 points above 10 x minimum",
                                 {"slope": np.nan, "intercept": np.nan, "r2": np.nan}))
    else:
        fits.append(_fit_row(name, metric, "log_log_compute_dominated", "no points",
                             {"slope": np.nan, "intercept": np.nan, "r2": np.nan}))
    linear = linear_time_fit([r.get("predicted_macs", np.nan) for r in rows], y)
    fits.append(_fit_row(name, metric, "linear_time_vs_macs_all", f"all {len(rows)} points", linear))
    return fits


def _emit(name, val, result, completed, total):
    elapsed = time.perf_counter() - _RUN_START
    remain = elapsed / max(completed, 1) * max(total - completed, 0)
    print(f"{name}: {val} median={result['median_s']:.6g}s; ETA about {remain:.1f}s", flush=True)


def _network(layer_sizes):
    return MLP(layer_sizes, activation="relu", l2=0.0)


def _measure_model_case(rng, sizes, batch, repeats):
    model = _network(sizes); params = model.init_params(123)
    X = rng.normal(size=(batch, sizes[0])).astype(np.float64)
    y = rng.integers(0, sizes[-1], size=batch, dtype=np.int64)
    counts = analytic_counts(sizes); macs = batch * counts["macs"]
    all_gradient_macs = batch * (3 * counts["macs"] - sizes[0] * sizes[1])
    fwd = timer(lambda: model.forward(X, params), repeats)
    lg = timer(lambda: model.loss_and_grads(X, y, params), repeats)
    return fwd, lg, macs, all_gradient_macs, counts["parameters"]


def run_model_experiments(rng, out, repeats, quick, progress):
    fits=[]; results={}
    batch_grid=[1,16,128] if quick else [1,2,4,8,16,32,64,128,256,512,1024,2048,4096]
    for name, metric, col in (("model_batch", "forward", "forward"), ("model_batch", "loss_and_grads", "loss_and_grads")):
        rows=[]
        for b in batch_grid:
            fwd,lg,macs,grad_macs,p=_measure_model_case(rng,[34,64,64,8],b,repeats)
            r=fwd if col=="forward" else lg
            row=_summary_row(name,b,r,repeats,macs if col=="forward" else grad_macs,p,metric=metric)
            if col=="loss_and_grads":row["backward_derived_s"] = max(0.0,lg['median_s']-fwd['median_s'])
            rows.append(row);progress(name+"/"+metric,b,r)
        results[f"batch_{metric}"]=rows;fits.extend(_fit_measurements(name,rows,metric))
    _save_csv(out/"model_batch.csv",results["batch_forward"])
    # Store both timing metrics in a single experiment file with a metric column.
    _save_csv(out/"model_batch.csv",results["batch_forward"]+[
        dict(r,metric="loss_and_grads") for r in results["batch_loss_and_grads"]])

    width_grid=[16,64,256] if quick else [16,32,64,128,256,512,1024]
    for metric in ("forward","loss_and_grads"):
        rows=[]
        for h in width_grid:
            sizes=[34,h,h,8];fwd,lg,macs,grad_macs,p=_measure_model_case(rng,sizes,64,repeats);r=fwd if metric=="forward" else lg
            rows.append(_summary_row("model_width",h,r,repeats,macs if metric=="forward" else grad_macs,p,metric=metric));progress("model_width/"+metric,h,r)
        results[f"width_{metric}"]=rows;fits.extend(_fit_measurements("model_width",rows,metric))
    _save_csv(out/"model_width.csv",results["width_forward"]+results["width_loss_and_grads"])

    depth_grid=[1,2,4] if quick else [1,2,4,8,16,32]
    for metric in ("forward","loss_and_grads"):
        rows=[]
        for d in depth_grid:
            sizes=[34]+[64]*d+[8];fwd,lg,macs,grad_macs,p=_measure_model_case(rng,sizes,64,repeats);r=fwd if metric=="forward" else lg
            rows.append(_summary_row("model_depth",d,r,repeats,macs if metric=="forward" else grad_macs,p,metric=metric));progress("model_depth/"+metric,d,r)
        results[f"depth_{metric}"]=rows;fits.extend(_fit_measurements("model_depth",rows,metric))
    _save_csv(out/"model_depth.csv",results["depth_forward"]+results["depth_loss_and_grads"])
    return fits


def _parameter_arrays(total, rng):
    """Build a small array dict with exactly `total` elements and weights/biases."""
    b1=min(64,max(1,total//1000));b2=min(8,max(1,total//10000))
    weight=total-b1-b2
    side=max(1,int(math.sqrt(weight)));first=side*side;remain=weight-first
    out={"W1":rng.normal(size=(side,side)).astype(np.float64),"b1":rng.normal(size=b1).astype(np.float64)}
    if remain:
        out["W2"]=rng.normal(size=(remain,1)).astype(np.float64)
    out["b2"]=rng.normal(size=b2).astype(np.float64)
    assert sum(x.size for x in out.values())==total
    grads={k:rng.normal(scale=.01,size=v.shape).astype(np.float64) for k,v in out.items()}
    return out,grads


def run_optimizer_experiments(rng,out,repeats,quick,progress,max_p):
    fits=[];p_grid=[10000,100000] if quick else [10000,30000,100000,300000,1000000,3000000,10000000]
    p_grid=[p for p in p_grid if p<=max_p]
    updates=[]
    for name in OPTIMIZER_NAMES:
        group=[]
        for p in p_grid:
            try:
                params,grads=_parameter_arrays(p,rng)
                opt=get_optimizer(name,params,lr=1e-3)
                result=timer(lambda:opt.step(params,grads),repeats)
            except MemoryError:
                print(f"optimizer_updates/{name}: stopped gracefully at P={p} after MemoryError",flush=True);break
            row=_summary_row("optimizer_updates",p,result,repeats,None,p,optimizer=name,
                             ns_per_parameter=result['median_s']*1e9/p)
            group.append(row);updates.append(row);progress("optimizer_updates/"+name,p,result)
        fits.extend(_fit_measurements("optimizer_updates_"+name,group,"update"))
    by_p={p:next((r["median_s"] for r in updates if r['optimizer']=='sgd' and r['varied_value']==p),np.nan) for p in p_grid}
    for row in updates:row["ratio_to_sgd"]=row["median_s"]/by_p[row["varied_value"]] if by_p[row["varied_value"]] else np.nan
    _save_csv(out/"optimizer_updates.csv",updates)

    model=_network([34,64,64,8]);params=model.init_params(23);s=analytic_counts([34,64,64,8]);share_rows=[]
    for b in ([16,64] if quick else [16,64,256]):
        X=rng.normal(size=(b,34));y=rng.integers(0,8,size=b,dtype=np.int64)
        lg=timer(lambda:model.loss_and_grads(X,y,params),repeats)
        for name in OPTIMIZER_NAMES:
            p2={k:v.copy() for k,v in params.items()};grads=model.loss_and_grads(X,y,params)[1];opt=get_optimizer(name,p2,lr=1e-3)
            up=timer(lambda:opt.step(p2,grads),repeats);prediction=OPT_OPS[name]*s['parameters']/(6*b*s['macs'])
            row=_summary_row("optimizer_share",b,up,repeats,b*s['macs'],s['parameters'],optimizer=name,
                loss_and_grads_s=lg['median_s'],share=up['median_s']/lg['median_s'],predicted_share=prediction)
            share_rows.append(row);progress("optimizer_share/"+name,b,up)
    _save_csv(out/"optimizer_share.csv",share_rows)
    return fits


def run_memory_experiments(rng,out,repeats,quick,progress_memory=None):
    rows=[];target=100000 if quick else 1000000
    params,grads=_parameter_arrays(target,rng)
    for name in OPTIMIZER_NAMES:
        gc.collect();tracemalloc.start();base=tracemalloc.get_traced_memory()[0]
        opt=get_optimizer(name,params,lr=1e-3);persistent=sum(a.nbytes for buf in opt.state_buffers for a in buf.values())
        before=tracemalloc.get_traced_memory()[0];tracemalloc.reset_peak();opt.step(params,grads)
        current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
        rows.append({"experiment":"optimizer_memory","varied_value":target,"optimizer":name,"parameters":target,
                     "repeats":1,"median_s":"","q25_s":"","q75_s":"","persistent_state_bytes":persistent,
                     "tracemalloc_persistent_delta_bytes":max(0,before-base),"peak_extra_bytes":max(0,peak-before),
                     "persistent_buffer_multiple":persistent/(8*target),"peak_multiple":max(0,peak-before)/(8*target),
                     "documented_buffers":OPT_CLASSES[name].NUM_STATE_BUFFERS})
        if progress_memory:progress_memory("memory_optimizer/"+name,target,rows[-1])
    _save_csv(out/"memory_optimizer.csv",rows)

    sizes=[1,16,128] if quick else [1,2,4,8,16,32,64,128,256,512,1024,2048,4096]
    model=_network([34,64,64,8]);params_m=model.init_params(1);cache_rows=[]
    expected_sizes=[34,64,64,8]
    for b in sizes:
        X=rng.normal(size=(b,34));gc.collect();tracemalloc.start();base=tracemalloc.get_traced_memory()[0];tracemalloc.reset_peak()
        logits,cache=model.forward(X,params_m);current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
        measured=forward_cache_bytes(cache,include_input=True);expected=expected_cache_bytes(expected_sizes,b,include_input=True)
        cache_rows.append({"experiment":"forward_cache","varied_value":b,"batch_size":b,"repeats":1,
                           "median_s":"","q25_s":"","q75_s":"","measured_unique_bytes":measured,
                           "formula_bytes":expected,"ratio_measured_to_formula":measured/expected,
                           "tracemalloc_current_delta_bytes":max(0,current-base),
                           "tracemalloc_peak_delta_bytes":max(0,peak-base),
                           "cache_keys":";".join(cache.keys())})
        if progress_memory:progress_memory("memory_forward_cache",b,cache_rows[-1])
    _save_csv(out/"memory_forward_cache.csv",cache_rows)


def _limited_timer(fn,repeats,time_cap):
    gc.collect();fn();gc.collect();samples=[]
    for _ in range(repeats):
        t=time.perf_counter();fn();samples.append(time.perf_counter()-t)
        if samples[-1]>time_cap:break
    a=np.asarray(samples)
    return {"repeats":len(a),"median_s":float(np.median(a)),"q25_s":float(np.quantile(a,.25)),
            "q75_s":float(np.quantile(a,.75)),"samples_s":samples,"capped":bool(np.any(a>time_cap))}


def run_tour_experiments(rng,out,repeats,quick,progress,time_cap):
    fits=[];single=[];model=_network([34,64,64,8]);params=model.init_params(5)
    n_grid=[10,20,50] if quick else [10,20,50,100,200,400]
    for n in n_grid:
        coords=generate_instance(n,seed=7000+n);norm=normalize_coords(coords)
        feat,_=extract_step_features(norm,0,0,np.arange(1,n),K=8)
        res=timer(lambda:model.forward(feat[None,:],params),repeats)
        single.append(_summary_row("single_sample_forward",n,res,repeats,None,analytic_counts([34,64,64,8])['parameters']))
        progress("single_sample_forward",n,res)
    _save_csv(out/"single_sample_forward.csv",single)

    build=[]
    for n in n_grid:
        vals=[]
        for j in range(5):
            coords=generate_instance(n,seed=810000+n*10+j)
            tour=solve_nearest_neighbour(coords,start=0) # reference tour is precomputed outside timed region
            vals.append((coords,tour))
        result=timer(lambda:[build_examples(c,t,K=8) for c,t in vals],repeats)
        row=_summary_row("build_examples",n,result,repeats,None,None,instances=5)
        build.append(row);progress("build_examples",n,result)
    _save_csv(out/"tour_build_examples.csv",build)
    fits.extend(_fit_measurements("tour_build_examples",build,"median_of_five_instances"))

    solver_grid=[20,50] if quick else [20,50,100,200,400]
    solver_rows=[]
    for n in solver_grid:
        coords=generate_instance(n,seed=920000+n)
        for label,fn in (("nearest_neighbour",lambda:solve_nearest_neighbour(coords,start=0)),
                         ("nearest_neighbour_plus_2opt",lambda:solve_nn_two_opt(coords,start=0))):
            r=_limited_timer(fn,repeats,time_cap)
            row=_summary_row("reference_solver",n,r,repeats,None,None,solver=label,capped=r['capped'])
            solver_rows.append(row);progress("reference_solver/"+label,n,r)
            if r['capped']:print(f"  per-run time cap {time_cap}s reached; later sizes for {label} will be omitted",flush=True);break
    _save_csv(out/"tour_reference_solvers.csv",solver_rows)

    hk_rows=[];hk_grid=([6,8,10] if quick else list(range(6,14)))
    for n in hk_grid:
        coords=generate_instance(n,seed=930000+n)
        r=_limited_timer(lambda:solve_held_karp(coords,start=0),repeats,time_cap)
        row=_summary_row("held_karp",n,r,repeats,None,None,capped=r['capped'])
        if hk_rows:
            prev=hk_rows[-1];row['growth_ratio']=row['median_s']/prev['median_s']
            row['predicted_n2_2n_ratio']=(n/prev['varied_value'])**2*2**(n-prev['varied_value'])
        else:row['growth_ratio']='';row['predicted_n2_2n_ratio']=''
        hk_rows.append(row);progress("held_karp",n,r)
        if r['capped'] or r['median_s']>time_cap:
            print(f"Held-Karp sweep stopped after n={n} at the per-run cap.",flush=True);break
    _save_csv(out/"tour_held_karp.csv",hk_rows)
    return fits


def _env(args):
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf):np.__config__.show()
    try:commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True,stderr=subprocess.DEVNULL).strip()
    except Exception:commit=None
    ram=None
    try:
        if sys.platform.startswith('linux'):ram=int(os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES'))
        elif sys.platform=='win32':
            import ctypes
            class _MEM(ctypes.Structure):
                _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),('total',ctypes.c_ulonglong),('avail',ctypes.c_ulonglong),('total_page',ctypes.c_ulonglong),('avail_page',ctypes.c_ulonglong),('total_virtual',ctypes.c_ulonglong),('avail_virtual',ctypes.c_ulonglong),('avail_extended',ctypes.c_ulonglong)]
            m=_MEM();m.length=ctypes.sizeof(m)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):ram=int(m.total)
        elif sys.platform=='darwin':
            import subprocess as sp
            ram=int(sp.check_output(['sysctl','-n','hw.memsize']))
    except Exception:ram=None
    return {"date_utc":dt.datetime.now(dt.timezone.utc).isoformat(),"platform":platform.platform(),
            "cpu_model":platform.processor() or None,"logical_core_count":os.cpu_count(),"ram_bytes":ram,
            "python":sys.version,"numpy":np.__version__,"numpy_blas_lapack_info":buf.getvalue(),
            "thread_environment":{k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},
            "git_commit":commit,"arguments":vars(args)}


def _write_table(path,rows):
    if not rows:return
    cols=list(rows[0]);out='| '+' | '.join(cols)+' |\n| '+' | '.join(['---']*len(cols))+' |\n'
    for r in rows:out+='| '+' | '.join(str(r.get(c,'')) for c in cols)+' |\n'
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(out,encoding='utf-8')


def _save_fit_summary(out,fits):
    _save_csv(out/('fit_'+'summary'+'.csv'),fits)
    for name in sorted({f['experiment'] for f in fits}):
        _write_table(out/'tables'/f'{name}_fits.md',[f for f in fits if f['experiment']==name])


def _plot_model_fits(out,files):
    figdir=out/'figures';figdir.mkdir(parents=True,exist_ok=True)
    specs=[('model_batch.csv','varied_value','Batch size','batch_size_scaling.png',1),
           ('model_width.csv','varied_value','Hidden width h','width_scaling.png',2),
           ('model_depth.csv','varied_value','Hidden layers d','depth_scaling.png',1)]
    for fname,xcol,xlabel,png,ref_slope in specs:
        p=out/fname
        if not p.exists():continue
        d=pd.read_csv(p);fig,ax=plt.subplots(figsize=(7,5))
        for metric,color in [('forward','#4477AA'),('loss_and_grads','#EE6677')]:
            q=d[d.metric==metric]
            if q.empty:continue
            ax.loglog(q[xcol],q.median_s,'o-',color=color,label=metric.replace('_',' '))
            fit=log_log_fit(q[xcol],q.median_s);x=np.asarray(q[xcol],float);xx=np.geomspace(x.min(),x.max(),60)
            if np.isfinite(fit['slope']):ax.loglog(xx,np.exp(fit['intercept'])*xx**fit['slope'],'--',color=color,alpha=.8,label=f"fit slope {fit['slope']:.2f}")
            ax.loglog(xx,q.median_s.iloc[0]*(xx/x[0])**ref_slope,':',color=color,alpha=.5,label=f"theory slope {ref_slope}")
        ax.set(xlabel=xlabel,ylabel='Median seconds',title=f'Runtime scaling: {xlabel.lower()}');ax.legend();_finish_fig(fig,figdir/png)


def _finish_fig(fig,path):
    fig.tight_layout();fig.savefig(path,dpi=300,bbox_inches='tight');plt.close(fig)


def make_figures_and_tables(out):
    figdir=out/'figures';tabdir=out/'tables';figdir.mkdir(parents=True,exist_ok=True);tabdir.mkdir(parents=True,exist_ok=True)
    _plot_model_fits(out,None)
    p=out/'optimizer_updates.csv'
    if p.exists():
        d=pd.read_csv(p);fig,ax=plt.subplots(figsize=(8,5))
        for name in OPTIMIZER_NAMES:
            q=d[d.optimizer==name];ax.loglog(q.parameters,q.median_s,'o-',color=OPT_COLORS[name],label=OPT_LABELS[name])
            if len(q)>1:
                f=log_log_fit(q.parameters,q.median_s);xx=np.geomspace(q.parameters.min(),q.parameters.max(),50)
                ax.loglog(xx,np.exp(f['intercept'])*xx**f['slope'],'--',color=OPT_COLORS[name],alpha=.55)
        if not d.empty:
            x=np.geomspace(d.parameters.min(),d.parameters.max(),50);base=d[d.optimizer=='sgd']
            if not base.empty:ax.loglog(x,base.median_s.iloc[0]*(x/base.parameters.iloc[0]),':',color='black',label='theory slope 1')
        ax.set(xlabel='Parameter count P',ylabel='Median seconds per update',title='Optimizer update scaling');ax.legend();_finish_fig(fig,figdir/'optimizer_update_scaling.png')
    p=out/'optimizer_share.csv'
    if p.exists():
        d=pd.read_csv(p);fig,ax=plt.subplots(figsize=(7,5))
        for name in OPTIMIZER_NAMES:
            q=d[d.optimizer==name];ax.plot(q.varied_value,q.share,'o-',color=OPT_COLORS[name],label=OPT_LABELS[name]);ax.plot(q.varied_value,q.predicted_share,':',color=OPT_COLORS[name],alpha=.7)
        ax.set(xscale='log',yscale='log',xlabel='Batch size B',ylabel='Update / loss_and_grads time',title='Optimizer share (dotted: arithmetic prediction)');ax.legend();_finish_fig(fig,figdir/'optimizer_share.png')
    p=out/'memory_optimizer.csv'
    if p.exists():
        d=pd.read_csv(p);fig,ax=plt.subplots(figsize=(8,5));x=np.arange(len(d));
        ax.bar(x-.18,d.persistent_buffer_multiple,width=.36,label='Persistent buffers / (8P)')
        ax.bar(x+.18,d.peak_multiple,width=.36,label='Peak extra / (8P)')
        ax.set_xticks(x,[OPT_LABELS.get(n,n) for n in d.optimizer],rotation=15);ax.set_ylabel('Multiple of one float64 parameter array');ax.set_title('Optimizer memory');ax.legend();_finish_fig(fig,figdir/'optimizer_memory.png')
    p=out/'tour_build_examples.csv'
    if p.exists():
        d=pd.read_csv(p);fig,ax=plt.subplots(figsize=(7,5));ax.loglog(d.varied_value,d.median_s,'o-',label='build_examples')
        if len(d)>1:
            f=log_log_fit(d.varied_value,d.median_s);xx=np.geomspace(d.varied_value.min(),d.varied_value.max(),60);ax.loglog(xx,np.exp(f['intercept'])*xx**f['slope'],'--',label=f"fit slope {f['slope']:.2f}")
            ax.loglog(xx,d.median_s.iloc[0]*(xx/d.varied_value.iloc[0])**2,':',label='reference slope 2')
        ax.set(xlabel='City count n',ylabel='Median seconds for five examples',title='Feature/example construction');ax.legend();_finish_fig(fig,figdir/'tour_build_examples.png')
    p=out/'tour_reference_solvers.csv'
    if p.exists():
        d=pd.read_csv(p);fig,ax=plt.subplots(figsize=(7,5))
        for solver,color in [('nearest_neighbour','#4477AA'),('nearest_neighbour_plus_2opt','#228833')]:
            q=d[d.solver==solver];ax.loglog(q.varied_value,q.median_s,'o-',label=solver.replace('_',' '),color=color)
            if len(q)>1:
                f=log_log_fit(q.varied_value,q.median_s);xx=np.geomspace(q.varied_value.min(),q.varied_value.max(),50)
                ax.loglog(xx,np.exp(f['intercept'])*xx**f['slope'],'--',color=color,alpha=.65,label=f"{solver} fit {f['slope']:.2f}")
                ax.loglog(xx,q.median_s.iloc[0]*(xx/q.varied_value.iloc[0])**2,':',color=color,alpha=.45,label=f"{solver} n² reference")
        ax.set(xlabel='City count n',ylabel='Median seconds',title='Heuristic reference solver timing');ax.legend();_finish_fig(fig,figdir/'tour_solvers.png')
    p=out/'tour_held_karp.csv'
    if p.exists():
        d=pd.read_csv(p);fig,ax=plt.subplots(figsize=(7,5));ax.semilogy(d.varied_value,d.median_s,'o-',label='Held-Karp')
        if len(d)>1:
            f=log_log_fit(d.varied_value,d.median_s);xx=np.geomspace(d.varied_value.min(),d.varied_value.max(),60);ax.semilogy(xx,np.exp(f['intercept'])*xx**f['slope'],'--',label=f"log-log slope {f['slope']:.2f}")
            nref=np.asarray(d.varied_value,dtype=float);first=float(d.median_s.iloc[0]);n0=float(d.varied_value.iloc[0])
            ref=first*(nref/n0)**2*np.exp2(nref-n0)
            ax.semilogy(nref,ref,':',label=r"reference $n^2 2^n$")
        ax.set(xlabel='City count n',ylabel='Median seconds',title='Held-Karp solver timing');ax.legend();_finish_fig(fig,figdir/'held_karp.png')
    p=out/'single_sample_forward.csv'
    if p.exists():
        d=pd.read_csv(p);fig,ax=plt.subplots(figsize=(7,5));ax.plot(d.varied_value,d.median_s,'o-',label='single-sample MLP forward')
        if len(d):ax.axhline(float(d.median_s.iloc[0]),linestyle=':',color='black',label='constant-time reference')
        ax.set(xlabel='City count n',ylabel='Median seconds',title='Fixed-input forward pass vs instance size');ax.legend();_finish_fig(fig,figdir/'single_sample_forward.png')
    for csvpath in out.glob('*.csv'):
        try:rows=pd.read_csv(csvpath).to_dict('records')
        except Exception:continue
        if rows:_write_table(tabdir/(csvpath.stem+'.md'),rows[:300])


def run(args):
    global _RUN_START
    _RUN_START=time.perf_counter();out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=True)
    (out/'tables').mkdir(exist_ok=True);(out/'figures').mkdir(exist_ok=True)
    (out/'environment.json').write_text(json.dumps(_env(args),indent=2),encoding='utf-8')
    rng=np.random.default_rng(args.seed);repeats=3 if args.quick else args.repeats
    quick=args.quick;max_p=min(args.max_p,100000) if quick else args.max_p
    sections={'all':('model','optimizers','memory','tour'),'model':('model',),
              'optimizers':('optimizers',),'memory':('memory',),'tour':('tour',)}[args.section]
    total=0
    if 'model' in sections:total+=(3 if quick else 13)*2+(3 if quick else 7)*2+(3 if quick else 6)*2
    if 'optimizers' in sections:total+=len(OPTIMIZER_NAMES)*(2 if quick else 7)+(2 if quick else 3)*len(OPTIMIZER_NAMES)
    if 'memory' in sections:total+=len(OPTIMIZER_NAMES)+(3 if quick else 13)
    if 'tour' in sections:total+=(3 if quick else 6)*2+(2 if quick else 5)*2+(3 if quick else 8)
    done=0
    def progress(name,val,res):
        nonlocal done
        done+=1;_emit(name,val,res,done,total)
    def progress_memory(name,val,row):
        nonlocal done
        done+=1;elapsed=time.perf_counter()-_RUN_START
        remain=elapsed/max(done,1)*max(total-done,0)
        print(f"{name}: {val}; persistent/peak bytes={row.get('persistent_state_bytes',row.get('measured_unique_bytes',''))}/{row.get('peak_extra_bytes','')}; ETA about {remain:.1f}s",flush=True)
    fits=[]
    if 'model' in sections:fits+=run_model_experiments(rng,out,repeats,quick,progress)
    if 'optimizers' in sections:fits+=run_optimizer_experiments(rng,out,repeats,quick,progress,max_p)
    if 'memory' in sections:run_memory_experiments(rng,out,repeats,quick,progress_memory)
    if 'tour' in sections:fits+=run_tour_experiments(rng,out,repeats,quick,progress,args.time_cap)
    _save_fit_summary(out,fits);make_figures_and_tables(out)
    print(f"Wrote complexity evidence under {out}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--section',choices=['all','model','optimizers','memory','tour'],default='all')
    parser.add_argument('--repeats',type=int,default=30);parser.add_argument('--max-p',type=int,default=10000000)
    parser.add_argument('--seed',type=int,default=0);parser.add_argument('--out-dir',default=None)
    parser.add_argument('--quick',action='store_true');parser.add_argument('--time-cap',type=float,default=20.0)
    args=parser.parse_args()
    if args.repeats<1 or args.max_p<1:parser.error('--repeats and --max-p must be positive')
    if args.out_dir is None:args.out_dir='results/complexity_quick' if args.quick else 'results/complexity'
    run(args)


if __name__=='__main__':main()
