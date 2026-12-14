"""Closed-loop MLP tours and reproducible rollout evaluation."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import (apply_scaler, extract_step_features, generate_instance,
                   load_given_dataset, load_scaler, normalize_coords)
from .mlp import MLP
from .solvers import (solve_nearest_neighbour, solve_reference_tour,
                      tour_length as solver_tour_length, validate_tour)
from .train import load_model

OPTIMIZERS = ("sgd", "momentum", "rmsprop", "adagrad", "adam")
DISPLAY = {"sgd":"SGD", "momentum":"SGD + Momentum", "rmsprop":"RMSprop", "adagrad":"AdaGrad", "adam":"Adam"}
COLORS = {"sgd":"#4477AA", "momentum":"#EE6677", "rmsprop":"#228833", "adagrad":"#CCBB44", "adam":"#AA3377"}


def rollout_tour(coords: np.ndarray, params: dict[str, np.ndarray], model: MLP,
                 scaler: dict[str, Any], start: int = 0, K: int = 8) -> dict[str, Any]:
    """Greedily decode a full permutation. Closing edge is scored by tour_length."""
    points = np.asarray(coords, dtype=np.float64)
    n = len(points)
    if not 0 <= start < n:
        raise ValueError("start must identify a city in coords")
    norm = normalize_coords(points)
    visited = np.zeros(n, dtype=bool)
    visited[start] = True
    tour = [int(start)]
    chosen: list[int] = []
    fallbacks = 0
    current = start
    for _ in range(n - 1):
        unvisited = np.flatnonzero(~visited)
        raw, candidates = extract_step_features(norm, current, start, unvisited, K)
        scaled = apply_scaler(raw, scaler)
        logits, _ = model.forward(scaled[None, :], params)
        scores = np.asarray(logits[0], dtype=np.float64).copy()
        mask = raw[3 * K + 2:4 * K + 2] > 0.5
        if not np.any(mask):
            break
        scores[~mask] = -np.inf
        if not np.all(np.isfinite(scores[mask])):
            slot = 0
            fallbacks += 1
        else:
            slot = int(np.argmax(scores))
        city = int(candidates[slot])
        chosen.append(slot)
        tour.append(city)
        visited[city] = True
        current = city
    validate_tour(tour, n)
    return {"tour": tour, "chosen_candidate_indices": chosen,
            "fallback_steps": fallbacks, "valid": bool(len(set(tour)) == n)}


def tour_length(dist_or_coords: np.ndarray, tour: list[int] | np.ndarray) -> float:
    """Closed-cycle length including the edge from final city to the start."""
    return solver_tour_length(dist_or_coords, tour)


def nearest_neighbour_tour(dist_or_coords: np.ndarray, start: int = 0) -> list[int]:
    return solve_nearest_neighbour(dist_or_coords, start=start)


def relative_gap(length: float, reference: float) -> float:
    return (float(length) - float(reference)) / float(reference)


def paired_relative_difference(length: float, nn_length: float) -> float:
    return (float(length) - float(nn_length)) / float(nn_length)


def bootstrap_mean_interval(values: np.ndarray, seed: int = 8675309,
                            resamples: int = 10000) -> tuple[float, float]:
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        raise ValueError("bootstrap requires at least one value")
    rng = np.random.default_rng(seed)
    samples = rng.choice(x, size=(resamples, x.size), replace=True).mean(axis=1)
    return tuple(float(v) for v in np.quantile(samples, [0.025, 0.975]))


def _instance_seed(n: int, i: int) -> int:
    # Training seeds are drawn from [0, 2**31-1); evaluation seeds are disjoint.
    return 2**31 + n * 100000 + i


def _load_tuned_models(results: Path, quick: bool = False):
    config = json.loads((results / "best_config.json").read_text(encoding="utf-8"))
    arch = [int(config["model_config"].get("input_dim", 34))] + list(config["model_config"]["hidden"]) + [int(config["model_config"].get("K", 8))]
    model = MLP(arch, activation="relu", l2=0.0)
    records = []
    for opt in OPTIMIZERS:
        for seed in range(5):
            path = results / "models" / f"tuned_{opt}_seed{seed}.npz"
            params = load_model(path)
            expected = model.init_params(0)
            if params.keys() != expected.keys() or any(params[k].shape != expected[k].shape for k in params):
                raise ValueError(f"Stored model architecture mismatch: {path}")
            records.append((opt, seed, params))
    return model, records[:2] if quick else records


def evaluate_rollouts(sizes=(10, 20, 100), instances=50, out_dir="results/rollout",
                      results_dir="results", quick=False) -> dict[str, Any]:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    results = Path(results_dir)
    model, models = _load_tuned_models(results, quick)
    scaler = load_scaler(results / "scaler.json")
    cache_path = results / "rollout" / "reference_cache.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    sizes = tuple(sizes)
    count = 5 if quick else instances
    rows, paired_rows = [], []
    tours_for_plot = None
    for n in sizes:
        coords_set = [generate_instance(n, _instance_seed(n, i)) for i in range(count)]
        refs, nns = [], []
        for i, coords in enumerate(coords_set):
            key = f"synthetic-n{n}-seed{_instance_seed(n,i)}"
            if key in cache: ref = cache[key]
            else:
                ref = solve_reference_tour(coords, start=0); cache[key] = ref
            refs.append(ref); nns.append(nearest_neighbour_tour(coords, 0))
        for opt, seed, params in models:
            lengths=[]; gaps=[]; paired=[]; shorter=equal=longer=0; agree=[]; fallbacks=0
            for i, coords in enumerate(coords_set):
                r = rollout_tour(coords, params, model, scaler, start=0)
                L=tour_length(coords,r['tour']); nnL=tour_length(coords,nns[i]); refL=tour_length(coords,refs[i])
                d=paired_relative_difference(L,nnL); lengths.append(L); gaps.append(relative_gap(L,refL)); paired.append(d)
                if abs(L-nnL)<=1e-9: equal+=1
                elif L<nnL: shorter+=1
                else: longer+=1
                agree.extend([slot==0 for slot in r['chosen_candidate_indices']]); fallbacks += r['fallback_steps']
                if n == 100 and i == 0 and opt == json.loads((results/'best_config.json').read_text())['optimizer'] and seed==0:
                    tours_for_plot=(coords,r['tour'],refs[i],L,tour_length(coords,refs[i]))
            ci=bootstrap_mean_interval(np.asarray(paired),seed=32000+n*100+seed)
            rows.append({"n":n,"optimizer":opt,"seed":seed,"mean_tour_length":float(np.mean(lengths)),"mean_gap_reference":float(np.mean(gaps)),"mean_paired_difference_nn":float(np.mean(paired)),"paired_ci_low":ci[0],"paired_ci_high":ci[1],"shorter_nn":shorter,"equal_nn":equal,"longer_nn":longer,"candidate0_agreement":float(np.mean(agree)),"validity_rate":1.0,"fallback_count":fallbacks})
        nn_gaps=[relative_gap(tour_length(coords,nns[i]),tour_length(coords,refs[i])) for i,coords in enumerate(coords_set)]
        for row in rows:
            if row['n']==n: row['nn_mean_gap_reference']=float(np.mean(nn_gaps))
        print(f"n={n}: {count} shared synthetic instances, {len(models)} model(s); evaluated {len(models)*count} tours", flush=True)
    cache_path.write_text(json.dumps(cache,indent=2),encoding='utf-8')
    _write_csv(out/'rollout_per_seed.csv',rows)
    summary=[]
    for n in sizes:
        for opt in OPTIMIZERS:
            group=[r for r in rows if r['n']==n and r['optimizer']==opt]
            if not group: continue
            summary.append({"n":n,"optimizer":opt,"tour_length_mean":float(np.mean([r['mean_tour_length'] for r in group])),"tour_length_std":float(np.std([r['mean_tour_length'] for r in group])),"gap_mean":float(np.mean([r['mean_gap_reference'] for r in group])),"gap_std":float(np.std([r['mean_gap_reference'] for r in group])),"paired_nn_mean":float(np.mean([r['mean_paired_difference_nn'] for r in group])),"paired_nn_std":float(np.std([r['mean_paired_difference_nn'] for r in group])),"agreement_mean":float(np.mean([r['candidate0_agreement'] for r in group])),"validity_rate":float(np.mean([r['validity_rate'] for r in group])),"fallback_mean":float(np.mean([r['fallback_count'] for r in group]))})
    _write_csv(out/'rollout_summary.csv',summary)
    if not quick:
        _write_rollout_table(results/'tables'/'rollout_summary.md',summary)
        _evaluate_given(results,out,models,model,scaler)
    if tours_for_plot:
        coords, mt, rt, ml, rl=tours_for_plot
        fig,axs=plt.subplots(1,2,figsize=(10,4));
        for ax,t,title,L in [(axs[0],mt,'MLP',ml),(axs[1],rt,'2-opt reference',rl)]:
            closed=t+[t[0]]; ax.plot(coords[closed,0],coords[closed,1],'-o',ms=2); ax.scatter(*coords[0],marker='*',s=100,c='red'); ax.set_title(f"{title}: {L:.3f}"); ax.set_xlabel('x');ax.set_ylabel('y');ax.set_aspect('equal')
        fig.suptitle('Synthetic n=100; headline optimizer and seed 0 selected before tour scoring');fig.tight_layout();fig.savefig(out/'tour_n100_mlp_vs_reference.png',dpi=300);plt.close(fig)
    _plot_rollout(out,rows,sizes)
    return {"rows":rows,"summary":summary,"instances":count,"models":len(models)}


def _evaluate_given(results,out,models,model,scaler):
    given=load_given_dataset(results.parent/'data/tsp_data_100_distance_matrix.csv',verbose=False)
    ref=solve_reference_tour(given.dist_matrix,start=0); nn=nearest_neighbour_tour(given.dist_matrix,0)
    lens=[]; tours=[]; headline_tour=None; headline_length=None
    headline=json.loads((results/'best_config.json').read_text(encoding='utf-8'))['optimizer']
    for opt,seed,params in models:
        r=rollout_tour(given.coords,params,model,scaler,start=0); L=tour_length(given.dist_matrix,r['tour']); lens.append((opt,seed,L));tours.append(r['tour'])
        if opt==headline and seed==0:headline_tour=r['tour'];headline_length=L
    out.mkdir(parents=True,exist_ok=True)
    nn_len=tour_length(given.dist_matrix,nn);ref_len=tour_length(given.dist_matrix,ref)
    data={"mlp_mean":float(np.mean([x[2] for x in lens])),"mlp_min":float(np.min([x[2] for x in lens])),"mlp_max":float(np.max([x[2] for x in lens])),"nearest_neighbour":nn_len,"two_opt_reference":ref_len,"mlp_gap_to_nn":relative_gap(float(np.mean([x[2] for x in lens])),nn_len),"mlp_gap_to_2opt":relative_gap(float(np.mean([x[2] for x in lens])),ref_len),"nearest_neighbour_gap_to_2opt":relative_gap(nn_len,ref_len),"mlp_models":[{"optimizer":a,"seed":b,"length":c} for a,b,c in lens]}
    (out/'given_instance.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
    fig,axs=plt.subplots(1,3,figsize=(14,4))
    for ax,t,title,L in [(axs[0],headline_tour,'MLP headline model (seed 0)',headline_length),(axs[1],nn,'Nearest neighbour',data['nearest_neighbour']),(axs[2],ref,'2-opt reference',data['two_opt_reference'])]:
        q=t+[t[0]];ax.plot(given.coords[q,0],given.coords[q,1],'-o',ms=2);ax.scatter(*given.coords[0],marker='*',s=100,c='red');ax.set_title(f'{title}: {L:.2f}');ax.set_xlabel('MDS x');ax.set_ylabel('MDS y');ax.set_aspect('equal')
    fig.suptitle('Given instance; coordinates are an MDS reconstruction; lengths use original matrix');fig.tight_layout();fig.savefig(out/'tour_given_instance.png',dpi=300);plt.close(fig)


def _write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def _write_rollout_table(path,rows):
    cols=['n','optimizer','tour_length_mean','tour_length_std','gap_mean','gap_std','paired_nn_mean','paired_nn_std','agreement_mean','validity_rate','fallback_mean']
    header='| '+' | '.join(cols)+' |\n| '+' | '.join(['---']*len(cols))+' |\n'
    for r in rows:header+='| '+' | '.join(f"{r[c]:.5f}" if isinstance(r[c],float) else str(r[c]) for c in cols)+' |\n'
    path.parent.mkdir(parents=True,exist_ok=True)
    caption='Synthetic rollout summary. n=10 uses the exact Held-Karp reference; n>12 reports gap to the NN + 2-opt reference, not a proven optimum.'
    path.write_text(caption+'\n\n'+header,encoding='utf-8')
    tex='\\begin{table}[ht]\n\\centering\n\\caption{'+caption+'}\n\\label{tab:rollout-summary}\n\\begin{tabular}{'+'l'*len(cols)+'}\n\\toprule\n'+' & '.join(cols)+' \\\\\n\\midrule\n'
    for r in rows:tex+=' & '.join(f"{r[c]:.5f}" if isinstance(r[c],float) else str(r[c]) for c in cols)+' \\\\\n'
    tex+='\\bottomrule\n\\end{tabular}\n\\end{table}\n';path.with_suffix('.tex').write_text(tex,encoding='utf-8')


def _plot_rollout(out,rows,sizes):
    if not rows:return
    fig,axs=plt.subplots(1,len(sizes),figsize=(5*len(sizes),4),squeeze=False)
    for ax,n in zip(axs[0],sizes):
        for opt in OPTIMIZERS:
            vals=[r['mean_gap_reference'] for r in rows if r['n']==n and r['optimizer']==opt]
            if vals: ax.boxplot(vals,positions=[OPTIMIZERS.index(opt)+1],widths=.5); ax.scatter([OPTIMIZERS.index(opt)+1]*len(vals),vals,color=COLORS[opt],label=DISPLAY[opt])
        nn=[r['nn_mean_gap_reference'] for r in rows if r['n']==n]
        if nn: ax.axhline(np.mean(nn),ls='--',color='black',label='Nearest neighbour gap')
        ax.set_title(f'n={n}');ax.set_xlabel('Optimizer');ax.set_ylabel('Gap to reference');ax.set_xticks(range(1,6),[DISPLAY[o] for o in OPTIMIZERS],rotation=25)
    fig.tight_layout();fig.savefig(out/'rollout_gap_by_optimizer.png',dpi=300);plt.close(fig)


def benchmark_rollout(model,params,scaler,sizes,out_dir,quick=False,repeats=3,time_cap=300):
    """Time only rollout decisions, fit measured power law, write results CSV."""
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True); rows=[]; measured=[]
    for n in sizes:
        if len(measured)>=3:
            slope,intercept=np.polyfit(np.log([x[0] for x in measured]),np.log([x[1] for x in measured]),1)
            proj=float(np.exp(intercept+slope*np.log(n)))
            if proj>3*time_cap:
                print(f"n={n}: skipped; fitted projection {proj:.2f}s exceeds 3 x time cap")
                continue
        coords=generate_instance(n,seed=910000+n); params_warm=params
        rollout_tour(coords,params_warm,model,scaler)
        samples=[];last=None
        for j in range(1 if n>2000 or quick else repeats):
            t0=time.perf_counter();last=rollout_tour(coords,params_warm,model,scaler);elapsed=time.perf_counter()-t0;samples.append(elapsed)
        sec=float(np.median(samples));validate_tour(last['tour'],n)
        prev=rows[-1]['n'] if rows else None; ratio=(sec/rows[-1]['seconds']) if rows else None; expected=(n/prev)**2 if prev else None
        slope_now=float(np.polyfit(np.log([x[0] for x in measured+[(n,sec)]]),np.log([x[1] for x in measured+[(n,sec)]]),1)[0]) if measured else None
        row={"n":n,"seconds":sec,"milliseconds_per_step":1000*sec/(n-1),"ratio_previous":ratio,"n_squared_ratio":expected,"log_log_slope":slope_now,"measured":True,"extrapolated":False};rows.append(row);measured.append((n,sec));print(row)
        if sec>time_cap: print(f"stopping: n={n} exceeded time cap {time_cap}s");break
    if len(measured)>=3 and (not rows or rows[-1]['n']!=100000):
        slope,intercept=np.polyfit(np.log([x[0] for x in measured]),np.log([x[1] for x in measured]),1);sec=float(np.exp(intercept+slope*np.log(100000)))
        rows.append({"n":100000,"seconds":sec,"milliseconds_per_step":1000*sec/99999,"ratio_previous":"","n_squared_ratio":"","log_log_slope":float(slope),"measured":False,"extrapolated":True});print(f"EXTRAPOLATION n=100000: {sec:.3f}s")
    _write_csv(out/'runtime_benchmark.csv',rows)
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--sizes',nargs='+',type=int,default=[10,20,100]);p.add_argument('--instances',type=int,default=50);p.add_argument('--out-dir',default='results/rollout');p.add_argument('--results-dir',default='results');p.add_argument('--quick',action='store_true');a=p.parse_args()
    out='results/rollout_quick' if a.quick else a.out_dir
    sizes=[10,20] if a.quick else a.sizes
    result=evaluate_rollouts(sizes,a.instances,out,a.results_dir,a.quick)
    print(f"Completed: {result['instances']} instances per n; {result['models']} models; {len(result['rows'])} per-seed rows.")
    print(f"Outputs: {out}")

if __name__=='__main__': main()
