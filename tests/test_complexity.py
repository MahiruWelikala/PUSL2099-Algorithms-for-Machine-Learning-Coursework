import ast
import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.complexity import (analytic_counts, expected_cache_bytes, forward_cache_bytes,
                            linear_time_fit, log_log_fit, timer, _parameter_arrays,
                            run_memory_experiments, run)
from src.mlp import MLP
from src.optimizers import OPTIMIZER_NAMES, get_optimizer


def test_analytic_counts_match_network_parameters():
    sizes=[34,64,64,8];counts=analytic_counts(sizes)
    assert counts=={'macs':6784,'parameters':6920}
    params=MLP(sizes).init_params(4)
    assert sum(v.size for v in params.values())==counts['parameters']


def test_log_and_linear_fits_recover_known_relations():
    x=np.array([1.,2.,4.,8.,16.])
    assert abs(log_log_fit(x,3*x**2)['slope']-2)<1e-9
    assert abs(log_log_fit(x,x)['slope']-1)<1e-9
    rng=np.random.default_rng(51);macs=np.linspace(1000,100000,30)
    a=0.003;b=2.5e-8;y=a+b*macs+rng.normal(0,1e-5,size=macs.size)
    fit=linear_time_fit(macs,y)
    assert abs(fit['intercept']-a)<2e-5 and abs(fit['slope']-b)<1e-10 and fit['r2']>.999


def test_timer_calls_warmup_plus_repeats_and_returns_quantiles():
    calls=[]
    def f():calls.append(1)
    result=timer(f,repeats=3)
    assert len(calls)==4 and result['repeats']==3 and result['median_s']>0
    assert result['q25_s']<=result['median_s']<=result['q75_s']


def test_optimizer_persistent_buffers_have_expected_bytes(tmp_path):
    rng=np.random.default_rng(2);params,grads=_parameter_arrays(100000,rng)
    for name in OPTIMIZER_NAMES:
        opt=get_optimizer(name,params,lr=1e-3);opt.step(params,grads)
        measured=sum(a.nbytes for buffer in opt.state_buffers for a in buffer.values())
        expected=opt.NUM_STATE_BUFFERS*100000*8
        assert abs(measured-expected)<=max(1,expected*.10)


def test_forward_cache_unique_payload_matches_formula():
    sizes=[34,64,64,8];batch=17;model=MLP(sizes);params=model.init_params(0)
    X=np.zeros((batch,34));_,cache=model.forward(X,params)
    assert forward_cache_bytes(cache,include_input=True)==expected_cache_bytes(sizes,batch,True)
    assert forward_cache_bytes(cache,include_input=False)==expected_cache_bytes(sizes,batch,False)


def test_quick_run_isolated_in_tmp_path_and_writes_csvs(tmp_path):
    roots=[Path('results/complexity'),Path('results/complexity_quick')]
    before={str(p) for root in roots if root.exists() for p in root.rglob('*') if p.is_file()}
    args=SimpleNamespace(section='all',repeats=3,max_p=100000,seed=3,out_dir=str(tmp_path),quick=True,time_cap=2.0)
    run(args)
    expected=['model_batch.csv','model_width.csv','model_depth.csv','optimizer_updates.csv',
              'optimizer_share.csv','memory_optimizer.csv','memory_forward_cache.csv',
              'single_sample_forward.csv','tour_build_examples.csv','tour_reference_solvers.csv',
              'tour_held_karp.csv','fit_summary.csv','environment.json']
    for name in expected:assert (tmp_path/name).is_file(),name
    cols=set(__import__('pandas').read_csv(tmp_path/'model_batch.csv').columns)
    assert {'experiment','varied_value','repeats','median_s','q25_s','q75_s','predicted_macs'}<=cols
    after={str(p) for root in roots if root.exists() for p in root.rglob('*') if p.is_file()}
    assert before==after


def test_complexity_imports_are_isolated():
    path=Path('src/complexity.py');source=path.read_text(encoding='utf-8-sig');tree=ast.parse(source)
    stdlib=set(getattr(__import__('sys'),'stdlib_module_names'))
    allowed=stdlib|{'numpy','pandas','matplotlib','src.mlp','src.optimizers','src.data','src.solvers'}
    imported=set()
    for node in ast.walk(tree):
        if isinstance(node,ast.Import):imported.update(alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node,ast.ImportFrom):
            if node.module:imported.add(node.module if node.module.startswith('src.') else node.module.split('.')[0])
    assert imported<=allowed,imported-allowed
    assert 'summary.csv' not in source and 'best_lr' not in source and 'models' not in source
    assert 'src.train' not in source and 'src.rollout' not in source and 'src.plots' not in source
