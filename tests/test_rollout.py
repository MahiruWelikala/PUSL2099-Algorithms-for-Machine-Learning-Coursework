import json
from pathlib import Path
import numpy as np
from src.data import apply_scaler,build_examples,extract_step_features,generate_instance,load_scaler,normalize_coords
from src.mlp import MLP
from src.rollout import (bootstrap_mean_interval,nearest_neighbour_tour,paired_relative_difference,
                         relative_gap,rollout_tour,tour_length,benchmark_rollout)
from src.solvers import solve_reference_tour,tour_length as slen

def _fixture(K=8):
    m=MLP([4*K+2,5,K]);p=m.init_params(4);s={'K':K,'feature_dim':4*K+2,'continuous_indices':list(range(3*K+2)),'mask_indices':list(range(3*K+2,4*K+2)),'mean':[0.]*(3*K+2),'std':[1.]*(3*K+2)}
    return m,p,s

def test_rollouts_are_valid_including_small_n():
    m,p,s=_fixture()
    for n in (5,10,20,100):
        r=rollout_tour(generate_instance(n,seed=n),p,m,s)
        assert len(r['tour'])==n and len(set(r['tour']))==n and r['tour'][0]==0

def test_candidate_zero_is_nearest_neighbour():
    class Zero:
        def forward(self,x,p):return np.tile(np.arange(8,0,-1,dtype=float),(len(x),1)),{}
    m,p,s=_fixture();model=Zero()
    for seed in range(5):
        c=generate_instance(17,seed);r=rollout_tour(c,p,model,s)
        nn=nearest_neighbour_tour(c);assert r['tour']==nn;assert tour_length(c,r['tour'])==tour_length(c,nn)

def test_teacher_forced_features_equal_build_examples():
    c=generate_instance(13,93);t=solve_reference_tour(c);X,y,skip=build_examples(c,t,K=8)
    norm=normalize_coords(c);seen={t[0]};rows=[];labels=[]
    for i in range(len(t)-1):
        f,cands=extract_step_features(norm,t[i],t[0],[j for j in range(len(t)) if j not in seen],8)
        if t[i+1] in cands:rows.append(f);labels.append(cands.index(t[i+1]))
        seen.add(t[i+1])
    assert skip==0 and np.allclose(X,rows,atol=1e-12,rtol=0) and np.array_equal(y,labels)
    scaler={'K':8,'feature_dim':34,'continuous_indices':list(range(26)),'mask_indices':list(range(26,34)),'mean':[0.]*26,'std':[1.]*26}
    assert np.allclose(apply_scaler(X,scaler),apply_scaler(np.asarray(rows),scaler),atol=1e-12)

def test_padded_slot_mask_and_nonfinite_fallback():
    class Stub:
        def __init__(self,nan=False):self.nan=nan
        def forward(self,x,p):
            z=np.zeros((1,8));z[0,7]=100
            if self.nan:z[0,0]=np.nan
            return z,{}
    c=generate_instance(5,1);m,p,s=_fixture()
    r=rollout_tour(c,p,Stub(),s);assert r['tour'][1] in range(1,5)
    r=rollout_tour(c,p,Stub(True),s);assert r['fallback_steps']==4

def test_metrics_bootstrap_and_hand_arithmetic():
    assert relative_gap(12,10)==.2
    assert paired_relative_difference(11,10)==.1
    ci=bootstrap_mean_interval(np.array([-.1,.1]),seed=5);assert ci==bootstrap_mean_interval(np.array([-.1,.1]),seed=5);assert ci[0]<=0<=ci[1]

def test_given_matrix_is_the_scoring_metric():
    matrix=np.array([[0,10,2],[10,0,3],[2,3,0]],float);coords=np.array([[0,0],[1,0],[0,1]],float);tour=[0,1,2]
    assert tour_length(matrix,tour)==15 and tour_length(coords,tour)!=15

def test_evaluation_seed_range_is_outside_training_generator():
    # Training draws each per-instance seed strictly below 2**31-1.
    from src.rollout import _instance_seed
    assert all(_instance_seed(n,i)>=2**31 for n in (10,20,100) for i in range(50))

def test_benchmark_tiny_writes_expected_csv_and_extrapolation(tmp_path):
    m,p,s=_fixture();rows=benchmark_rollout(m,p,s,[4,5,6],tmp_path,quick=True,time_cap=100)
    assert (tmp_path/'runtime_benchmark.csv').exists()
    text=(tmp_path/'runtime_benchmark.csv').read_text();assert 'milliseconds_per_step' in text and 'extrapolated' in text
    assert any(r['extrapolated'] for r in rows)
