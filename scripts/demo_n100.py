"""Compact one-instance 100-city demonstration."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from runtime_benchmark import hardware
from src.data import generate_instance,load_given_dataset,load_scaler
from src.mlp import MLP
from src.rollout import rollout_tour,tour_length,nearest_neighbour_tour,DISPLAY
from src.solvers import solve_reference_tour,validate_tour
from src.train import load_model

def main():
 p=argparse.ArgumentParser();p.add_argument('--instance',choices=['given','synthetic'],default='given');p.add_argument('--seed',type=int,default=7);p.add_argument('--optimizer',default=None);p.add_argument('--model-seed',type=int,default=0);a=p.parse_args()
 hardware();cfg=json.loads((ROOT/'results/best_config.json').read_text());opt=a.optimizer or cfg['optimizer'];arch=[34]+cfg['model_config']['hidden']+[8];model=MLP(arch);params=load_model(ROOT/'results/models'/f'tuned_{opt}_seed{a.model_seed}.npz');scaler=load_scaler(ROOT/'results/scaler.json');print(f'Model: {DISPLAY.get(opt,opt)}; seed {a.model_seed}; tuned model')
 if a.instance=='given':
  given=load_given_dataset(ROOT/'data/tsp_data_100_distance_matrix.csv',verbose=False);coords=given.coords;distance=given.dist_matrix
 else:coords=generate_instance(100,a.seed);distance=coords
 r=rollout_tour(coords,params,model,scaler);tour=r['tour'];nn=nearest_neighbour_tour(distance,0);ref=solve_reference_tour(distance,start=0);L=tour_length(distance,tour);NL=tour_length(distance,nn);RL=tour_length(distance,ref)
 print(f'Instance: {a.instance}; cities=100; start=0');print('Tour order (closing edge is last city -> 0):')
 for i in range(0,len(tour),20):print(' '.join(map(str,tour[i:i+20])))
 print(f'Closing edge: {tour[-1]} -> {tour[0]}');print(f'Tour length: {L:.6f}');print(f'Validity: each city once={len(set(tour))==100 and len(tour)==100}; starts at 0={tour[0]==0}; closing edge returns to 0={tour[0]==0}; unique cities={len(set(tour))}');print(f'Nearest-neighbour length: {NL:.6f}');print(f'2-opt reference length: {RL:.6f}');print(f'Gap to reference: {(L-RL)/RL:.6%}');print(f'Paired difference to NN: {(L-NL)/NL:.6%}')
if __name__=='__main__':main()
