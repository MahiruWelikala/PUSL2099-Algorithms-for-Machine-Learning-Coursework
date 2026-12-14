"""Measure rollout scaling on synthetic instances; full runs are user-run evidence."""
from pathlib import Path
import argparse,json,os,platform,sys,ctypes,csv
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from src.data import load_scaler
from src.mlp import MLP
from src.rollout import benchmark_rollout
from src.train import load_model

def hardware():
    print('Hardware information')
    print('Platform:',platform.platform());print('CPU:',platform.processor() or 'unavailable');print('Logical cores:',os.cpu_count());print('Python:',sys.version.split()[0]);print('NumPy:',np.__version__)
    ram='RAM: unavailable'
    if sys.platform=='win32':
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_=[('dwLength',ctypes.c_ulong),('dwMemoryLoad',ctypes.c_ulong),('ullTotalPhys',ctypes.c_ulonglong),('ullAvailPhys',ctypes.c_ulonglong),('ullTotalPageFile',ctypes.c_ulonglong),('ullAvailPageFile',ctypes.c_ulonglong),('ullTotalVirtual',ctypes.c_ulonglong),('ullAvailVirtual',ctypes.c_ulonglong),('ullAvailExtendedVirtual',ctypes.c_ulonglong)]
        s=MEMORYSTATUSEX();s.dwLength=ctypes.sizeof(s)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):ram=f'RAM: {s.ullTotalPhys/1024**3:.2f} GiB'
    elif sys.platform.startswith('linux'):
        try:ram=f"RAM: {os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES')/1024**3:.2f} GiB"
        except (ValueError,OSError):pass
    elif sys.platform=='darwin':
        import subprocess
        try:ram=f"RAM: {int(subprocess.check_output(['sysctl','-n','hw.memsize']))/1024**3:.2f} GiB"
        except Exception:pass
    print(ram)
    note=ROOT/'results/hardware_note.md'
    if note.exists():print('Hardware note:');print('\n'.join(note.read_text(encoding='utf-8').splitlines()[:8]))

def main():
    p=argparse.ArgumentParser();p.add_argument('--max-n',type=int,default=100000);p.add_argument('--time-cap',type=float,default=300);p.add_argument('--repeats',type=int,default=3);p.add_argument('--quick',action='store_true');a=p.parse_args()
    hardware();cfg=json.loads((ROOT/'results/best_config.json').read_text());arch=[34]+cfg['model_config']['hidden']+[8];model=MLP(arch);params=load_model(ROOT/'results/models'/f"tuned_{cfg['optimizer']}_seed0.npz");scaler=load_scaler(ROOT/'results/scaler.json')
    sizes=[100,200,500,1000,2000] if a.quick else [n for n in [100,200,500,1000,2000,5000,10000,20000,50000,100000] if n<=a.max_n]
    out=ROOT/('results/runtime_quick' if a.quick else 'results/runtime');print('Timing only rollout; instance generation, model loading, and validity check are outside the timer.')
    rows=benchmark_rollout(model,params,scaler,sizes,out,a.quick,a.repeats,a.time_cap)
    env={'platform':platform.platform(),'cpu_model':platform.processor() or None,'logical_cores':os.cpu_count(),'python':sys.version,'numpy':np.__version__,'quick':a.quick,'sizes':sizes}
    (out/'environment.json').write_text(json.dumps(env,indent=2),encoding='utf-8')
    print('n, seconds, ms/step, ratio previous, n^2 ratio, log-log slope')
    for r in rows:print(r['n'],r['seconds'],r['milliseconds_per_step'],r['ratio_previous'],r['n_squared_ratio'],r['log_log_slope'],('EXTRAPOLATION' if r['extrapolated'] else ''))
if __name__=='__main__':main()
