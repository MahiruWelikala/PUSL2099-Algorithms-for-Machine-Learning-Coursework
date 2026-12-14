"""Generate figures and plain Markdown/LaTeX tables from recorded results."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .optimizers import SGD,SGDMomentum,RMSprop,AdaGrad,Adam

OPTIMIZERS=('sgd','momentum','rmsprop','adagrad','adam')
DISPLAY={'sgd':'SGD','momentum':'SGD + Momentum','rmsprop':'RMSprop','adagrad':'AdaGrad','adam':'Adam'}
COLORS={'sgd':'#4477AA','momentum':'#EE6677','rmsprop':'#228833','adagrad':'#CCBB44','adam':'#AA3377'}

def convergence_measures(train_loss,val_loss):
    """1-based first train loss <= 1.1*final; 1-based argmin validation loss."""
    tr=np.asarray(train_loss,dtype=float);vl=np.asarray(val_loss,dtype=float)
    if not tr.size or not vl.size:return None,None
    threshold=1.1*tr[-1]
    within=next((i+1 for i,v in enumerate(tr) if v<=threshold),None)
    return within,int(np.argmin(vl)+1)

def reference_cross_entropy(train_counts, eval_counts):
    train_counts={int(k):int(v) for k,v in train_counts.items()}; eval_counts={int(k):int(v) for k,v in eval_counts.items()}
    total=sum(train_counts.values()); n=sum(eval_counts.values())
    return float(-sum(c/n*np.log(train_counts.get(k,0)/total) for k,c in eval_counts.items() if c))

def _read_runs(results):
    rec=[]
    for p in sorted((results/'raw').glob('*.json')):
        d=json.loads(p.read_text(encoding='utf-8'));cfg=d.get('config',{})
        if cfg.get('experiment') not in ('tuned','same_lr'):continue
        rec.append((cfg,d['history']))
    return rec

def _mean_band(ax,records,key,label,color):
    curves=[np.asarray(h[key],float) for c,h in records if h.get(key)]
    if not curves:return
    n=min(map(len,curves)); a=np.vstack([x[:n] for x in curves]);x=np.arange(1,n+1)
    m=a.mean(axis=0);s=a.std(axis=0)
    ax.plot(x,m,label=label,color=color);ax.fill_between(x,m-s,m+s,color=color,alpha=.18)

def _finish(fig,path):
    path.parent.mkdir(parents=True,exist_ok=True);fig.tight_layout();fig.savefig(path,dpi=300,bbox_inches='tight');plt.close(fig)

def training_figures(results,out):
    info=json.loads((results/'dataset_info.json').read_text(encoding='utf-8'))
    train_counts=info['class_distribution_per_split']['train'];val_counts=info['class_distribution_per_split']['val']
    test_counts=info['class_distribution_per_split']['test'];major_label=str(info.get('majority_training_class',0))
    major_val=float(info['class_distribution_per_split']['val'].get(major_label,0))/sum(info['class_distribution_per_split']['val'].values())
    major_test=float(info['class_distribution_per_split']['test'].get(major_label,0))/sum(info['class_distribution_per_split']['test'].values())
    for exp,prefix in [('tuned',''),('same_lr','same_lr_')]:
        runs=_read_runs(results)
        for key,title,ylabel,logy,ref in [('train_loss','Training loss','Running mean training loss per epoch',False,reference_cross_entropy(train_counts,train_counts)),('train_loss','Training loss (log scale)','Running mean training loss per epoch',True,reference_cross_entropy(train_counts,train_counts)),('val_loss','Validation loss','Validation cross-entropy per epoch',False,reference_cross_entropy(train_counts,val_counts))]:
            fig,ax=plt.subplots(figsize=(8,5))
            for opt in OPTIMIZERS:
                rs=[(c,h) for c,h in runs if c.get('experiment')==exp and c.get('optimizer')==opt]
                _mean_band(ax,rs,key,DISPLAY[opt],COLORS[opt])
            ref_label='Training-frequency reference (not a trained model)' if key=='val_loss' else 'Training-frequency reference'
            ax.axhline(ref,ls='--',color='black',label=ref_label)
            ax.set(xlabel='Epoch',ylabel=ylabel,title=f'{title}: {exp}');
            if logy:ax.set_yscale('log')
            ax.legend(); name=('loss_vs_epochs_logy.png' if logy else 'loss_vs_epochs.png') if key=='train_loss' else 'val_loss_vs_epochs.png'
            _finish(fig,out/(prefix+name))
        for metric,labels in [('acc',('val_acc','test_acc')),('bal_acc',('val_bal_acc','test_bal_acc'))]:
            fig,axs=plt.subplots(1,2,figsize=(12,4))
            for ax,key,title,base_counts,base in zip(axs,labels,('Validation','Test'),(info['class_distribution_per_split']['val'],test_counts),(major_val,major_test)):
                for opt in OPTIMIZERS:
                    _mean_band(ax,[(c,h) for c,h in runs if c.get('experiment')==exp and c.get('optimizer')==opt],key,DISPLAY[opt],COLORS[opt])
                if metric=='acc':ax.axhline(base,ls='--',color='black',label='Training majority-class baseline')
                else:ax.axhline(1/len(base_counts),ls='--',color='black',label='Balanced baseline: 1/classes present')
                ax.set(xlabel='Epoch',ylabel='Accuracy',title=title);ax.legend(fontsize=8)
            _finish(fig,out/(prefix+('accuracy_vs_epochs.png' if metric=='acc' else 'balanced_accuracy_vs_epochs.png')))
    # Time per epoch, means computed from the per-epoch raw records.
    runs=_read_runs(results);fig,ax=plt.subplots(figsize=(8,5));xs=np.arange(len(OPTIMIZERS));grad=[];upd=[];errs=[]
    for opt in OPTIMIZERS:
        ts=[np.mean(h['grad_time'])*1000 for c,h in runs if c.get('experiment')=='tuned' and c.get('optimizer')==opt]
        us=[np.mean(h['update_time'])*1000 for c,h in runs if c.get('experiment')=='tuned' and c.get('optimizer')==opt]
        grad.append(np.mean(ts));upd.append(np.mean(us));errs.append(np.std(np.asarray(ts)+np.asarray(us)))
    for i,opt in enumerate(OPTIMIZERS):
        base=COLORS[opt]
        ax.bar(i,grad[i],color=base,label=DISPLAY[opt]+' gradient')
        ax.bar(i,upd[i],bottom=grad[i],color=base,alpha=.42,label=DISPLAY[opt]+' update')
    ax.errorbar(xs,np.array(grad)+upd,yerr=errs,fmt='none',ecolor='black',capsize=4)
    ax.set_xticks(xs,[DISPLAY[o] for o in OPTIMIZERS]);ax.set_ylabel('Milliseconds per epoch');ax.set_title('Tuned optimizer timing');ax.legend(fontsize=8,ncol=2);_finish(fig,out/'time_per_epoch.png')
    # Final accuracy paired experiment view.
    fig,ax=plt.subplots(figsize=(9,5));width=.36
    for i,opt in enumerate(OPTIMIZERS):
        for j,exp in enumerate(('tuned','same_lr')):
            vals=[h['test_acc'][-1] for c,h in runs if c.get('optimizer')==opt and c.get('experiment')==exp and h.get('test_acc')]
            x=i+(j-.5)*width
            if vals:ax.bar(x,np.mean(vals),width,yerr=np.std(vals),color=COLORS[opt],alpha=.95 if j==0 else .55,capsize=3,label=DISPLAY[opt] if j==0 else None);ax.scatter([x]*len(vals),vals,color='black',s=14,zorder=3)
    ax.axhline(major_test,ls='--',color='black',label='Majority baseline');ax.set_xticks(range(5),[DISPLAY[o] for o in OPTIMIZERS]);ax.set_ylabel('Final test accuracy');ax.set_title('Final accuracy: tuned and same learning rate');ax.legend();_finish(fig,out/'final_accuracy_bar.png')
    _lr_sweep(results,out)

def _lr_sweep(results,out):
    p=results/'lr_sweep.csv'
    if not p.exists():print('Skipping learning-rate sweep figures: results/lr_sweep.csv is missing.');return
    df=pd.read_csv(p);best=json.loads((results/'best_lr.json').read_text())['learning_rates'];fig,axs=plt.subplots(1,2,figsize=(12,4))
    for opt in OPTIMIZERS:
        d=df[df.optimizer==opt].groupby('lr').agg(acc=('final_val_acc','mean'),loss=('final_val_loss','mean'),div=('diverged','max')).sort_index()
        for ax,key,title in zip(axs,('acc','loss'),('Validation accuracy','Validation loss')):
            ax.plot(d.index,d[key],marker='o',color=COLORS[opt],label=DISPLAY[opt]);ax.scatter(d.index[d['div'].astype(bool)],d[key][d['div'].astype(bool)],marker='x',s=65,color=COLORS[opt]);ax.axvline(best[opt],ls=':',color=COLORS[opt],alpha=.7)
            ax.set_xscale('log');ax.set_xlabel('Learning rate');ax.set_ylabel(title);ax.set_title(title)
    axs[0].legend();_finish(fig,out/'lr_sweep.png')

def _fmt_mean_std(mean,std):return f"{float(mean):.4f} $\\pm$ {float(std):.4f}"
def write_tables(results,tables):
    tables.mkdir(parents=True,exist_ok=True);df=pd.read_csv(results/'summary.csv');rows=[]
    for (exp,opt),g in df.groupby(['experiment','optimizer']):
        rows.append({'experiment':exp,'optimizer':DISPLAY.get(opt,opt),'lr':f"{g.lr.mean():g}",'test accuracy':_fmt_mean_std(g.final_test_acc.mean(),g.final_test_acc.std(ddof=1)),'balanced test accuracy':_fmt_mean_std(g.final_test_bal_acc.mean(),g.final_test_bal_acc.std(ddof=1)),'final training loss':f"{g.final_train_loss.mean():.4f}",'final validation loss':f"{g.final_val_loss.mean():.4f}"})
    info=json.loads((results/'dataset_info.json').read_text(encoding='utf-8'))
    _write_table(tables,'main_results',rows,f"Majority-class test baseline: {info['majority_class_baseline_test_accuracy']:.4f} (from dataset_info.json).")
    runs=_read_runs(results);cr=[]
    for opt in OPTIMIZERS:
        rr=[]
        for c,h in runs:
            if c['experiment']=='tuned' and c['optimizer']==opt:
                within,epmin=convergence_measures(h['train_loss'],h['val_loss']);rr.append((within,epmin,min(h['val_loss']),h['val_loss'][-1]))
        if rr:cr.append({'optimizer':DISPLAY[opt],'train within 10% (epoch)':_mean_std([x[0] for x in rr]),'minimum val epoch':_mean_std([x[1] for x in rr]),'minimum val loss':_mean_std([x[2] for x in rr]),'final val loss':_mean_std([x[3] for x in rr])})
    _write_table(tables,'convergence',cr,'Post-hoc diagnostics; not used for learning-rate selection.')
    optmap={'sgd':SGD,'momentum':SGDMomentum,'rmsprop':RMSprop,'adagrad':AdaGrad,'adam':Adam};tr=[]
    for o in OPTIMIZERS:
        g=df[(df.experiment=='tuned')&(df.optimizer==o)];grad=g.mean_grad_time.mean()*1000;upd=g.mean_update_time.mean()*1000;tr.append({'optimizer':DISPLAY[o],'epoch ms':f"{g.mean_epoch_time.mean()*1000:.3f}",'gradient ms':f'{grad:.3f}','update ms':f'{upd:.3f}','update/gradient':f'{upd/grad:.4f}','state buffers':str(optmap[o].NUM_STATE_BUFFERS)})
    _write_table(tables,'timing',tr,'Timing values are hardware-dependent.')
    sweep=pd.read_csv(results/'lr_sweep.csv');best=json.loads((results/'best_lr.json').read_text())['learning_rates'];lrrows=[]
    for o in OPTIMIZERS:
        d=sweep[sweep.optimizer==o].groupby('lr').final_val_acc.mean().sort_values(ascending=False); top=list(d.items())[:2]
        lrrows.append({'optimizer':DISPLAY[o],'chosen lr':f"{best[o]:g}",'top learning rates':', '.join(f'{x:g}' for x,v in top),'top mean accuracy':', '.join(f'{v:.4f}' for x,v in top),'difference':f'{abs(top[0][1]-top[1][1]):.4f}' if len(top)>1 else 'n/a'})
    _write_table(tables,'lr_sweep_summary',lrrows,'Top two mean validation accuracies; selected rate from the saved sweep decision.')

def _mean_std(v):
    a=np.asarray(v,float);return _fmt_mean_std(a.mean(),a.std(ddof=1) if len(a)>1 else 0)
def _write_table(folder,name,rows,caption):
    if not rows:return
    cols=list(rows[0]);md='| '+' | '.join(cols)+' |\n| '+' | '.join(['---']*len(cols))+' |\n'
    for r in rows:md+='| '+' | '.join(str(r[c]) for c in cols)+' |\n'
    (folder/f'{name}.md').write_text(caption+'\n\n'+md,encoding='utf-8')
    tex='\\begin{table}[ht]\n\\centering\n\\caption{'+caption+'}\n\\label{tab:'+name.replace('_','-')+'}\n\\begin{tabular}{'+'l'*len(cols)+'}\n\\toprule\n'+' & '.join(cols)+' \\\\\n\\midrule\n'
    for r in rows:tex+=' & '.join(str(r[c]).replace('$','') for c in cols)+' \\\\\n'
    tex+='\\bottomrule\n\\end{tabular}\n\\end{table}\n';(folder/f'{name}.tex').write_text(tex,encoding='utf-8')

def runtime_figures(results,out,tables):
    p=results/'runtime'/'runtime_benchmark.csv'
    if not p.exists():print('Skipping runtime figures: results/runtime/runtime_benchmark.csv is missing.');return
    d=pd.read_csv(p);meas=d[d.measured.astype(str).str.lower().isin(['true','1'])];extra=d[~d.index.isin(meas.index)]
    fig,ax=plt.subplots(figsize=(7,5));ax.loglog(meas.n,meas.seconds,'o-',label='Measured')
    if len(meas)>=2:
        slope,inter=np.polyfit(np.log(meas.n),np.log(meas.seconds),1);x=np.geomspace(meas.n.min(),max(meas.n.max(),100000),100);ax.loglog(x,np.exp(inter)*x**slope,'--',label=f'Power fit (slope {slope:.2f})');ax.loglog(x,meas.seconds.iloc[0]*(x/meas.n.iloc[0])**2,':',label='n² reference')
    if len(extra):ax.scatter(extra.n,extra.seconds,marker='^',label='Extrapolation')
    ax.set(xlabel='Number of cities n',ylabel='Rollout seconds',title='Closed-loop rollout scaling');ax.legend();_finish(fig,out/'runtime_scaling.png')
    rows=[{'n':int(r.n),'seconds':f'{r.seconds:.4f}','ms per step':f'{r.milliseconds_per_step:.4f}','ratio':r.ratio_previous,'n² ratio':r.n_squared_ratio,'slope':r.log_log_slope,'status':'EXTRAPOLATION' if bool(r.get('extrapolated',False)) else 'measured'} for _,r in d.iterrows()]
    _write_table(tables,'runtime',rows,'Runtime evidence from the recorded machine; extrapolated rows are not measurements.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--only',choices=['training','rollout','runtime','all'],default='all');p.add_argument('--results-dir',default='results');p.add_argument('--out-dir',default='results/figures');p.add_argument('--tables-dir',default='results/tables');a=p.parse_args()
    res=Path(a.results_dir);out=Path(a.out_dir);tables=Path(a.tables_dir);out.mkdir(parents=True,exist_ok=True);tables.mkdir(parents=True,exist_ok=True)
    if a.only in ('training','all'):
        if (res/'raw').exists():training_figures(res,out);write_tables(res,tables);print('Training figures and tables written.')
        else:print('Skipping training figures: results/raw is missing.')
    if a.only in ('rollout','all'):
        pth=res/'rollout'/'rollout_summary.csv'
        if pth.exists():print('Rollout figures/tables are generated by src.rollout evaluation.');
        else:print(f'Skipping rollout figures: {pth} is missing.')
    if a.only in ('runtime','all'):
        runtime_figures(res,out,tables)
    for pth in sorted(out.glob('*.png')):print(pth)
if __name__=='__main__':main()
