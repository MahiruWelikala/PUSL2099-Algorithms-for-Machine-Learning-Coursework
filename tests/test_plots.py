import csv,json
import numpy as np
import pandas as pd
from src.plots import convergence_measures,reference_cross_entropy,_write_table,training_figures,write_tables,runtime_figures

def test_convergence_and_reference_arithmetic():
    within,minimum=convergence_measures([1.,.6,.5,.45,.44],[.9,.7,.8,.9])
    assert within==4 and minimum==2
    # 10% threshold: 1.1 * .44 = .484, so epoch 4 is first below threshold.
    assert abs(1.1*.44-.484)<1e-12
    loss=reference_cross_entropy({'0':3,'1':1},{'0':2,'1':2})
    assert abs(loss-(-(0.5*np.log(.75)+0.5*np.log(.25))))<1e-12

def _make_results(root):
    (root/'raw').mkdir(parents=True);(root/'figures').mkdir();(root/'tables').mkdir()
    info={'majority_class_baseline_test_accuracy':.75,'class_distribution_per_split':{'train':{'0':3,'1':1},'val':{'0':2,'1':2},'test':{'0':3,'1':1}}}
    (root/'dataset_info.json').write_text(json.dumps(info));(root/'best_lr.json').write_text(json.dumps({'learning_rates':{'sgd':.01,'momentum':.01,'rmsprop':.001,'adagrad':.03,'adam':.03}}))
    rows=[]
    for exp in ('tuned','same_lr'):
      for opt in ('sgd','momentum','rmsprop','adagrad','adam'):
       for seed in range(2):
        h={k:[.8,.7,.75] for k in ('train_loss','val_loss','test_loss')};h.update({k:[.5,.6,.7] for k in ('val_acc','test_acc','val_bal_acc','test_bal_acc')});h.update({k:[.01,.02,.03] for k in ('epoch_time','grad_time','update_time')})
        (root/'raw'/f'{exp}_{opt}_{seed}.json').write_text(json.dumps({'config':{'experiment':exp,'optimizer':opt,'lr':.01,'seed':seed},'history':h}))
        rows.append({'experiment':exp,'optimizer':opt,'lr':.01,'final_test_acc':.7,'final_test_bal_acc':.6,'final_train_loss':.5,'final_val_loss':.7,'mean_epoch_time':.03,'mean_grad_time':.02,'mean_update_time':.01})
    pd.DataFrame(rows).to_csv(root/'summary.csv',index=False)
    pd.DataFrame([{'optimizer':o,'lr':lr,'final_val_acc':.6,'final_val_loss':.7,'diverged':False} for o in ('sgd','momentum','rmsprop','adagrad','adam') for lr in (.001,.01,.03)]).to_csv(root/'lr_sweep.csv',index=False)

def test_table_writer_format(tmp_path):
    _write_table(tmp_path,'tiny',[{'a':'x','b':'1'}],'caption')
    assert '| a | b |' in (tmp_path/'tiny.md').read_text()
    assert r'\toprule' in (tmp_path/'tiny.tex').read_text() and r'\caption{caption}' in (tmp_path/'tiny.tex').read_text()

def test_all_training_figure_functions_write_pngs(tmp_path):
    _make_results(tmp_path);training_figures(tmp_path,tmp_path/'figures');write_tables(tmp_path,tmp_path/'tables')
    names=['loss_vs_epochs.png','loss_vs_epochs_logy.png','val_loss_vs_epochs.png','accuracy_vs_epochs.png','balanced_accuracy_vs_epochs.png','time_per_epoch.png','final_accuracy_bar.png','lr_sweep.png','same_lr_loss_vs_epochs.png','same_lr_loss_vs_epochs_logy.png','same_lr_val_loss_vs_epochs.png','same_lr_accuracy_vs_epochs.png','same_lr_balanced_accuracy_vs_epochs.png']
    assert all((tmp_path/'figures'/n).stat().st_size>0 for n in names)

def test_runtime_plot_function_with_small_results(tmp_path):
    (tmp_path/'runtime').mkdir();(tmp_path/'figures').mkdir();(tmp_path/'tables').mkdir()
    pd.DataFrame([{'n':100,'seconds':.02,'milliseconds_per_step':.2,'ratio_previous':np.nan,'n_squared_ratio':np.nan,'log_log_slope':np.nan,'measured':True,'extrapolated':False},{'n':200,'seconds':.06,'milliseconds_per_step':.3,'ratio_previous':3.,'n_squared_ratio':4.,'log_log_slope':1.58,'measured':True,'extrapolated':False},{'n':100000,'seconds':20.,'milliseconds_per_step':.2,'ratio_previous':np.nan,'n_squared_ratio':np.nan,'log_log_slope':1.58,'measured':False,'extrapolated':True}]).to_csv(tmp_path/'runtime'/'runtime_benchmark.csv',index=False)
    runtime_figures(tmp_path,tmp_path/'figures',tmp_path/'tables')
    assert (tmp_path/'figures'/'runtime_scaling.png').stat().st_size>0
    assert 'EXTRAPOLATION' in (tmp_path/'tables'/'runtime.md').read_text()
