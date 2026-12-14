"""Compare Random Search, TPE and TPE+Hyperband on *two LSTM-XGBoost architectures*.

Uses existing Step 03 train/validation files and the existing ablation model.
The TEST target file is never opened. All optimizer trials evaluate only
chronological TRAIN folds. The outer VALIDATION is scored after tuning.

The TPE+Hyperband configuration is BOHB-inspired, NOT the exact BOHB
algorithm of Falkner et al., and must be reported as such.
"""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import json
import re
import time
import warnings
import numpy as np
import pandas as pd
from src.hybrid_enhancement import (Settings, load_data, fit_and_predict,
                                    CONFIGS, _save_chart_outputs)
from src.evaluation import save_reports

ARCHITECTURES = ('LSTM-XGBoost', 'Attention-Spearman-LSTM-XGBoost')
OPTIMIZERS = ('Random Search', 'TPE', 'TPE + Hyperband (BOHB-inspired)')


def chronological_folds(n: int):
    """Two expanding TRAIN folds. Stops and scoring occur after fitting."""
    if n < 300:
        raise ValueError('At least 300 training examples are required.')
    a, b, c = (int(n*f) for f in (0.60, 0.73, 0.85))
    folds = [
        (np.arange(a-1), np.arange(a,b), np.arange(b,c)),
        (np.arange(b-1), np.arange(b,c), np.arange(c,n)),
    ]
    assert all(fit[-1] < stop[0] < score[0] for fit, stop, score in folds)
    return folds


def suggest_settings(trial, *, seed, epochs, use_spearman):
    """Identical ranges for all optimizers within an architecture."""
    params = dict(
        units=trial.suggest_categorical('units', [16,32,64]),
        dropout=trial.suggest_float('dropout',0.0,0.35),
        learning_rate=trial.suggest_float('learning_rate',2e-4,3e-3,log=True),
        batch_size=trial.suggest_categorical('batch_size',[32,64]),
        n_estimators=trial.suggest_int('n_estimators',100,400,step=50),
        max_depth=trial.suggest_int('max_depth',2,5),
        xgb_learning_rate=trial.suggest_float('xgb_learning_rate',0.01,0.10,log=True),
        min_child_weight=trial.suggest_int('min_child_weight',2,12,step=2),
        reg_lambda=trial.suggest_float('reg_lambda',1.0,25.0,log=True),
    )
    if use_spearman:
        params['spearman_k'] = trial.suggest_int('spearman_k',4,16,step=4)
    return Settings(seed=seed, epochs=epochs, **params)


def cross_validation_rmse(data, cfg, *, attention, spearman, folds):
    results=[]
    for fit_idx, stop_idx, score_idx in folds:
        forecast, _, _ = fit_and_predict(data, cfg,
                     attention=attention, spearman=spearman,
                     fit_idx=fit_idx, stop_idx=stop_idx,
                     predict_idx=score_idx, predict_split='train')
        residual = forecast['predicted'].to_numpy(float)-forecast['target_close'].to_numpy(float)
        results.append(float(np.sqrt(np.mean(residual**2))))
    return float(np.mean(results)), results


def make_study(optuna, optimizer, seed, max_epochs):
    if optimizer == 'Random Search':
        return optuna.create_study(direction='minimize',
              sampler=optuna.samplers.RandomSampler(seed=seed),
              pruner=optuna.pruners.NopPruner())
    if optimizer == 'TPE':
        return optuna.create_study(direction='minimize',
              sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=3),
              pruner=optuna.pruners.NopPruner())
    if optimizer == 'TPE + Hyperband (BOHB-inspired)':
        # Genuine staged neural-training budgets and Hyperband trial pruning.
        # NOT equivalent to original BOHB's KDE sampler or its entire algorithm.
        return optuna.create_study(direction='minimize',
              sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=3),
              pruner=optuna.pruners.HyperbandPruner(
                  min_resource=max(4,max_epochs//3),max_resource=max_epochs,
                  reduction_factor=3))
    raise ValueError(f'Unrecognized optimization method: {optimizer}')


def _safe(name):
    return re.sub(r'[^A-Za-z0-9]+','_',name).strip('_')


def _make_charts(out, trial_records, scores, predictions):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out); figures=out/'figures'; figures.mkdir(parents=True,exist_ok=True)
    trials=pd.DataFrame(trial_records)
    fig,ax=plt.subplots(figsize=(11,5))
    for (architecture,method), group in trials.groupby(['architecture','optimizer']):
        complete=group.loc[group['state']=='COMPLETE'].sort_values('trial_number')
        if complete.empty: continue
        ax.plot(complete['trial_number'].to_numpy(int),
                complete['inner_cv_rmse'].cummin(),marker='o',ms=3,
                label=f'{architecture} | {method}')
    ax.set(xlabel='Completed/proposed trial number',ylabel='Best mean inner-CV RMSE (USD/barrel)',
           title='Hyperparameter optimization convergence')
    ax.grid(alpha=.2); ax.legend(fontsize=7,ncol=2);fig.tight_layout()
    fig.savefig(figures/'01_optimizer_convergence.png',dpi=230);plt.close(fig)
    val=scores.loc[scores['split']=='validation'].sort_values('RMSE')
    fig,ax=plt.subplots(figsize=(12,max(5,0.47*len(val))))
    ax.barh(val['model'],val['RMSE'])
    ax.invert_yaxis(); ax.set_xlabel('Validation RMSE (USD/barrel)')
    ax.set_title('Standard vs enhanced LSTM–XGBoost after tuning')
    ax.set_xlim(0,max(val['RMSE'])*1.2)
    for i,v in enumerate(val['RMSE']):ax.text(v+.02,i,f'{v:.4f}',va='center',fontsize=8)
    ax.grid(axis='x',alpha=.2);fig.tight_layout()
    fig.savefig(figures/'02_validation_rmse_ranking.png',dpi=230);plt.close(fig)
    best_hybrids=val.loc[val.model.notna()].head(2)['model'].tolist()
    fig,ax=plt.subplots(figsize=(12,5))
    for model in best_hybrids:
        g=predictions.loc[predictions.model==model].sort_values('target_date')
        if g.empty:continue
        if model==best_hybrids[0]:
            ax.plot(pd.to_datetime(g.target_date),g.actual,label='Actual',color='black',lw=1.5)
        ax.plot(pd.to_datetime(g.target_date),g.predicted,label=model,lw=1,alpha=.8)
    ax.set(title='Validation: actual vs best tuned hybrid forecasts',ylabel='Brent close (USD/barrel)')
    ax.legend(fontsize=7);fig.autofmt_xdate();fig.tight_layout()
    fig.savefig(figures/'03_actual_vs_predicted.png',dpi=230);plt.close(fig)
    return figures


def run_optimization_comparison(root, *, n_trials=8, max_epochs=35,
                                seed=42, architectures=ARCHITECTURES,
                                optimizers=OPTIMIZERS):
    """Train all tuner/architecture pairs and persist a full audit trail.

    About 2 architectures x 3 optimizers x n_trials x 2 chronological
    folds are fitted at full fidelity, plus low-budget fits for Hyperband.
    For quick smoke tests pass n_trials=2 and max_epochs=8.
    """
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if n_trials < 2: raise ValueError('At least two trials required.')
    if max_epochs < 6: raise ValueError('At least six epochs required.')
    data=load_data(root)
    root=Path(root).resolve();out=root/'results'/'hybrid_optimization_comparison'
    out.mkdir(parents=True,exist_ok=True)
    folds=chronological_folds(len(data['frames']['train']))
    summary=[]; trial_records=[]; pred_records=[]; histories={}
    for architecture in architectures:
        if architecture not in CONFIGS: raise ValueError(f'Unknown architecture: {architecture}')
        att,sp=CONFIGS[architecture]
        for optimizer in optimizers:
            print(f'\nTuning {architecture} using {optimizer} ...',flush=True)
            study=make_study(optuna,optimizer,seed,max_epochs)
            def objective(trial):
                cfg=suggest_settings(trial, seed=seed, epochs=max_epochs, use_spearman=sp)
                if optimizer == 'TPE + Hyperband (BOHB-inspired)':
                    # Low-fidelity evaluation uses fewer epochs on the *same folds*.
                    first_budget=max(4,max_epochs//3)
                    cheap=Settings(**{**asdict(cfg),'epochs':first_budget})
                    low_score,_=cross_validation_rmse(data,cheap,
                                    attention=att,spearman=sp,folds=folds)
                    trial.set_user_attr('low_budget_rmse',low_score)
                    trial.report(low_score,step=first_budget)
                    if trial.should_prune():
                        raise optuna.TrialPruned()
                score,fold_scores=cross_validation_rmse(data,cfg,attention=att,
                                                          spearman=sp,folds=folds)
                trial.set_user_attr('fold_rmse',fold_scores)
                trial.report(score,step=max_epochs)
                if trial.should_prune():
                    raise optuna.TrialPruned()
                return score
            start=time.perf_counter()
            study.optimize(objective,n_trials=n_trials,show_progress_bar=False)
            elapsed=time.perf_counter()-start
            trials_csv=out/f'{_safe(architecture)}__{_safe(optimizer)}__trials.csv'
            study.trials_dataframe().to_csv(trials_csv,index=False)
            for trial in study.trials:
                trial_records.append(dict(architecture=architecture,optimizer=optimizer,
                    trial_number=trial.number,state=trial.state.name,
                    inner_cv_rmse=trial.value if trial.value is not None else np.nan,
                    low_budget_rmse=trial.user_attrs.get('low_budget_rmse',np.nan),
                    **trial.params))
            complete=[t for t in study.trials if t.state.name=='COMPLETE' and t.value is not None]
            if not complete:
                raise RuntimeError(f'No completed trials for {architecture}: {optimizer}. '
                                   'Increase the trial count or check the training error.')
            best=min(complete,key=lambda t: t.value)
            best_cfg=Settings(seed=seed,epochs=max_epochs,**best.params)
            label=f'{architecture} | {optimizer}'
            model_dir=root/'models'/'hybrid_optimization_comparison'/(_safe(architecture)+'__'+_safe(optimizer))
            pred,hist,selected=fit_and_predict(data,best_cfg,attention=att,
                          spearman=sp,save_model_dir=model_dir)
            histories[label]=hist
            for _,r in pred.iterrows():
                pred_records.append({'model':label,'split':'validation',
                    'feature_date':str(r['date'])[:10],
                    'target_date':str(r['target_date'])[:10],
                    'actual':float(r['target_close']),'current_close':float(r['close']),
                    'predicted':float(r['predicted'])})
            summary.append({'architecture':architecture,'optimizer':optimizer,
                    'best_inner_cv_rmse':best.value,'completed_trials':len(complete),
                    'total_trials':len(study.trials),'elapsed_seconds':elapsed,
                    'selected_features':', '.join(data['feature_names'][i] for i in selected),
                    'best_parameters':json.dumps(best.params,sort_keys=True)})
            print(f'Best inner-fold RMSE: {best.value:.4f}; '
                  f'completed {len(complete)}/{len(study.trials)} trials',flush=True)
    preds=pd.DataFrame(pred_records)
    preds.to_csv(out/'validation_predictions.csv',index=False)
    scores=save_reports(out/'validation_predictions.csv',out/'evaluation')
    scores=scores.sort_values('RMSE').reset_index(drop=True)
    scores.to_csv(out/'validation_leaderboard.csv',index=False)
    summary_df=pd.DataFrame(summary)
    summary_df.to_csv(out/'optimization_summary.csv',index=False)
    pd.DataFrame(trial_records).to_csv(out/'all_trials.csv',index=False)
    # Direct paired improvement comparison at the same optimizer.
    paired=[]
    for optimizer in optimizers:
        baseline=scores.loc[scores.model==f'LSTM-XGBoost | {optimizer}']
        enhanced=scores.loc[scores.model==f'Attention-Spearman-LSTM-XGBoost | {optimizer}']
        if not baseline.empty and not enhanced.empty:
            b=float(baseline.RMSE.iloc[0]);e=float(enhanced.RMSE.iloc[0])
            paired.append(dict(optimizer=optimizer,baseline_rmse=b,enhanced_rmse=e,
                               rmse_reduction_percent=100*(b-e)/b,
                               enhanced_improved=e<b))
    paired_df=pd.DataFrame(paired)
    paired_df.to_csv(out/'enhancement_effect.csv',index=False)
    _make_charts(out,trial_records,scores,preds)
    manifest={'tested_architectures':list(architectures),'optimization_methods':list(optimizers),
       'n_trials_per_pair':n_trials,'max_epochs':max_epochs,'seed':seed,
       'tuning_scope':'chronological folds entirely within training',
       'validation':'outer validation used only after optimizer selection; exploratory',
       'test_labels_accessed':False,
       'hyperband_definition':'TPE sampler + staged neural epoch budgets + Optuna HyperbandPruner; '
         'BOHB-inspired comparison, NOT an exact Falkner et al. BOHB reproduction',
       'comparability':'Same search space and proposed trial count, but pruned trials '
         'use less compute; wall-clock budgets are not equal',
       'research_limitation':'Already inspected outer validation is not an independent final test.'}
    (out/'methodology_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return summary_df,scores,paired_df,preds
