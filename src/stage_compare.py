"""Fair, TRAIN-FOLD-ONLY development comparison of Brent forecasting architectures.

Does not open test.csv or validation.csv. Models are selected by average held-out
chronological training-fold RMSE; existing historical tuning records are reused.
Not a reproduction of Lin et al.'s full implementation.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
import json
import os
import random

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

from src.hybrid_enhancement import Settings, OHLC, EXTERNAL, _keras_encoder, _spearman_filter

# A horizon is a number of trading sessions, not a calendar period.
HORIZONS = (1, 5, 20, 60, 120)
FOLDS = (0.60, 0.80)

# Stages are defined before looking at the fold scores.
STAGES = [
    ('01 LSTM baseline', 'lstm', False, False, 'default', 'Baseline'),
    ('02 XGBoost baseline', 'xgb', False, False, 'default', 'Baseline'),
    ('03 LSTM-XGBoost baseline', 'hybrid', False, False, 'default', 'Hybrid'),
    ('04 LSTM-XGBoost tuned', 'hybrid', False, False, 'base_tuned', 'Tuned'),
    ('05 Attention hybrid tuned', 'hybrid', True, False, 'enh_tuned', 'Technique'),
    ('06 Spearman hybrid tuned', 'hybrid', False, True, 'enh_tuned', 'Technique'),
    ('07 Full enhanced baseline', 'hybrid', True, True, 'default', 'Enhanced'),
    ('08 Full enhanced tuned', 'hybrid', True, True, 'enh_tuned', 'Enhanced + tuned'),
]


def configs(root: Path):
    """Choose configurations from the existing notebook-07 TRAIN-CV records."""
    p = root/'results'/'hybrid_optimization_comparison'/'optimization_summary.csv'
    if not p.exists():
        raise FileNotFoundError(f'Training-only tuning record required: {p}')
    table=pd.read_csv(p)
    required={'architecture','optimizer','best_inner_cv_rmse','best_parameters'}
    if not required.issubset(table.columns):
        raise ValueError(f'Tuning record missing {required-set(table.columns)}')
    selected={}; trace={}
    for key,arch in [('base_tuned','LSTM-XGBoost'),('enh_tuned','Attention-Spearman-LSTM-XGBoost')]:
        match=table[table.architecture.eq(arch)].sort_values('best_inner_cv_rmse')
        if match.empty:raise ValueError(f'Missing {arch} optimization results')
        row=match.iloc[0]
        params=json.loads(row.best_parameters)
        unknown=set(params)-set(Settings.__dataclass_fields__)
        if unknown:raise ValueError(f'Unknown tuned keys: {unknown}')
        selected[key]=replace(Settings(),**params)
        trace[key]={'architecture':arch,'optimizer':str(row.optimizer),
                    'selected_training_cv_rmse':float(row.best_inner_cv_rmse),
                    'settings':asdict(selected[key])}
    selected['default']=Settings()
    return selected,trace


def load_training_data(root:Path,horizon:int):
    """Use only rows and target prices observed within data/processed/train.csv."""
    p=root/'data'/'processed'
    train=pd.read_csv(p/'train.csv')
    need={'row_id','date','close',*OHLC,*EXTERNAL}
    if not need.issubset(train.columns):raise ValueError(f'train.csv missing {need-set(train.columns)}')
    if not train.row_id.is_monotonic_increasing or train.row_id.duplicated().any():
        raise ValueError('Training indices must be sorted and unique')
    max_origin=int(train.row_id.max())
    # Do not read future OHLC or targets outside the training period.
    aligned=pd.read_csv(p/'all_aligned.csv',usecols=['row_id','date',*OHLC],nrows=max_origin+1)
    if not np.array_equal(aligned.row_id.to_numpy(int),np.arange(len(aligned))):
        raise ValueError('Non-contiguous all_aligned IDs')
    train=train[train.row_id+horizon<=max_origin].copy().reset_index(drop=True)
    if len(train)<1000:raise ValueError('Too few usable training targets')
    targets=train.row_id.to_numpy(int)+horizon
    train['target_close']=aligned.close.iloc[targets].to_numpy(float)
    train['target_date']=aligned.date.iloc[targets].to_numpy()
    if not (pd.to_datetime(train.target_date)>pd.to_datetime(train.date)).all():
        raise AssertionError('Target must follow origin date')
    close=aligned.close.astype(float)
    ret=close.pct_change()
    for lag in (1,3,5,10):aligned[f'close_lag_{lag}']=close.shift(lag)
    for window in (5,10,20):
        aligned[f'ma_{window}']=close.rolling(window).mean()
        aligned[f'vol_{window}']=ret.rolling(window).std()
    aligned['return_1']=ret
    aligned['intraday_range']=aligned.high-aligned.low
    aligned['open_to_close']=aligned.close-aligned.open
    generated=[*(f'close_lag_{i}' for i in (1,3,5,10)),
               *(f'ma_{i}' for i in (5,10,20)),
               *(f'vol_{i}' for i in (5,10,20)),
               'return_1','intraday_range','open_to_close']
    names=[*OHLC,*EXTERNAL,*generated]
    rows=train.row_id.to_numpy(int)
    tab=np.column_stack([aligned.iloc[rows][list(OHLC)].to_numpy(np.float32),
                         train[list(EXTERNAL)].to_numpy(np.float32),
                         aligned.iloc[rows][generated].to_numpy(np.float32)])
    if not np.isfinite(tab).all():raise ValueError('Nonfinite predictor values')
    data={'aligned':aligned,'frames':{'train':train},'tab':{'train':tab},'feature_names':names}
    return data


def folds(data,horizon):
    df=data['frames']['train'];n=len(df)
    for index,frac in enumerate(FOLDS,1):
        score_start=int(n*frac)
        score_end=min(n,score_start+max(75,int(n*.10)))
        stop_start=score_start-max(120,int(n*.10))-horizon
        stop_end=score_start-horizon
        fit_end=stop_start-horizon
        fit=np.arange(fit_end,dtype=int)
        stop=np.arange(stop_start,stop_end,dtype=int)
        score=np.arange(score_start,score_end,dtype=int)
        if len(fit)<300 or len(stop)<75 or len(score)<50:
            raise ValueError(f'Insufficient purged samples for horizon={horizon}')
        if not (pd.Timestamp(df.target_date.iloc[fit[-1]]) < pd.Timestamp(df.date.iloc[stop[0]])
                and pd.Timestamp(df.target_date.iloc[stop[-1]]) < pd.Timestamp(df.date.iloc[score[0]])):
            raise AssertionError('Label leakage across fold segments')
        yield index,fit,stop,score


def to_price(moves,current,kind):
    moves=np.asarray(moves,float)
    if kind=='log_return':return current*np.exp(np.clip(moves,-20,20))
    return current+moves


def forecast(data,h,kind,cfg,architecture,attention,spearman,fit,stop,score):
    from xgboost import XGBRegressor
    df=data['frames']['train'];X=data['tab']['train'];frame=data['frames']['train']
    raw=(np.log(df.target_close.to_numpy(float)/df.close.to_numpy(float))
         if kind=='log_return' else
         df.target_close.to_numpy(float)-df.close.to_numpy(float))
    # The final h origins have no observed future close. They are not used
    # for fitting, early stopping, or scoring, so do not reject the full frame.
    used = np.concatenate([np.asarray(fit, dtype=int),
                           np.asarray(stop, dtype=int),
                           np.asarray(score, dtype=int)])
    if used.size == 0 or used.min() < 0 or used.max() >= len(raw):
        raise ValueError('Invalid fit/stop/score indices')
    if not np.isfinite(raw[used]).all():
        bad = used[~np.isfinite(raw[used])]
        raise ValueError(f'Invalid regression target in evaluated rows: {bad[:10].tolist()}')
    random.seed(cfg.seed);np.random.seed(cfg.seed)
    chosen=(_spearman_filter(X[fit],raw[fit],cfg.spearman_k) if spearman
            else np.arange(X.shape[1]))
    settings=dict(n_estimators=cfg.n_estimators,max_depth=cfg.max_depth,
             learning_rate=cfg.xgb_learning_rate,min_child_weight=cfg.min_child_weight,
             subsample=cfg.subsample,colsample_bytree=cfg.colsample_bytree,
             reg_lambda=cfg.reg_lambda,objective='reg:squarederror',
             random_state=cfg.seed,n_jobs=2,tree_method='hist')
    if architecture=='xgb':
        reg=XGBRegressor(**settings)
        reg.fit(X[fit][:,chosen],raw[fit])
        move=reg.predict(X[score][:,chosen])
    else:
        import tensorflow as tf
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(cfg.seed)
        ohlc=data['aligned'][list(OHLC)].to_numpy(np.float32)
        scaler=MinMaxScaler().fit(ohlc[:int(df.row_id.iloc[fit[-1]])+1])
        normalized=scaler.transform(ohlc)
        ids=df.row_id.to_numpy(int)
        windows=np.stack([normalized[pos-cfg.lookback+1:pos+1] for pos in ids])
        target_mean=raw[fit].mean();target_std=max(raw[fit].std(),1e-6)
        network,encoder=_keras_encoder(windows.shape[1:],cfg,attention=attention)
        early=tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=cfg.patience,
                                     restore_best_weights=True,min_delta=1e-5)
        network.fit(windows[fit],((raw[fit]-target_mean)/target_std).astype(np.float32),
                    validation_data=(windows[stop],((raw[stop]-target_mean)/target_std).astype(np.float32)),
                    epochs=cfg.epochs,batch_size=cfg.batch_size,shuffle=False,
                    callbacks=[early],verbose=0)
        if architecture=='lstm':
            move=network.predict(windows[score],batch_size=512,verbose=0).ravel()*target_std+target_mean
        else:
            # Reuses the original project's two-stage encoder/XGBoost procedure.
            # This can overfit because LSTM fit representations are in-sample.
            latent_fit=encoder.predict(windows[fit],batch_size=512,verbose=0)
            latent_score=encoder.predict(windows[score],batch_size=512,verbose=0)
            reg=XGBRegressor(**settings)
            reg.fit(np.column_stack([X[fit][:,chosen],latent_fit]),raw[fit])
            move=reg.predict(np.column_stack([X[score][:,chosen],latent_score]))
    result=to_price(move,frame.close.iloc[score].to_numpy(float),kind)
    if not np.isfinite(result).all():raise ValueError('Nonfinite forecast')
    return result


def score(actual,pred):
    actual=np.asarray(actual,float);pred=np.asarray(pred,float)
    return {'RMSE':float(np.sqrt(mean_squared_error(actual,pred))),
            'MAE':float(mean_absolute_error(actual,pred)),
            'Bias':float(np.mean(pred-actual))}


def run(root, *, horizons=HORIZONS, stages=STAGES):
    """Train and compare; output results/stage_compare, never read test labels."""
    root=Path(root).resolve()
    cfgs,provenance=configs(root)
    out=root/'results'/'stage_compare';out.mkdir(parents=True,exist_ok=True)
    records=[];forecast_records=[]
    for h in horizons:
        if h not in HORIZONS:raise ValueError(f'Unsupported forecast horizon {h}')
        kind='log_return' if h==120 else 'usd_change'
        data=load_training_data(root,h)
        frame=data['frames']['train']
        for fold,fit,stop,scored in folds(data,h):
            for name,arch,att,sp,cfg_key,group in stages:
                print(f'Horizon {h:3} | Fold {fold} | {name}',flush=True)
                cfg=cfgs[cfg_key]
                pred=forecast(data,h,kind,cfg,arch,att,sp,fit,stop,scored)
                actual=frame.target_close.iloc[scored].to_numpy(float)
                records.append({'horizon':h,'fold':fold,'model':name,'stage':group,
                         'target':kind,'n_scored':len(scored),**score(actual,pred)})
                for idx,p,a in zip(scored,pred,actual):
                    row=frame.iloc[idx]
                    forecast_records.append({'horizon':h,'fold':fold,'model':name,
                        'origin_date':str(row.date)[:10],'target_date':str(row.target_date)[:10],
                        'actual':float(a),'predicted':float(p)})
            # Save safe progress: a fully completed fold only.
            pd.DataFrame(records).to_csv(out/'fold_metrics.csv',index=False)
            pd.DataFrame(forecast_records).to_csv(out/'fold_predictions.csv',index=False)
    detail=pd.DataFrame(records)
    summary=(detail.groupby(['horizon','model','stage'],as_index=False)
             .agg(mean_RMSE=('RMSE','mean'),mean_MAE=('MAE','mean'),
                  mean_Bias=('Bias','mean'),folds=('fold','nunique')))
    summary=summary.sort_values(['horizon','mean_RMSE'])
    summary.to_csv(out/'comparison.csv',index=False)
    winners=summary.loc[summary.groupby('horizon').mean_RMSE.idxmin()].sort_values('horizon')
    winners.to_csv(out/'winners.csv',index=False)
    changes=[]
    pairs=[('03 LSTM-XGBoost baseline','04 LSTM-XGBoost tuned','Tuning original hybrid'),
           ('04 LSTM-XGBoost tuned','05 Attention hybrid tuned','Attention vs tuned original'),
           ('04 LSTM-XGBoost tuned','06 Spearman hybrid tuned','Spearman vs tuned original'),
           ('04 LSTM-XGBoost tuned','08 Full enhanced tuned','Full enhancement vs tuned original'),
           ('07 Full enhanced baseline','08 Full enhanced tuned','Tuning full enhanced hybrid')]
    for h in horizons:
        subset=summary[summary.horizon.eq(h)].set_index('model')
        for before,after,comparison in pairs:
            if before in subset.index and after in subset.index:
                a=float(subset.loc[before,'mean_RMSE']);b=float(subset.loc[after,'mean_RMSE'])
                changes.append({'horizon':h,'comparison':comparison,'before_RMSE':a,
                         'after_RMSE':b,'reduction_pct':100*(a-b)/a,
                         'improved':bool(b<a)})
    pd.DataFrame(changes).to_csv(out/'improvements.csv',index=False)
    manifest={'scope':'Training-only chronological fold comparison; no test.csv or validation.csv read',
        'horizons':list(horizons),'folds':FOLDS,'stages':STAGES,
        'default_settings':asdict(cfgs['default']),'previous_tuning_provenance':provenance,
        'target_definition':'future closing price at h trading sessions; log_return only for h=120',
        'selection_rule':'minimum mean training-fold RMSE within each horizon',
        'limitations':['Tuned configurations were originally optimized for one day, not each horizon',
             'LSTM features reused in-sample for XGBoost fitting; possible two-stage overfitting',
             'This selection does not prove performance on independent future prices']}
    (out/'methodology.json').write_text(json.dumps(manifest,indent=2,default=str),encoding='utf-8')
    return summary,winners,pd.DataFrame(changes)
