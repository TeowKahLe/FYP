"""Controlled LSTM -> XGBoost ablation on existing Step 03 artifacts.

All model selection / Keras early-stopping uses TRAIN dates only.
The existing outer VALIDATION is used for exploratory comparison, never for fitting.
The historical TEST target file is never opened by this module.

Not a reproduction of Lin et al. (ICEEMDAN/ACBFS/BOHB). Spearman is a
simple train-only rank filter, and attention is a model component.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import os
import random
import re
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from scipy.stats import spearmanr
from xgboost import XGBRegressor

OHLC = ('open', 'high', 'low', 'close')
EXTERNAL = ('gpr', 'usd_index', 'us_crude_inventory', 'opec_production')

@dataclass
class Settings:
    lookback: int = 30
    units: int = 32
    dropout: float = 0.10
    learning_rate: float = 0.001
    batch_size: int = 64
    epochs: int = 50
    patience: int = 7
    spearman_k: int = 8
    n_estimators: int = 180
    max_depth: int = 2
    xgb_learning_rate: float = 0.035
    min_child_weight: int = 8
    subsample: float = 0.85
    colsample_bytree: float = 0.85
    reg_lambda: float = 12.0
    seed: int = 42


CONFIGS = {
    'LSTM-XGBoost': (False, False),
    'Attention-LSTM-XGBoost': (True, False),
    'Spearman-LSTM-XGBoost': (False, True),
    'Attention-Spearman-LSTM-XGBoost': (True, True),
}


def _check_dates(frame):
    dates = pd.to_datetime(frame['target_date'])
    if not dates.is_monotonic_increasing or dates.duplicated().any():
        raise ValueError('Target dates must be strictly increasing without duplicates.')
    return dates


def load_data(root):
    """Read only train/validation; never read data/processed/test.csv."""
    root = Path(root).resolve()
    processed = root / 'data' / 'processed'
    frames = {k: pd.read_csv(processed / f'{k}.csv') for k in ('train', 'validation')}
    # Never read target labels from all_aligned.csv, or even OHLC after the
    # final outer-validation forecast origin.
    aligned = pd.read_csv(processed / 'all_aligned.csv', usecols=['row_id', *OHLC])
    final_origin = int(frames['validation']['row_id'].max())
    aligned = aligned.iloc[:final_origin + 1].copy()
    for k, frame in frames.items():
        _check_dates(frame)
        needed = {'row_id','date','target_date','target_close','close',*OHLC,*EXTERNAL}
        missing = needed.difference(frame.columns)
        if missing:
            raise ValueError(f'{k} is missing columns: {sorted(missing)}')
    if pd.Timestamp(frames['train']['target_date'].iloc[-1]) >= pd.Timestamp(frames['validation']['date'].iloc[0]):
        raise ValueError('Train target overlaps first validation feature date.')
    full_close = pd.to_numeric(aligned['close'], errors='raise')
    ret = full_close.pct_change()
    for lag in (1, 3, 5, 10):
        aligned[f'close_lag_{lag}'] = full_close.shift(lag)
    for size in (5, 10, 20):
        aligned[f'ma_{size}'] = full_close.rolling(size).mean()
        aligned[f'vol_{size}'] = ret.rolling(size).std()
    aligned['return_1'] = ret
    aligned['intraday_range'] = aligned['high'] - aligned['low']
    aligned['open_to_close'] = aligned['close'] - aligned['open']
    feature_names = [*OHLC, *EXTERNAL, *(f'close_lag_{n}' for n in (1,3,5,10)),
                     *(f'ma_{n}' for n in (5,10,20)), *(f'vol_{n}' for n in (5,10,20)),
                     'return_1','intraday_range','open_to_close']
    tab = {}
    for split, frame in frames.items():
        indices = frame['row_id'].to_numpy(dtype=int)
        matched = aligned.iloc[indices]
        if not np.array_equal(matched['row_id'].to_numpy(dtype=int), indices):
            raise AssertionError('Misaligned row_id in processed data.')
        tab[split] = np.column_stack([
            matched[list(OHLC)].to_numpy(dtype=np.float32),
            frame[list(EXTERNAL)].to_numpy(dtype=np.float32),
            matched[[c for c in feature_names if c not in (*OHLC, *EXTERNAL)]].to_numpy(dtype=np.float32),
        ])
        if not np.isfinite(tab[split]).all():
            raise ValueError(f'Nonfinite tabular data in {split}.')
    return {'root':root, 'aligned':aligned, 'frames':frames,
            'tab':tab, 'feature_names':feature_names}


def _windows(data, lookback, fit_rows):
    """Fit OHLC scaler only on the early fitting observations for each fold.

    Windows may use earlier historical dates at validation time; this is allowed.
    They never use future OHLC prices.
    """
    aligned = data['aligned']
    ohlc = aligned[list(OHLC)].to_numpy(dtype=np.float32)
    fit_rows = np.asarray(fit_rows, dtype=int)
    scaler = MinMaxScaler()
    # Fit on the calendar history available through the final FIT origin.
    scaler.fit(ohlc[:fit_rows.max() + 1])
    scaled = scaler.transform(ohlc).astype(np.float32)
    out = {}
    for split, frame in data['frames'].items():
        positions = frame['row_id'].to_numpy(dtype=int)
        if positions.min() < lookback - 1:
            raise ValueError('Lookback exceeds available price history.')
        out[split] = np.stack([scaled[p-lookback+1:p+1] for p in positions])
    return out, scaler


def _spearman_filter(X, y, k):
    """Fit Spearman rank only using fit subset. Never selection/validation labels."""
    scores=[]
    for i in range(X.shape[1]):
        v = spearmanr(X[:,i], y).statistic
        scores.append(abs(float(v)) if np.isfinite(v) else 0.0)
    return np.sort(np.argsort(scores)[-min(k, X.shape[1]):])


def _keras_encoder(shape, cfg, attention):
    import tensorflow as tf  # intentional lazy import, no PyTorch
    x = tf.keras.Input(shape=shape, name='historical_ohlc')
    if attention:
        sequence, state_h, _ = tf.keras.layers.LSTM(
            cfg.units, return_sequences=True, return_state=True)(x)
        query = tf.keras.layers.Reshape((1, cfg.units))(state_h)
        context = tf.keras.layers.Attention(use_scale=True, name='temporal_attention')([query, sequence])
        latent = tf.keras.layers.Flatten(name='attention_context')(context)
    else:
        latent = tf.keras.layers.LSTM(cfg.units)(x)
    latent = tf.keras.layers.Dropout(cfg.dropout)(latent)
    encoded = tf.keras.layers.Dense(cfg.units, activation='tanh', name='learned_features')(latent)
    forecast = tf.keras.layers.Dense(1, name='delta_forecast')(encoded)
    network = tf.keras.Model(x, forecast)
    encoder = tf.keras.Model(x, encoded)
    network.compile(optimizer=tf.keras.optimizers.Adam(cfg.learning_rate), loss='mse')
    return network, encoder


def fit_and_predict(data, cfg: Settings, *, attention=False, spearman=False,
                    fit_idx=None, stop_idx=None, predict_idx=None, predict_split='validation',
                    save_model_dir=None):
    """Train on a past chronological prefix, early stop on the subsequent train rows.

    `fit_idx` and `stop_idx` are indices *within data/processed/train.csv*.
    If predict_split == 'train', predict_idx must be strictly after stop_idx.
    """
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
    import tensorflow as tf
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(cfg.seed)
    frames = data['frames']
    n = len(frames['train'])
    if fit_idx is None or stop_idx is None:
        boundary = int(n * 0.85)
        fit_idx = np.arange(boundary - 1)  # Purge target-date overlap at boundary
        stop_idx = np.arange(boundary, n)
    fit_idx, stop_idx = np.asarray(fit_idx,dtype=int), np.asarray(stop_idx,dtype=int)
    if not len(fit_idx) or not len(stop_idx):
        raise ValueError('Fitting and early stopping sets cannot be empty.')
    if fit_idx.min() < 0 or stop_idx.max() >= n or fit_idx.max() >= stop_idx.min():
        raise ValueError('Fitting and stopping dates must be disjoint and chronological.')
    # Ensure earlier target is not later than first stopping forecast origin.
    fit_frame, stop_frame = frames['train'].iloc[fit_idx], frames['train'].iloc[stop_idx]
    if pd.Timestamp(fit_frame['target_date'].iloc[-1]) >= pd.Timestamp(stop_frame['date'].iloc[0]):
        raise ValueError('Target of fitting boundary overlaps stopping features; purge boundary.')
    seq, scaler = _windows(data, cfg.lookback, fit_frame['row_id'].to_numpy(dtype=int))
    xtr, xstop = seq['train'][fit_idx], seq['train'][stop_idx]
    changes = {split:(f['target_close'].to_numpy(dtype=np.float64) - f['close'].to_numpy(dtype=np.float64))
               for split,f in frames.items()}
    ytr, ystop = changes['train'][fit_idx], changes['train'][stop_idx]
    mu, sigma = float(ytr.mean()), max(float(ytr.std()),1e-6)
    network, encoder = _keras_encoder(xtr.shape[1:],cfg,attention)
    callback = tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=cfg.patience,
                                              restore_best_weights=True,min_delta=1e-5)
    hist = network.fit(xtr, ((ytr-mu)/sigma).astype(np.float32),
                       validation_data=(xstop,((ystop-mu)/sigma).astype(np.float32)),
                       batch_size=cfg.batch_size,epochs=cfg.epochs,shuffle=False,
                       verbose=0,callbacks=[callback]).history
    # Downstream XGBoost is trained on fitting subset only; the stopper is not a regressor fit input.
    enc_train = encoder.predict(xtr,verbose=0,batch_size=512)
    base_train = data['tab']['train'][fit_idx]
    selected = _spearman_filter(base_train,ytr,cfg.spearman_k) if spearman else np.arange(base_train.shape[1])
    xgb_train = np.column_stack([base_train[:,selected],enc_train])
    reg = XGBRegressor(n_estimators=cfg.n_estimators,max_depth=cfg.max_depth,
          learning_rate=cfg.xgb_learning_rate,min_child_weight=cfg.min_child_weight,
          subsample=cfg.subsample,colsample_bytree=cfg.colsample_bytree,
          reg_lambda=cfg.reg_lambda,objective='reg:squarederror',random_state=cfg.seed,
          n_jobs=2,tree_method='hist')
    reg.fit(xgb_train,ytr)
    if predict_split not in ('train','validation'):
        raise ValueError('Only train/validation prediction is allowed during development.')
    if predict_idx is None:
        predict_idx = np.arange(len(frames[predict_split]))
    predict_idx = np.asarray(predict_idx,dtype=int)
    if len(predict_idx) == 0:
        raise ValueError('Empty prediction range.')
    if predict_split == 'train':
        if predict_idx.min() <= stop_idx.max():
            raise ValueError('Internal scored fold must be after the early-stopping partition.')
    seq_pred = seq[predict_split][predict_idx]
    tab_pred = data['tab'][predict_split][predict_idx]
    encoded_pred = encoder.predict(seq_pred,verbose=0,batch_size=512)
    delta_hat = reg.predict(np.column_stack([tab_pred[:,selected],encoded_pred]))
    pred_frame = frames[predict_split].iloc[predict_idx]
    predicted = pred_frame['close'].to_numpy(dtype=float) + delta_hat
    result = pred_frame[['date','target_date','close','target_close']].copy()
    result['predicted'] = predicted
    result['residual'] = predicted - result['target_close'].to_numpy(dtype=float)
    if save_model_dir is not None:
        out = Path(save_model_dir); out.mkdir(parents=True,exist_ok=True)
        # Keep trained encoders and regressor for reproducibility.
        encoder.save(out/'lstm_encoder.keras')
        import joblib
        joblib.dump(reg,out/'xgboost_regressor.joblib')
        joblib.dump(scaler,out/'fold_ohlc_scaler.joblib')
        (out/'selected_features.json').write_text(json.dumps([data['feature_names'][i] for i in selected],indent=2))
        (out/'settings.json').write_text(json.dumps(asdict(cfg),indent=2))
    return result, hist, selected


def _save_chart_outputs(out, predictions, scores, histories):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from src.evaluation import save_reports
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    plots = out/'figures'; plots.mkdir(exist_ok=True)
    scores = scores[scores['split'].eq('validation')].sort_values('RMSE')
    fig,ax=plt.subplots(figsize=(11,5))
    ax.barh(scores['model'],scores['RMSE'])
    ax.invert_yaxis();ax.set_xlabel('Validation RMSE (USD/barrel)')
    ax.set_title('Ablation: contribution of attention and Spearman selection')
    for i,v in enumerate(scores['RMSE']):ax.text(v+.01,i,f'{v:.4f}',va='center')
    ax.set_xlim(0,max(scores['RMSE'])*1.2);ax.grid(axis='x',alpha=.2);fig.tight_layout()
    fig.savefig(plots/'01_ablation_rmse.png',dpi=220);plt.close(fig)
    val=predictions[predictions['split'].eq('validation')]
    fig,ax=plt.subplots(figsize=(12,5))
    first=True
    for model,g in val.groupby('model'):
        g=g.sort_values('target_date')
        if first:
            ax.plot(pd.to_datetime(g['target_date']),g['actual'],label='Actual',linewidth=1.5,color='black');first=False
        ax.plot(pd.to_datetime(g['target_date']),g['predicted'],label=model,alpha=.75,linewidth=.9)
    ax.set(title='Validation: actual vs predicted Brent closing price',ylabel='USD/barrel')
    ax.legend(fontsize=8,ncol=2);fig.autofmt_xdate();fig.tight_layout()
    fig.savefig(plots/'02_actual_vs_predicted.png',dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4))
    for model,g in val.groupby('model'):
        g=g.sort_values('target_date')
        rolling=np.sqrt((g['predicted']-g['actual']).pow(2).rolling(30,min_periods=30).mean())
        ax.plot(pd.to_datetime(g['target_date']),rolling,label=model,alpha=.9)
    ax.set(title='30-observation rolling RMSE on validation',ylabel='USD/barrel')
    ax.legend(fontsize=8,ncol=2);fig.autofmt_xdate();fig.tight_layout()
    fig.savefig(plots/'03_rolling_rmse.png',dpi=220);plt.close(fig)
    for name,hist in histories.items():
        if 'loss' not in hist:continue
        fig,ax=plt.subplots(figsize=(7,4))
        ax.plot(hist['loss'],label='Fit loss')
        ax.plot(hist['val_loss'],label='Inner train stopping loss')
        ax.set(xlabel='Epoch',ylabel='MSE (fit-standardized price change)',title=name)
        ax.legend();fig.tight_layout()
        fname=re.sub(r'[^A-Za-z0-9]+','_',name).strip('_')
        fig.savefig(plots/f'loss_{fname}.png',dpi=180);plt.close(fig)
    # shared evaluation creates confusion heatmap files under evaluation/.
    return plots


def run_ablation(root, *, cfg=None):
    from src.evaluation import evaluate_predictions,save_reports
    cfg = cfg or Settings()
    data=load_data(root)
    out=data['root']/'results'/'hybrid_ablation'
    out.mkdir(parents=True,exist_ok=True)
    records=[]; histories={}; feature_sets={}
    for name,(att,sp) in CONFIGS.items():
        print(f'Running {name} ...',flush=True)
        res,h,selected=fit_and_predict(data,cfg,attention=att,spearman=sp)
        histories[name]=h
        feature_sets[name]=[data['feature_names'][i] for i in selected]
        for _,r in res.iterrows():
            records.append({'model':name,'split':'validation','feature_date':str(r['date'])[:10],
                            'target_date':str(r['target_date'])[:10],'actual':float(r['target_close']),
                            'current_close':float(r['close']),'predicted':float(r['predicted'])})
    predictions=pd.DataFrame(records)
    predictions.to_csv(out/'validation_predictions.csv',index=False)
    scores=save_reports(out/'validation_predictions.csv',out/'evaluation')
    scores.sort_values('RMSE').to_csv(out/'ablation_leaderboard.csv',index=False)
    (out/'selected_features.json').write_text(json.dumps(feature_sets,indent=2),encoding='utf-8')
    (out/'settings.json').write_text(json.dumps(asdict(cfg),indent=2),encoding='utf-8')
    for name,h in histories.items():
        safe=re.sub(r'[^A-Za-z0-9]+','_',name)
        pd.DataFrame(h).to_csv(out/f'loss_{safe}.csv',index=False)
    _save_chart_outputs(out,predictions,scores,histories)
    return scores.sort_values('RMSE'),predictions
