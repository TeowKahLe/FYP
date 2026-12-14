"""Fresh training of standalone LSTM, standalone XGBoost and original hybrid.

Scores only within chronological training folds. No Optuna selected settings and
no independent validation/test labels are read. Output under results/baselines/.
"""
from pathlib import Path
from dataclasses import asdict
import json
import numpy as np
import pandas as pd
from src.hybrid_enhancement import Settings
from src.stage_compare import HORIZONS, load_training_data, folds, forecast, score

BASELINES = (
    ('LSTM', 'lstm'),
    ('XGBoost', 'xgb'),
    ('LSTM-XGBoost', 'hybrid'),
)

def run_baselines(root, horizons=HORIZONS):
    root=Path(root).resolve()
    out=root/'results'/'baselines'
    out.mkdir(parents=True,exist_ok=True)
    cfg=Settings()
    rows=[]
    predictions=[]
    for horizon in horizons:
        if horizon not in HORIZONS:
            raise ValueError(f'Unsupported horizon: {horizon}')
        data=load_training_data(root,horizon)
        frame=data['frames']['train']
        for fold, fit, stop, score_idx in folds(data,horizon):
            for model, architecture in BASELINES:
                print(f'Baseline {model}, horizon {horizon}, fold {fold}',flush=True)
                pred=forecast(data,horizon,
                    'log_return' if horizon==120 else 'usd_change',
                    cfg,architecture,False,False,fit,stop,score_idx)
                actual=frame.target_close.iloc[score_idx].to_numpy(float)
                rows.append({'model':model,'horizon':horizon,'fold':fold,
                             'train_size':len(fit),'stop_size':len(stop),
                             'scoring_size':len(score_idx),**score(actual,pred)})
                for i,yhat,y in zip(score_idx,pred,actual):
                    item=frame.iloc[i]
                    predictions.append({'model':model,'horizon':horizon,'fold':fold,
                        'origin_date':item.date,'target_date':item.target_date,
                        'actual':float(y),'predicted':float(yhat)})
                pd.DataFrame(rows).to_csv(out/'fold_metrics.csv',index=False)
                pd.DataFrame(predictions).to_csv(out/'fold_predictions.csv',index=False)
    per_fold=pd.DataFrame(rows)
    summary=(per_fold.groupby(['horizon','model'],as_index=False)
        .agg(mean_RMSE=('RMSE','mean'),mean_MAE=('MAE','mean'),
             folds=('fold','nunique')))
    summary.to_csv(out/'baseline_comparison.csv',index=False)
    (out/'default_settings.json').write_text(json.dumps(asdict(cfg),indent=2))
    return summary,per_fold
