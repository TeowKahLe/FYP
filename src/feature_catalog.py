from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.feature_engineering import create_engineered_features, FEATURE_GROUPS
from src.hybrid_enhancement import OHLC, EXTERNAL

LAGS = [f'close_lag_{n}' for n in (1,3,5,10)]
ROLLING = [f'ma_{n}' for n in (5,10,20)] + [f'vol_{n}' for n in (5,10,20)]
PRICE_DERIVED = LAGS + ROLLING + ['return_1','intraday_range','open_to_close']
BASE_FEATURES = list(OHLC) + list(EXTERNAL) + PRICE_DERIVED
HORIZONS = (1,5,20,60,120)
MODEL_FEATURES = {
 'LSTM': {'sequence':list(OHLC), 'tabular':[], 'selection':'None'},
 'XGBoost': {'sequence':[], 'tabular':BASE_FEATURES, 'selection':'None'},
 'LSTM-XGBoost': {'sequence':list(OHLC), 'tabular':BASE_FEATURES, 'selection':'None'},
 'Attention-LSTM-XGBoost': {'sequence':list(OHLC), 'tabular':BASE_FEATURES, 'selection':'None'},
 'Spearman-LSTM-XGBoost': {'sequence':list(OHLC), 'tabular':BASE_FEATURES, 'selection':'Top K from training fold'},
 'Attention-Spearman-LSTM-XGBoost': {'sequence':list(OHLC), 'tabular':BASE_FEATURES, 'selection':'Top K from training fold'},
 'Feature enhancement experiment': {'sequence':list(OHLC), 'tabular':BASE_FEATURES + FEATURE_GROUPS['All Engineered Features'], 'selection':'Top K from training fold'},
}

def build(root: Path):
 root=Path(root).resolve()
 d=root/'data'/'processed'; out=root/'data'/'model_inputs';out.mkdir(parents=True,exist_ok=True)
 aligned=pd.read_csv(d/'all_aligned.csv')
 if not np.array_equal(aligned.row_id.to_numpy(int),np.arange(len(aligned))):
  raise ValueError('all_aligned must have continuous row_id')
 close=aligned.close.astype(float)
 ret=close.pct_change(fill_method=None)
 for n in (1,3,5,10):aligned[f'close_lag_{n}']=close.shift(n)
 for n in (5,10,20):
  aligned[f'ma_{n}']=close.rolling(n).mean()
  aligned[f'vol_{n}']=ret.rolling(n).std()
 aligned['return_1']=ret
 aligned['intraday_range']=aligned.high-aligned.low
 aligned['open_to_close']=aligned.close-aligned.open
 aligned=create_engineered_features(aligned)
 tech=FEATURE_GROUPS['All Engineered Features']
 all_features=list(dict.fromkeys(BASE_FEATURES+tech))
 column_rows=[]
 for split in ('train','validation','test'):
  samples=pd.read_csv(d/f'{split}.csv')
  ids=samples.row_id.to_numpy(int)
  joined=samples.copy()
  extra=[c for c in all_features if c not in joined.columns]
  for c in extra:joined[c]=aligned.iloc[ids][c].to_numpy()
  last_id=int(ids.max())
  for h in HORIZONS:
   target_ids=ids+h
   valid=target_ids<=last_id
   target=np.full(len(ids),np.nan)
   target[valid]=close.iloc[target_ids[valid]].to_numpy(float)
   joined[f'target_close_h{h}']=target
  if not np.isfinite(joined[all_features].to_numpy(dtype=float)).all():
   bad=joined[all_features].columns[~np.isfinite(joined[all_features].to_numpy(dtype=float)).all(axis=0)].tolist()
   raise ValueError(f'{split}: invalid features {bad}')
  joined.to_csv(out/f'consolidated_{split}.csv',index=False)
  column_rows.append({'split':split,'observations':len(joined),'columns':len(joined.columns),'filename':f'consolidated_{split}.csv'})
 pd.DataFrame(column_rows).to_csv(out/'dataset_summary.csv',index=False)
 (out/'model_feature_map.json').write_text(json.dumps(MODEL_FEATURES,indent=2),encoding='utf-8')
 rows=[]
 for model,spec in MODEL_FEATURES.items():
  rows.append({'model':model,'lstm_sequence_features':', '.join(spec['sequence']) or 'None',
    'xgboost_tabular_features':', '.join(spec['tabular']) or 'None',
    'spearman_selection':spec['selection'],
    'attention':'Yes' if model.startswith('Attention-') else 'No'})
 pd.DataFrame(rows).to_csv(out/'MODEL_FEATURE_REQUIREMENTS.csv',index=False)
 return pd.DataFrame(column_rows),pd.DataFrame(rows)
