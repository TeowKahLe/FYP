from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from src.stage_compare import configs, forecast, HORIZONS, STAGES
from src.hybrid_enhancement import OHLC, EXTERNAL
from src.feature_catalog import BASE_FEATURES


def run(root, horizons=HORIZONS):
 root=Path(root).resolve()
 folder=root/'data'/'model_inputs'
 if not (root/'results'/'stage_compare'/'winners.csv').exists():
  raise FileNotFoundError('Run chronological comparison before final evaluation.')
 winners=pd.read_csv(root/'results'/'stage_compare'/'winners.csv')
 cfgs,_=configs(root)
 frames={k:pd.read_csv(folder/f'consolidated_{k}.csv') for k in ('train','validation','test')}
 development=pd.concat([frames['train'],frames['validation']],ignore_index=True).sort_values('row_id').reset_index(drop=True)
 test=frames['test'].sort_values('row_id').reset_index(drop=True)
 aligned=pd.read_csv(root/'data'/'processed'/'all_aligned.csv')
 end_dev=int(development.row_id.max());end_test=int(test.row_id.max())
 all_data=pd.concat([development,test],ignore_index=True)
 all_data=all_data.sort_values('row_id').reset_index(drop=True)
 out=root/'results'/'final_evaluation';out.mkdir(parents=True,exist_ok=True)
 rows=[];preds=[]
 for h in horizons:
  winner=winners[winners.horizon.eq(h)]
  if len(winner)!=1:raise ValueError(f'Expected one winner for horizon {h}')
  name=str(winner.iloc[0]['model'])
  matches=[item for item in STAGES if item[0]==name]
  if len(matches)!=1:raise ValueError(f'Unknown winning configuration: {name}')
  _,arch,att,sp,cfg_key,_=matches[0]
  c=cfgs[cfg_key]
  # Train/early-stop target dates must be observable by end of development period.
  train_candidates=all_data.index[(all_data.row_id+h<=end_dev) & (all_data.row_id<=end_dev)].to_numpy()
  stop_size=max(100,int(len(train_candidates)*.10))
  stop_start=train_candidates[-stop_size]
  fit= train_candidates[train_candidates<stop_start-h]
  stop=train_candidates[train_candidates>=stop_start]
  # The h-session future close must be inside the provided historical price range.
  score=all_data.index[(all_data.row_id>=int(test.row_id.min())) & (all_data.row_id+h<=end_test)].to_numpy()
  if not len(fit) or not len(stop) or not len(score):raise ValueError('Empty partition')
  frame=all_data.copy()
  targets=frame.row_id.to_numpy(dtype=int)+h
  valid=targets<len(aligned)
  frame['target_close']=np.nan
  frame.loc[valid,'target_close']=aligned.close.iloc[targets[valid]].to_numpy(float)
  frame['target_date']=None
  frame.loc[valid,'target_date']=aligned.date.iloc[targets[valid]].to_numpy()
  if pd.Timestamp(frame.target_date.iloc[fit[-1]])>=pd.Timestamp(frame.date.iloc[stop[0]]):
   raise ValueError('Fit target overlaps early stop')
  if pd.Timestamp(frame.target_date.iloc[stop[-1]])>=pd.Timestamp(frame.date.iloc[score[0]]):
   raise ValueError('Stop target overlaps test')
  X=frame[BASE_FEATURES].to_numpy(np.float32)
  if not np.isfinite(X).all():raise ValueError('Invalid consolidated input features')
  bundle={'aligned':aligned,'frames':{'train':frame},'tab':{'train':X},'feature_names':BASE_FEATURES}
  kind='log_return' if h==120 else 'usd_change'
  p=forecast(bundle,h,kind,c,arch,att,sp,fit,stop,score)
  actual=frame.target_close.iloc[score].to_numpy(float)
  rmse=float(np.sqrt(mean_squared_error(actual,p)))
  mae=float(mean_absolute_error(actual,p))
  mape=float(np.mean(np.abs((actual-p)/actual))*100)
  r2=float(r2_score(actual,p))
  denom=np.sum((np.abs(p-np.mean(actual))+np.abs(actual-np.mean(actual)))**2)
  ia=float(1-np.sum((p-actual)**2)/denom) if denom>0 else float('nan')
  u1=float(rmse/(np.sqrt(np.mean(actual**2))+np.sqrt(np.mean(p**2))))
  current=frame.close.iloc[score].to_numpy(float)
  da=float(np.mean(np.sign(p-current)==np.sign(actual-current))*100)
  rows.append({'horizon':h,'model':name,'n':len(score),'RMSE':rmse,'MAE':mae,'MAPE_percent':mape,'R2':r2,'IA':ia,'U1':u1,'DA_percent':da})
  preds.extend({'horizon':h,'model':name,'date':str(frame.date.iloc[i])[:10],'target_date':str(frame.target_date.iloc[i])[:10],'actual':a,'predicted':b} for i,a,b in zip(score,actual,p))
 summary=pd.DataFrame(rows);summary.to_csv(out/'metrics.csv',index=False)
 pd.DataFrame(preds).to_csv(out/'predictions.csv',index=False)
 return summary
