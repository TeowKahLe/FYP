"""Shared, model-agnostic evaluation for one-session-ahead Brent PRICE forecasts.

Confusion matrix is for the binary DIRECTION task (up/down), not exact price
regression. Flat movements are excluded from direction scoring by default.
All comparisons should use identical target_date rows/splits, and a fixed tolerance.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd


def _numeric(a, label):
    a = np.asarray(a, dtype=float).reshape(-1)
    if not len(a) or not np.isfinite(a).all():
        raise ValueError(f'{label} must be nonempty and finite')
    return a


def evaluate(y_true, y_pred, current_close, *, tolerance_usd=1.0, movement_epsilon=0.0):
    """TP: actual UP + predicted UP; TN: actual DOWN + predicted DOWN.

    Excludes *actual or predicted* flat movements (abs(change)<=epsilon) from
    the 2x2 direction matrix. Flat counts are disclosed, not silently treated
    as 'down'. Precision/recall/F1 use zero_division=0. R2 is NaN for n<2.
    """
    a, p, c = (_numeric(v, label) for v, label in [
        (y_true, 'actual'), (y_pred, 'predicted'), (current_close, 'current_close')])
    if not (len(a) == len(p) == len(c)):
        raise ValueError('Actual, predicted and current close must have equal length')
    if (a <= 0).any() or (c <= 0).any():
        raise ValueError('Brent actual and current prices must be positive')
    if tolerance_usd < 0 or movement_epsilon < 0:
        raise ValueError('Tolerances must be nonnegative')
    from sklearn.metrics import r2_score
    err = p-a
    mae = float(np.abs(err).mean())
    rmse = float(np.sqrt(np.mean(err**2)))
    mape = float(np.mean(np.abs(err/a))*100)
    correct_price = np.abs(err) <= tolerance_usd
    actual_change, predicted_change = a-c, p-c
    flat_actual = np.abs(actual_change) <= movement_epsilon
    flat_pred = np.abs(predicted_change) <= movement_epsilon
    valid = ~(flat_actual | flat_pred)
    au, pu = actual_change[valid] > 0, predicted_change[valid] > 0
    tp = int(np.sum(au & pu))
    fp = int(np.sum(~au & pu))
    tn = int(np.sum(~au & ~pu))
    fn = int(np.sum(au & ~pu))
    count = tp+tn+fp+fn
    precision = tp/(tp+fp) if tp+fp else 0.
    recall = tp/(tp+fn) if tp+fn else 0.
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.
    return dict(
        observations=len(a), MAE=mae, RMSE=rmse, MAPE_percent=mape,
        R2=float(r2_score(a,p)) if len(a)>1 else np.nan,
        price_tolerance_usd=float(tolerance_usd),
        price_correct=int(correct_price.sum()),
        price_incorrect=int((~correct_price).sum()),
        price_within_tolerance_percent=float(correct_price.mean()*100),
        direction_epsilon_usd=float(movement_epsilon),
        direction_evaluated=count,
        direction_excluded_flat=int((~valid).sum()),
        TP=tp, FP=fp, TN=tn, FN=fn,
        direction_correct=tp+tn, direction_incorrect=fp+fn,
        direction_accuracy_percent=100*(tp+tn)/count if count else np.nan,
        direction_precision_up=precision,
        direction_recall_up=recall,
        direction_F1_up=f1,
    )


def evaluate_predictions(predictions: pd.DataFrame, *, tolerance_usd=1.0, movement_epsilon=0.0,
                         require_identical_dates=True):
    cols={'model','split','target_date','actual','predicted','current_close'}
    missing=cols-set(predictions.columns)
    if missing: raise ValueError(f'Prediction table missing columns {sorted(missing)}')
    if predictions.duplicated(['model','split','target_date']).any():
        raise ValueError('Repeated model/split/target_date keys')
    result=[]
    for split, part in predictions.groupby('split',sort=False):
        if require_identical_dates:
            date_sets={m:set(g['target_date'].astype(str)) for m,g in part.groupby('model')}
            if len({frozenset(s) for s in date_sets.values()})>1:
                raise ValueError(f'{split}: models have different target dates; comparison not fair')
            # Also make sure model labels compare the very same actual values and origin closes.
            unique_a=part.groupby('target_date')[['actual','current_close']].nunique(dropna=False)
            if (unique_a>1).any().any():
                raise ValueError(f'{split}: different actual/current prices for same target dates')
        for model,g in part.groupby('model',sort=False):
            result.append({'split':split,'model':model, **evaluate(g.actual,g.predicted,g.current_close,
                          tolerance_usd=tolerance_usd, movement_epsilon=movement_epsilon)})
    return pd.DataFrame(result)


def save_reports(predictions_csv, results_dir, *, tolerance_usd=1.0, movement_epsilon=0.0):
    """Reads predictions.csv from ANY model family and saves comparable metrics + heatmaps."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    df=pd.read_csv(predictions_csv)
    scores=evaluate_predictions(df, tolerance_usd=tolerance_usd, movement_epsilon=movement_epsilon)
    out=Path(results_dir); out.mkdir(parents=True,exist_ok=True)
    scores.to_csv(out/'shared_evaluation_metrics.csv',index=False)
    for _,r in scores.iterrows():
        matrix=np.array([[r.TN,r.FP],[r.FN,r.TP]],dtype=int)
        fig,ax=plt.subplots(figsize=(5,4))
        img=ax.imshow(matrix,cmap='Blues')
        for (i,j),v in np.ndenumerate(matrix):
            ax.text(j,i,str(v),ha='center',va='center',color='white' if v>matrix.max()/2 else 'black')
        ax.set_xticks([0,1],['Predicted Down','Predicted Up'])
        ax.set_yticks([0,1],['Actual Down','Actual Up'])
        ax.set_xlabel('Predicted direction'); ax.set_ylabel('Actual direction')
        ax.set_title(f"{r['model']} — {r['split']}\nDirection classification (n={r['direction_evaluated']})")
        fig.colorbar(img,ax=ax,shrink=.8)
        fig.tight_layout()
        import re
        slug=lambda s:re.sub(r'[^a-zA-Z0-9_-]+','_',str(s)).strip('_')
        fig.savefig(out/f"confusion_{slug(r['split'])}_{slug(r['model'])}.png",dpi=150)
        plt.close(fig)
    return scores
