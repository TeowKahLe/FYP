"""Causal technical features; compute on the continuous historical OHLC table.

Only prices observed at the forecast origin t are used. These transformations
are deterministic and do not fit on validation labels. Model-dependent feature
selection and scalers are fitted on the early TRAIN partition in hybrid_enhancement.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

FEATURE_GROUPS = {
    'Return History': ['log_return_1','log_return_3','log_return_5','log_return_10'],
    'EMA Trends': ['ema_5','ema_10','ema_20','ema_gap_5_20','close_vs_ema20'],
    'Momentum and Oscillators': ['momentum_3','momentum_5','momentum_10','rsi_14','macd','macd_signal'],
    'Volatility and Price Range': ['true_range','atr_14','realized_vol_10','realized_vol_20','bollinger_width_20','range_percent'],
}
FEATURE_GROUPS['All Engineered Features'] = [c for group in FEATURE_GROUPS.values() for c in group]


def create_engineered_features(aligned: pd.DataFrame) -> pd.DataFrame:
    """Build causal features from a strictly ordered OHLC history.

    EMA/RSI/MACD definitions are conventional *adaptations*; they are not
    claimed to reproduce any author's complete proprietary indicator pipeline.
    """
    required = {'row_id','open','high','low','close'}
    if not required.issubset(aligned.columns):
        raise ValueError(f'Missing required columns: {sorted(required-set(aligned.columns))}')
    if aligned['row_id'].duplicated().any() or not aligned['row_id'].is_monotonic_increasing:
        raise ValueError('row_id must be unique, increasing and aligned to the price history')
    df = aligned.copy()
    close, high, low = (pd.to_numeric(df[c],errors='raise').astype(float) for c in ('close','high','low'))
    if not np.isfinite(df[['open','high','low','close']].to_numpy(dtype=float)).all() or (close<=0).any():
        raise ValueError('Invalid OHLC history')
    for n in (1,3,5,10):
        df[f'log_return_{n}'] = np.log(close/close.shift(n))
    for n in (5,10,20):
        df[f'ema_{n}'] = close.ewm(span=n,adjust=False).mean()
    df['ema_gap_5_20'] = df['ema_5']-df['ema_20']
    df['close_vs_ema20'] = (close/df['ema_20'])-1
    for n in (3,5,10):
        df[f'momentum_{n}'] = close-close.shift(n)
    delta = close.diff()
    up = delta.clip(lower=0)
    down = (-delta).clip(lower=0)
    avg_up = up.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    avg_down = down.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    # correct limiting values: 100 when all gains; 50 when no movement
    rs = avg_up / avg_down.replace(0, np.nan)
    rsi = 100-100/(1+rs)
    df['rsi_14'] = rsi.where(avg_down.ne(0), np.where(avg_up.eq(0),50.,100.))
    ema12 = close.ewm(span=12,adjust=False).mean()
    ema26 = close.ewm(span=26,adjust=False).mean()
    df['macd'] = ema12-ema26
    df['macd_signal'] = df['macd'].ewm(span=9,adjust=False).mean()
    prev = close.shift(1)
    df['true_range'] = pd.concat([high-low, (high-prev).abs(), (low-prev).abs()],axis=1).max(axis=1)
    df['atr_14'] = df['true_range'].rolling(14,min_periods=14).mean()
    r = np.log(close/close.shift(1))
    for n in (10,20):
        df[f'realized_vol_{n}'] = r.rolling(n,min_periods=n).std()
    mean20 = close.rolling(20,min_periods=20).mean()
    std20 = close.rolling(20,min_periods=20).std()
    df['bollinger_width_20'] = 4*std20/mean20
    df['range_percent'] = (high-low)/close
    return df


def extend_experiment_data(data: dict, group_name: str) -> dict:
    """Create a new tabular matrix without altering the common train/validation labels.

    Requires data from src.hybrid_enhancement.load_data(root). The all_aligned
    history has already been truncated at the final validation forecast origin.
    """
    if group_name not in FEATURE_GROUPS and group_name != 'Existing Features':
        raise KeyError(f'Unknown group {group_name}')
    out = dict(data)
    out['tab'] = {k:v.copy() for k,v in data['tab'].items()}
    out['feature_names'] = list(data['feature_names'])
    if group_name == 'Existing Features':
        return out
    enriched = create_engineered_features(data['aligned'])
    new_names = FEATURE_GROUPS[group_name]
    for split, frame in data['frames'].items():
        pos=frame['row_id'].to_numpy(dtype=int)
        subset = enriched.iloc[pos]
        if not np.array_equal(subset.row_id.to_numpy(dtype=int),pos):
            raise AssertionError('row_id/feature alignment mismatch')
        values = subset[new_names].to_numpy(dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError(f'New features contain NaN/inf in {split}; check lookback and data dates')
        out['tab'][split] = np.column_stack((out['tab'][split],values))
    out['feature_names'] += new_names
    return out
