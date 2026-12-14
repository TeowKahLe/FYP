"""Step 03: leakage-aware daily alignment and chronological split for Brent FYP.

Input: data/cleaned/{brent,gpr,usd_index,us_crude_inventory,opec_production}.csv
Output: data/processed/{train,validation,test,all_aligned}.csv + audit JSON.

WARNING: Release delays below are *assumptions*, NOT verified point-in-time release timestamps.
For an academically rigorous backtest, replace assumed dates with actual releases/vintages.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib

START = pd.Timestamp('2013-01-02')
END = pd.Timestamp('2025-03-31')
EXTERNAL = ('gpr', 'usd_index', 'us_crude_inventory', 'opec_production')
# Availability date assumptions (calendar days); inventory observation marks week end.
# OPEC monthly date is period start: next month 15th is assumed public availability.
ASSUMED_LAGS = {'gpr': 1, 'usd_index': 1, 'us_crude_inventory': 7}
MAX_AGES = {'gpr': 14, 'usd_index': 14, 'us_crude_inventory': 28, 'opec_production': 90}
OHLC = ('open', 'high', 'low', 'close')


def load_cleaned(root: Path, name: str) -> pd.DataFrame:
    f = root / 'data' / 'cleaned' / f'{name}.csv'
    if not f.exists():
        raise FileNotFoundError(f'Missing {f}; run Step 02 cleaning first.')
    d = pd.read_csv(f)
    if 'date' not in d:
        raise ValueError(f'{f.name} must have a date column.')
    d['date'] = pd.to_datetime(d['date'], errors='raise')
    if d.date.duplicated().any():
        raise ValueError(f'{name}: duplicate dates in cleaned data.')
    return d.sort_values('date').reset_index(drop=True)


def asof_join(base: pd.DataFrame, d: pd.DataFrame, name: str) -> pd.DataFrame:
    d = d[['date', 'value']].copy()
    if d['value'].isna().any():
        raise ValueError(f'{name}: missing values in cleaned data')
    if name == 'opec_production':
        # e.g. Jan observation -> assumed available Feb 15. Dates mean production months.
        d['available_date'] = (d['date'] + pd.offsets.MonthBegin(1)) + pd.Timedelta(days=14)
    else:
        d['available_date'] = d['date'] + pd.to_timedelta(ASSUMED_LAGS[name], unit='D')
    d = d.rename(columns={'date': f'{name}_observation_date', 'value': name})
    d = d.sort_values('available_date').drop_duplicates('available_date', keep='last')
    out = pd.merge_asof(
        base.sort_values('date'),
        d[['available_date', f'{name}_observation_date', name]].sort_values('available_date'),
        left_on='date', right_on='available_date', direction='backward',
    )
    out = out.rename(columns={'available_date': f'{name}_available_date'})
    observation = out[f'{name}_observation_date']
    avail = out[f'{name}_available_date']
    out[f'{name}_age_days'] = (out['date'] - observation).dt.days
    stale = (out['date'] - avail).dt.days > MAX_AGES[name]
    out.loc[stale, name] = np.nan
    if (out.loc[out[name].notna(), f'{name}_available_date'] > out.loc[out[name].notna(), 'date']).any():
        raise AssertionError(f'Future leakage in {name} as-of merge')
    return out


def prepare(root: Path, train_ratio: float = .70, val_ratio: float = .10, history: int = 30):
    root = Path(root).resolve()
    out_dir = root / 'data' / 'processed'
    audit_dir = root / 'results' / 'preprocessing'
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    model_dir = root / 'models'
    model_dir.mkdir(parents=True, exist_ok=True)
    if not (0 < train_ratio < 1 and 0 < val_ratio < 1 and train_ratio + val_ratio < 1):
        raise ValueError('Invalid split ratios')
    if history < 1:
        raise ValueError('history must be positive')

    brent = load_cleaned(root, 'brent')
    missing = set(OHLC) - set(brent.columns)
    if missing:
        raise ValueError(f'Brent missing OHLC columns: {missing}')
    brent = brent.loc[brent.date.between(START, END), ['date', *OHLC]].copy()
    for col in OHLC:
        brent[col] = pd.to_numeric(brent[col], errors='raise')
    if brent[list(OHLC)].isna().any().any() or (brent[list(OHLC)] <= 0).any().any():
        raise ValueError('Invalid Brent OHLC rows')

    aligned = brent.copy()
    for name in EXTERNAL:
        aligned = asof_join(aligned, load_cleaned(root, name), name)
    # Forecast target belongs to following Brent trading session, not following calendar day.
    aligned['target_date'] = aligned['date'].shift(-1)
    aligned['target_close'] = aligned['close'].shift(-1)
    aligned['target_return'] = aligned['target_close'] / aligned['close'] - 1
    aligned['row_id'] = np.arange(len(aligned))
    # Use all available past OHLC records for sequences; earlier rows cannot make 30-session input.
    aligned['has_history'] = aligned['row_id'] >= history - 1
    # Export full aligned dataset before filtering to make missing values auditable.
    aligned.to_csv(out_dir / 'all_aligned.csv', index=False, date_format='%Y-%m-%d')
    candidate = aligned.dropna(subset=['target_date', 'target_close', *EXTERNAL])
    candidate = candidate.loc[candidate.has_history].copy().reset_index(drop=True)
    if len(candidate) < 100:
        raise ValueError('Fewer than 100 eligible rows. Inspect missing indicators / stale limits.')
    n = len(candidate)
    n_train, n_val = int(n * train_ratio), int(n * val_ratio)
    split = {
        'train': candidate.iloc[:n_train].copy(),
        'validation': candidate.iloc[n_train:n_train+n_val].copy(),
        'test': candidate.iloc[n_train+n_val:].copy(),
    }
    # There is no leakage from calendar ordering, but note target session can overlap
    # next row's feature date. The final train target can equal first validation feature date.
    # Purge a single boundary row to make train targets strictly earlier than next split's features.
    for earlier, later in [('train', 'validation'), ('validation', 'test')]:
        bound = split[later]['date'].iloc[0]
        split[earlier] = split[earlier].loc[split[earlier]['target_date'] < bound].copy()
        if split[earlier].empty:
            raise ValueError('Split empty after boundary purging')
    if not (split['train']['target_date'].max() < split['validation']['date'].min()
            and split['validation']['target_date'].max() < split['test']['date'].min()):
        raise AssertionError('Cross-boundary forecast leakage')

    scaler = MinMaxScaler()
    scaler.fit(split['train'][list(OHLC)])
    joblib.dump(scaler, model_dir / 'ohlc_minmax_train.joblib')
    # Reuse scaler on all windows; do NOT fit a new scaler on later partitions.
    # Exports stay in dollars: normalization happens when a model builds LSTM windows.
    for name, frame in split.items():
        frame.to_csv(out_dir / f'{name}.csv', index=False, date_format='%Y-%m-%d')

    report = {
        'study_start': str(START.date()), 'study_end': str(END.date()),
        'target': 'next Brent trading session close USD/barrel',
        'brent_clean_rows': len(brent), 'eligible_rows_before_purge': n,
        'eligible_rows_after_purge': sum(len(x) for x in split.values()),
        'dropped_eligible_boundary_rows': n - sum(len(x) for x in split.values()),
        'model_history_sessions': history,
        'information_availability': 'ASSUMED delays, NOT verified actual publication timestamps',
        'assumed_delay_days': ASSUMED_LAGS,
        'opec_rule': 'production month assumed released 15th of following month',
        'max_staleness_since_availability_days': MAX_AGES,
        'feature_columns': [*OHLC, *EXTERNAL],
        'split_summary': {k: {
            'rows': len(v), 'first_feature_date': str(v.date.min().date()),
            'last_feature_date': str(v.date.max().date()),
            'first_target_date': str(v.target_date.min().date()),
            'last_target_date': str(v.target_date.max().date())} for k,v in split.items()},
        'excluded_missing_or_stale_by_feature': {k: int(aligned[k].isna().sum()) for k in EXTERNAL},
        'excluded_missing_target_rows': int(aligned.target_close.isna().sum()),
        'important_limitations': [
            'No provider-specific true release-date database is used. Historical leakage cannot be completely ruled out.',
            'OHLC and external indicators are assumed available at the forecast origin (after the session close).',
            'An independent, untouched final evaluation period is recommended when iterating on prior test results.',
        ],
    }
    with open(audit_dir / 'preprocessing_audit.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    pd.DataFrame([{'split': k, **v} for k,v in report['split_summary'].items()]).to_csv(
        audit_dir / 'split_summary.csv', index=False)
    return report, split


def make_lstm_windows(root: Path, split: str = 'train', history: int = 30):
    """Scaled OHLC arrays with correct original row_id lookbacks (no skipped-day compression).

    For each sample from split, use the actual previous 'history' Brent rows, even when
    some intermediate days were ineligible due to missing external indicators.
    """
    root = Path(root).resolve()
    aligned = pd.read_csv(root/'data'/'processed'/'all_aligned.csv')
    samples = pd.read_csv(root/'data'/'processed'/f'{split}.csv')
    scaler = joblib.load(root/'models'/'ohlc_minmax_train.joblib')
    all_scaled = scaler.transform(aligned[list(OHLC)])
    x = []
    for pos in samples['row_id'].astype(int).values:
        if pos-history+1 < 0:
            raise ValueError('Insufficient history')
        x.append(all_scaled[pos-history+1:pos+1])
    return np.asarray(x, dtype=np.float32), samples['target_close'].to_numpy(dtype=np.float32), samples


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--history', type=int, default=30)
    args=parser.parse_args()
    report,_=prepare(args.root, history=args.history)
    print(json.dumps(report['split_summary'], indent=2))
    print('Saved processed data and preprocessing audit. Release dates remain ASSUMPTIONS.')

if __name__ == '__main__':
    main()
