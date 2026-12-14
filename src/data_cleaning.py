"""Source-specific cleaning for Brent FYP. No cross-frequency imputation or train/test transforms.

Run from the FYP project root: python src/data_cleaning.py
Input: data/raw/; Output: data/cleaned/ and results/data_cleaning/.
"""
from __future__ import annotations

from pathlib import Path
import json
import re
import pandas as pd
import numpy as np

START = pd.Timestamp('2013-01-02')
END = pd.Timestamp('2025-03-31')
SPEC = {
    'brent': ['brent.csv', 'Brent Oil Futures Historical Data*.csv'],
    'gpr': ['gpr.csv', 'data_gpr_daily_recent*.xls', 'data_gpr_daily_recent*.xlsx'],
    'usd_index': ['usd_index.csv', 'DTWEXBGS*.csv'],
    'us_crude_inventory': ['us_crude_inventory.csv', 'Weekly_U.S._Ending_Stocks_of_Crude_Oil*.csv'],
    'opec_production': ['opec_production.csv', 'OPEC oil production*.csv'],
}


def locate(raw: Path, patterns: list[str]) -> Path:
    for pattern in patterns:
        hits = sorted(raw.glob(pattern), key=lambda p: (-p.stat().st_size, p.name))
        if hits:
            return hits[0]
    raise FileNotFoundError(f'No file found in {raw} matching: {patterns}')


def _read_csv(path: Path, skiprows: int = 0) -> pd.DataFrame:
    return pd.read_csv(path, encoding='utf-8-sig', skiprows=skiprows)


def read_raw(name: str, path: Path) -> pd.DataFrame:
    if name == 'gpr' and path.suffix.lower() in ('.xls', '.xlsx'):
        preview = pd.read_excel(path, sheet_name=0, header=None, nrows=18)
        header = None
        for i, row in preview.iterrows():
            cells = [str(v).strip().lower() for v in row if pd.notna(v)]
            if any(v in ('gprd','gpr','gpr_daily') for v in cells) and any('date' in v or v == 'day' for v in cells):
                header = int(i)
                break
        if header is None:
            raise ValueError(f'Could not locate GPR header in {path.name}. Inspect the first 18 rows.')
        return pd.read_excel(path, sheet_name=0, header=header)
    if name == 'us_crude_inventory':
        with path.open(encoding='utf-8-sig') as f:
            header_line = next((i for i, line in enumerate(f) if line.lstrip().lower().startswith('week of,')), None)
        if header_line is None:
            raise ValueError(f'Cannot find "Week of" header in {path.name}')
        return _read_csv(path, skiprows=header_line)
    return _read_csv(path)


def _col(df: pd.DataFrame, choices: list[str], contains: str | None = None) -> str:
    matching = {str(c).strip().lower(): c for c in df.columns}
    for name in choices:
        if name.lower() in matching:
            return matching[name.lower()]
    if contains:
        for c in df.columns:
            if contains.lower() in str(c).lower():
                return c
    raise ValueError(f'Missing expected column {choices}, existing columns: {list(df.columns)}')


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype('string').str.strip().str.replace(',', '', regex=False).replace({'': pd.NA, '.': pd.NA, 'NA': pd.NA, 'N/A': pd.NA}), errors='coerce')


def _date(s: pd.Series, fmt: str | None = None) -> pd.Series:
    text = s.astype('string').str.strip().str.replace(r'\.0$', '', regex=True)
    if fmt:
        return pd.to_datetime(text, format=fmt, errors='coerce')
    digits = text.dropna().str.fullmatch(r'\d{8}')
    if len(digits) and digits.mean() > .8:
        return pd.to_datetime(text, format='%Y%m%d', errors='coerce')
    return pd.to_datetime(text, errors='coerce')


def standardize(name: str, raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if name == 'brent':
        date = _date(df[_col(df, ['Date', 'date'])], '%m/%d/%Y')
        out = pd.DataFrame({'date': date})
        fields = {'open': ['Open'], 'high': ['High'], 'low': ['Low'], 'close': ['Close','Price']}
        for key, candidates in fields.items():
            out[key] = _num(df[_col(df, candidates)])
        return out
    if name == 'usd_index':
        return pd.DataFrame({'date': _date(df[_col(df, ['observation_date','date'])]), 'value': _num(df[_col(df, ['DTWEXBGS','value'])])})
    if name == 'gpr':
        return pd.DataFrame({'date': _date(df[_col(df,['date','Date','day'],'date')]), 'value': _num(df[_col(df,['GPRD','GPR','value'],'gpr')])})
    if name == 'us_crude_inventory':
        return pd.DataFrame({'date': _date(df[_col(df, ['Week of','date'])], None), 'value': _num(df[_col(df,['WCRSTUS1','value'],'Thousand Barrels')])})
    if name == 'opec_production':
        return pd.DataFrame({'date': _date(df[_col(df,['Date','date'])], '%Y-%m'), 'value': _num(df[_col(df,['OPEC Oil Production (Mb/d)','value'],'OPEC Oil Production')])})
    raise ValueError(f'Unsupported source: {name}')


def clean_source(name: str, frame: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Keep valid observed values; never fabricate/impute. For duplicates, retain last valid row only.

    The duplicate rule is documented for auditing; conflicting duplicate observations get flagged.
    A settlement close outside intraday high/low is flagged, not automatically discarded.
    """
    df = frame.copy()
    required = ['open','high','low','close'] if name == 'brent' else ['value']
    before = len(df)
    invalid_date = df['date'].isna()
    outside = df['date'].notna() & ~df['date'].between(START, END)
    missing = df[required].isna().any(axis=1)
    nonpositive = (df[required].le(0)).any(axis=1)
    issue = pd.DataFrame({'date': df['date'], 'invalid_date': invalid_date, 'outside_study_period': outside,
                          'missing_required': missing, 'nonpositive': nonpositive})
    invalid_range = pd.Series(False, index=df.index)
    settlement_warning = pd.Series(False, index=df.index)
    open_warning = pd.Series(False, index=df.index)
    if name == 'brent':
        invalid_range = (df['high'] < df['low'])
        # Futures settlement/last prices may differ from traded intraday range.
        settlement_warning = (df['close'] > df['high']) | (df['close'] < df['low'])
        open_warning = (df['open'] > df['high']) | (df['open'] < df['low'])
        issue['high_less_than_low'] = invalid_range
        issue['close_outside_high_low_review'] = settlement_warning
        issue['open_outside_high_low_review'] = open_warning
    bad = invalid_date | outside | missing | nonpositive | invalid_range
    valid = df.loc[~bad].copy()
    valid = valid.sort_values('date', kind='stable')
    duplicate_rows = int(valid.duplicated('date').sum())
    duplicate_conflicts = 0
    if duplicate_rows:
        gr = valid.groupby('date', sort=False)[required].nunique(dropna=False)
        duplicate_conflicts = int((gr > 1).any(axis=1).sum())
    valid = valid.drop_duplicates(subset=['date'], keep='last').reset_index(drop=True)
    issue['removed'] = bad
    issue['issue_type'] = issue.drop(columns=['date','removed']).apply(lambda r: ', '.join(r.index[r.fillna(False)]) or 'none', axis=1)
    issues = issue.loc[(issue['issue_type'] != 'none')].copy()
    stats = {'source':name, 'raw_rows':int(before), 'removed_invalid_date':int(invalid_date.sum()),
             'removed_outside_period':int((outside & ~invalid_date).sum()),
             'rows_missing_required':int(missing.sum()), 'rows_nonpositive':int(nonpositive.sum()),
             'rows_invalid_high_low':int(invalid_range.sum()),
             'review_close_outside_range':int(settlement_warning.sum()),
             'review_open_outside_range':int(open_warning.sum()),
             'removed_invalid_or_out_of_period':int(bad.sum()),
             'duplicate_rows_removed':duplicate_rows,
             'conflicting_duplicate_dates':duplicate_conflicts,
             'clean_rows':int(len(valid)),
             'first_date':str(valid['date'].min().date()) if len(valid) else None,
             'last_date':str(valid['date'].max().date()) if len(valid) else None}
    if valid.empty:
        raise ValueError(f'{name}: no clean rows remain. Check column formats and study dates.')
    return valid, stats, issues


def process_all(root: Path) -> tuple[pd.DataFrame, dict[str, Path]]:
    root = Path(root).resolve()
    raw_dir, cleaned_dir, report_dir = root/'data'/'raw', root/'data'/'cleaned', root/'results'/'data_cleaning'
    cleaned_dir.mkdir(parents=True,exist_ok=True)
    report_dir.mkdir(parents=True,exist_ok=True)
    rows, sources = [], {}
    for name, patterns in SPEC.items():
        path = locate(raw_dir, patterns)
        sources[name] = path
        source = read_raw(name, path)
        normalized = standardize(name, source)
        clean, summary, issues = clean_source(name, normalized)
        summary['input_file'] = path.name
        clean.to_csv(cleaned_dir/f'{name}.csv', index=False, date_format='%Y-%m-%d')
        issues.to_csv(report_dir/f'{name}_quality_flags.csv', index=False, date_format='%Y-%m-%d')
        rows.append(summary)
    report = pd.DataFrame(rows)
    report.to_csv(report_dir/'cleaning_summary.csv', index=False)
    with (report_dir/'cleaning_summary.json').open('w',encoding='utf-8') as f:
        json.dump(rows,f,indent=2)
    return report, sources


if __name__ == '__main__':
    root = Path.cwd()
    if not (root/'data'/'raw').is_dir():
        root = Path(__file__).resolve().parents[1]
    summary, paths = process_all(root)
    print('Input sources:')
    for name,path in paths.items():print(f'  {name}: {path}')
    print('\nCleaning summary:')
    print(summary.to_string(index=False))
    print(f'\nSaved CSVs: {root / "data" / "cleaned"}')
    print(f'Quality reports: {root / "results" / "data_cleaning"}')
