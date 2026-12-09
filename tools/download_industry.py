"""Resumable Tushare industry history downloads; never prints credentials."""

# Shared project locations and imports, independent of the script folder.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_root = getattr(_layout_sys.modules.get('project_paths'), 'ROOT', None)
if _layout_root is None:
    _layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '_generated.py')).resolve()
    _layout_root = next(p for p in _layout_file.parents if (p / 'project_paths.py').is_file())
if str(_layout_root) not in _layout_sys.path:
    _layout_sys.path.insert(0, str(_layout_root))
from project_paths import ROOT as PROJECT_ROOT, source_path

from pathlib import Path
import argparse
import json
import os
import time
import pandas as pd
from tushare.pro.client import DataApi

ROOT = PROJECT_ROOT
DATA = ROOT / 'data/industry'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--probe', action='store_true')
    ap.add_argument('--etf', action='store_true', help='Independent bank, securities and medicine ETF checks')
    args = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    token = os.environ.get('TUSHARE_TOKEN') or (ROOT / 'token.txt').read_text(encoding='utf-8').strip()
    api = DataApi(token, timeout=25)
    log = []

    def call(name, path, **params):
        if path.exists():
            return pd.read_parquet(path)
        for attempt in range(3):
            try:
                df = api.query(name, **params)
                if df.empty:
                    log.append({'api': name, 'params': params, 'status': 'empty'})
                df.to_parquet(path, index=False)
                time.sleep(.4)
                return df
            except Exception as exc:
                msg = str(exc).replace(token, '[REDACTED]')[:250]
                if '权限' in msg or '积分' in msg or attempt == 2:
                    log.append({'api': name, 'params': params, 'error': msg})
                    print(f'{name} unavailable: {msg}', flush=True)
                    return None
                time.sleep(3 * (attempt + 1))

    classes = call('index_classify', DATA / 'classify_sw2021_l1.parquet', level='L1', src='SW2021')
    if classes is None or classes.empty:
        raise SystemExit('Cannot retrieve industry classification')
    print(f'Classification: {len(classes)} industries', flush=True)
    if args.etf:
        cache = DATA / 'etf_raw'
        cache.mkdir(exist_ok=True)
        frames = []
        for code in ['512800.SH', '512880.SH', '512010.SH']:
            info = call('fund_basic', cache / f'{code}_basic.parquet', ts_code=code, market='E')
            daily = call('fund_daily', cache / f'{code}_daily.parquet', ts_code=code, start_date='20150101', end_date='20261021')
            adj = call('fund_adj', cache / f'{code}_adj.parquet', ts_code=code, start_date='20150101', end_date='20261021')
            if info is not None:
                print('ETF metadata', code, len(info), flush=True)
            if daily is not None and adj is not None and not daily.empty and not adj.empty:
                z = daily.merge(adj[['ts_code', 'trade_date', 'adj_factor']], on=['ts_code', 'trade_date'], validate='one_to_one')
                z['adj_close'] = z.close * z.adj_factor
                z['date'] = pd.to_datetime(z.trade_date)
                frames.append(z)
                print('Adjusted ETF', code, len(z), flush=True)
        if frames:
            pd.concat(frames, ignore_index=True).to_parquet(DATA / 'etf_adjusted.parquet', index=False)
    elif args.probe:
        for flag in ['Y', 'N']:
            df = call('index_member_all', DATA / f'probe_000001_{flag}.parquet', ts_code='000001.SZ', is_new=flag)
            if df is not None:
                print('Membership', flag, len(df), df.columns.tolist(), flush=True)
                print(df.head(3).to_string(index=False), flush=True)
        df = call('sw_daily', DATA / 'probe_sw_daily.parquet', ts_code='801780.SI', start_date='20250101', end_date='20251021')
        if df is not None:
            print('SW daily', len(df), df.columns.tolist(), flush=True)
    else:
        cache = DATA / 'member_raw'
        cache.mkdir(exist_ok=True)
        rows = []
        # Query each first-level industry and status separately. Pagination avoids truncation.
        for _, row in classes.iterrows():
            code = row['index_code']
            for flag in ['Y', 'N']:
                offset = 0
                while True:
                    df = call('index_member_all', cache / f'{code}_{flag}_{offset}.parquet', l1_code=code, is_new=flag, limit=2000, offset=offset)
                    if df is None:
                        raise SystemExit('Industry history download interrupted; cache retained')
                    rows.append(df)
                    if len(df) < 2000:
                        break
                    if offset and df.equals(rows[-2]):
                        raise SystemExit('API ignores pagination; cannot guarantee completeness')
                    offset += 2000
            print(f'Membership {code}: downloaded', flush=True)
        members = pd.concat(rows, ignore_index=True).drop_duplicates()
        members.to_parquet(DATA / 'membership_history.parquet', index=False)
        print(f'Membership history: {len(members)} rows', flush=True)
        prices = pd.read_parquet(ROOT / 'data/prices.parquet', columns=['date'])
        start, end = prices.date.min().strftime('%Y%m%d'), prices.date.max().strftime('%Y%m%d')
        cache = DATA / 'index_raw'
        cache.mkdir(exist_ok=True)
        frames = []
        for code in classes.index_code:
            # One year at a time, below the API row cap and resumable.
            failed = False
            for year in range(int(start[:4]), int(end[:4]) + 1):
                df = call('sw_daily', cache / f'{code}_{year}.parquet', ts_code=code, start_date=max(start, f'{year}0101'), end_date=min(end, f'{year}1231'))
                if df is None:
                    failed = True
                    break
                frames.append(df)
            print(f'Index {code}: {"unavailable" if failed else "downloaded"}', flush=True)
            if failed:
                # Lack of permission is typically common to all SW indices.
                break
        if frames:
            pd.concat(frames, ignore_index=True).drop_duplicates().to_parquet(DATA / 'sw_daily.parquet', index=False)
    (DATA / 'download_log.json').write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
