"""Download missing genuine turnover/PE history; resumable per-stock cache."""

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
import os
import time
import argparse
import pandas as pd
import tushare as ts

ROOT = PROJECT_ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0, help='Probe only N stocks; zero downloads all')
    args = ap.parse_args()
    token = os.environ.get('TUSHARE_TOKEN')
    if not token:
        token = (ROOT / 'token.txt').read_text(encoding='utf-8').strip()
    pro = ts.pro_api(token)
    p = pd.read_parquet(ROOT / 'data/prices.parquet', columns=['date', 'code'])
    codes = sorted(p.code.unique())
    if args.limit:
        codes = codes[:args.limit]
    cache = ROOT / 'data/basic_raw'
    cache.mkdir(exist_ok=True)
    start, end = p.date.min().strftime('%Y%m%d'), p.date.max().strftime('%Y%m%d')
    for i, code in enumerate(codes, 1):
        dest = cache / f'{code}.parquet'
        if not dest.exists():
            for attempt in range(4):
                try:
                    b = pro.daily_basic(ts_code=code, start_date=start, end_date=end, fields='ts_code,trade_date,turnover_rate,pe_ttm')
                    if b is None or b.empty:
                        raise RuntimeError('Empty daily_basic response; not cached')
                    if len(b) >= 6000:
                        raise RuntimeError('Response reached API row limit; split date range first')
                    b = b.rename(columns={'ts_code': 'code', 'trade_date': 'date'})
                    b['date'] = pd.to_datetime(b.date)
                    b.to_parquet(dest, index=False)
                    time.sleep(.4)
                    break
                except Exception as exc:
                    msg = str(exc).replace(token, '[REDACTED]')
                    if '权限' in msg or '积分' in msg or attempt == 3:
                        raise SystemExit(f'daily_basic failed: {msg[:250]}') from None
                    time.sleep(5 * (attempt + 1))
        if i % 25 == 0 or args.limit:
            print(f'{i}/{len(codes)}', flush=True)
    # Never publish a partial probe as a complete dataset.
    if not args.limit:
        out = pd.concat([pd.read_parquet(cache / f'{c}.parquet') for c in codes], ignore_index=True)
        out = out.drop_duplicates(['date', 'code']).sort_values(['date', 'code'])
        out.to_parquet(ROOT / 'data/daily_basic.parquet', index=False)
        print(f'Saved {len(out)} daily observations', flush=True)


if __name__ == '__main__':
    main()
