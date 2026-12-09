"""Refresh the market inventory and backfill newly identified sector ETF candidates."""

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

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import re

import numpy as np
import pandas as pd
import requests

from download_etf_broad_validation import GROUPS
from etf_daily_review import DATA, CATEGORIES, ORIGINAL_EXCLUDE, EXTRA_EXCLUDE, atomic_json

OUT = DATA / 'coverage_expansion'


def main():
    OUT.mkdir(exist_ok=True)
    raw = OUT / 'raw'
    raw.mkdir(exist_ok=True)
    token = os.environ.get('TUSHARE_TOKEN') or (DATA.parents[1] / 'token.txt').read_text(encoding='utf8').strip()

    def query(endpoint, **params):
        with requests.Session() as session:
            session.trust_env = False
            response = session.post('https://api.tushare.pro', json=dict(
                api_name=endpoint, token=token, params=params, fields=''), timeout=25)
            response.raise_for_status()
            result = response.json()
        if result['code'] != 0:
            raise RuntimeError(str(result.get('msg')).replace(token, '[REDACTED]'))
        return pd.DataFrame(result['data']['items'], columns=result['data']['fields'])

    base = pd.read_parquet(DATA / 'selected_metadata.parquet')
    dates = pd.DatetimeIndex(sorted(pd.read_parquet(DATA / 'research_ready.parquet', columns=['date']).date.unique()))
    catalog = pd.concat([query('fund_basic', market='E', status=status) for status in ('L', 'D')], ignore_index=True)
    catalog = catalog[catalog.name.str.contains('ETF', case=False, na=False) &
                      ~catalog.name.str.contains('联接', na=False)].drop_duplicates('ts_code').copy()
    catalog['listed'] = pd.to_datetime(catalog.list_date, errors='coerce')
    text = catalog.name.fillna('') + ' ' + catalog.benchmark.fillna('')
    sector_patterns = [(name, pattern) for name, pattern in GROUPS if name in CATEGORIES]
    catalog['category_proxy'] = text.map(lambda value: next(
        (name for name, pattern in sector_patterns if re.search(pattern, value)), None))
    sector = catalog.fund_type.eq('股票型') & catalog.category_proxy.notna()
    sector &= ~text.str.contains(ORIGINAL_EXCLUDE+'|'+EXTRA_EXCLUDE, case=False, regex=True)
    existing = catalog.ts_code.isin(base.ts_code)
    today = pd.Timestamp.now(tz='Asia/Shanghai').normalize().tz_localize(None)
    catalog['coverage'] = np.select(
        [existing, ~catalog.status.eq('L'), ~sector, catalog.listed.isna() | catalog.listed.gt(today)],
        ['existing', 'historical_delisted', 'outside_sector_screen', 'not_listed_by_cutoff'],
        default='new_sector_candidate')
    candidates = catalog[catalog.coverage.eq('new_sector_candidate')].copy()
    start = dates[-300].strftime('%Y%m%d')
    end = dates[-1].strftime('%Y%m%d')

    def fetch(code):
        tables = {}
        try:
            for endpoint in ('fund_daily', 'fund_adj', 'fund_share'):
                path = raw / f'{code}_{endpoint}.parquet'
                if not path.exists():
                    frame = query(endpoint, ts_code=code, start_date=start, end_date=end)
                    if not frame.empty and (not frame.ts_code.eq(code).all() or frame.trade_date.duplicated().any()):
                        raise ValueError(f'{endpoint} returned duplicate dates or another symbol')
                    frame.to_parquet(path, index=False)
                tables[endpoint] = pd.read_parquet(path)
            daily, adj, share = (tables[name] for name in ('fund_daily', 'fund_adj', 'fund_share'))
            if daily.empty or adj.empty or share.empty:
                return code, None, 'missing_history_endpoint'
            daily = daily.merge(adj[['trade_date','adj_factor']], on='trade_date', how='left', validate='one_to_one')
            daily['date'] = pd.to_datetime(daily.trade_date, format='%Y%m%d')
            daily['adj_close'] = daily.close * daily.adj_factor
            share = share.assign(record=pd.to_datetime(share.trade_date, format='%Y%m%d'))
            daily = pd.merge_asof(daily.sort_values('date'), share[['record','fd_share']].sort_values('record'),
                                  left_on='date', right_on='record', allow_exact_matches=False)
            age = dates.searchsorted(daily.date) - dates.searchsorted(daily.record)
            daily['turnover_quality_proxy_pct'] = (daily.vol / daily.fd_share.where(daily.fd_share.gt(0))).where(
                daily.record.notna() & (age <= 5))
            if not daily.adj_close.gt(0).all() or not daily.date.isin(dates).all():
                return code, None, 'invalid_price_history'
            return code, daily, 'history_downloaded'
        except Exception as exc:
            return code, None, str(exc).replace(token, '[REDACTED]')[:200]

    print('Catalog', len(catalog), 'new sector candidates', len(candidates), flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for code, frame, status in pool.map(fetch, candidates.ts_code):
            results.append((code, frame, status))
            if len(results) % 20 == 0:
                print(len(results), 'of', len(candidates), flush=True)
    verified = {code: frame for code, frame, _ in results if frame is not None}
    if not verified:
        raise RuntimeError('No supplemental ETF price histories could be verified')
    catalog['history_status'] = catalog.ts_code.map({code: status for code, _, status in results})
    catalog['quote_count'] = catalog.ts_code.map({code: len(frame) for code, frame in verified.items()})
    catalog.to_parquet(OUT / 'market_inventory.parquet', index=False)
    # Recent listings enter the quote download universe immediately and mature under the same 252-day rule.
    new_listings = candidates[candidates.listed.gt(dates[-1])]
    for code in new_listings.ts_code:
        path = raw / f'{code}_fund_share.parquet'
        if not path.exists():
            pd.DataFrame(columns=['ts_code','trade_date','fd_share']).to_parquet(path,index=False)
    registered = candidates[candidates.ts_code.isin(verified) | candidates.listed.gt(dates[-1])]
    registered.to_parquet(OUT / 'metadata.parquet', index=False)
    pd.concat(verified.values(), ignore_index=True).to_parquet(OUT / 'research_ready.parquet', index=False)
    atomic_json(OUT / 'manifest.json', {'history_through': str(dates[-1].date()),
                'catalog_count': len(catalog), 'candidate_count': len(candidates), 'verified_count': len(verified),
                'registered_count': len(registered)})
    print('Verified', len(verified), 'of', len(candidates), flush=True)


if __name__ == '__main__':
    main()
