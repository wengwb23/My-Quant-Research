"""Cache month-signal daily_basic market caps without modifying old data."""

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
from concurrent.futures import ThreadPoolExecutor, as_completed
import os, time
import pandas as pd
import tushare as ts

ROOT=PROJECT_ROOT

def main():
    z=pd.read_parquet(ROOT/'research/results/research_monthly_hierarchy_results/feature_panel.parquet')
    dates=sorted(z.signal.dt.strftime('%Y%m%d').unique());codes=set(z.code)
    dest=ROOT/'data/monthly_stock_size';dest.mkdir(exist_ok=True)
    token=os.environ.get('TUSHARE_TOKEN') or (ROOT/'token.txt').read_text(encoding='utf8').strip()
    pro=ts.pro_api(token)
    def fetch(date):
        p=dest/f'{date}.parquet'
        if p.exists():return
        for attempt in range(4):
            try:
                a=pro.daily_basic(trade_date=date,fields='ts_code,trade_date,circ_mv,total_mv,turnover_rate_f')
                if a is None or a.empty or len(a)>=6000:raise RuntimeError('Empty or possibly truncated response')
                a=a[a.ts_code.isin(codes)].copy();a.to_parquet(p,index=False);time.sleep(.25);return
            except Exception as exc:
                message=str(exc).replace(token,'[REDACTED]')
                if attempt==3 or '权限' in message or '积分' in message:raise RuntimeError(message[:220]) from None
                time.sleep(attempt+1)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(fetch,date) for date in dates]
        for i,f in enumerate(as_completed(futures),1):
            f.result()
            if i%20==0:print(f'{i}/{len(dates)} signal dates',flush=True)
    a=pd.concat([pd.read_parquet(dest/f'{date}.parquet') for date in dates],ignore_index=True)
    a=a.rename(columns={'ts_code':'code','trade_date':'signal'});a['signal']=pd.to_datetime(a.signal)
    assert not a.duplicated(['signal','code']).any()
    a.to_parquet(dest/'monthly_size.parquet',index=False)
    print(f'Saved {len(a)} stock dates; missing circ_mv={a.circ_mv.isna().sum()}',flush=True)

if __name__=='__main__':main()
