"""Resumable supplementary OHLC, exchange price limits and historical names."""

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
import os, time, argparse, json
import pandas as pd
import tushare as ts
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT=PROJECT_ROOT

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--limit',type=int,default=0);ap.add_argument('--workers',type=int,default=3);a=ap.parse_args()
    token=os.environ.get('TUSHARE_TOKEN') or (ROOT/'token.txt').read_text(encoding='utf-8').strip()
    pro=ts.pro_api(token)
    p=pd.read_parquet(ROOT/'data/prices.parquet',columns=['date','code'])
    codes=sorted(p.code.unique());start=p.date.min().strftime('%Y%m%d');end=p.date.max().strftime('%Y%m%d')
    dest=ROOT/'data/weekly_stocks';dest.mkdir(exist_ok=True)
    jobs={'daily':('ts_code,trade_date,open,high,low,close,pre_close,vol,amount',6000),
          'stk_limit':('ts_code,trade_date,up_limit,down_limit',5800),
          'namechange':('ts_code,name,start_date,end_date,ann_date,change_reason',10000)}
    def fetch(code):
        for api,(fields,cap) in jobs.items():
            path=dest/f'{code}_{api}.parquet'
            if path.exists():continue
            for attempt in range(4):
                try:
                    kwargs={'ts_code':code,'fields':fields}
                    if api!='namechange':kwargs.update(start_date=start,end_date=end)
                    z=getattr(pro,api)(**kwargs)
                    if z is None or (z.empty and api!='namechange'):raise RuntimeError(f'Empty {api}')
                    if len(z)>=cap:raise RuntimeError(f'{api} reached row limit')
                    z.to_parquet(path,index=False);time.sleep(.22);break
                except Exception as exc:
                    msg=str(exc).replace(token,'[REDACTED]')
                    if attempt==3 or '权限' in msg or '积分' in msg:raise SystemExit(f'{api}: {msg[:200]}') from None
                    time.sleep(2*(attempt+1))
        return code
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(fetch,c) for c in (codes[:a.limit] if a.limit else codes)]
        for i,future in enumerate(as_completed(futures),1):
            future.result()
            if i%25==0 or a.limit:print(f'{i}/{a.limit or len(codes)}',flush=True)
    if not a.limit:
        counts={}
        for api in jobs:
            z=pd.concat([pd.read_parquet(dest/f'{c}_{api}.parquet') for c in codes],ignore_index=True)
            z.to_parquet(dest/f'{api}.parquet',index=False);counts[api]=len(z)
        (dest/'manifest.json').write_text(json.dumps(dict(start=start,end=end,codes=len(codes),rows=counts),indent=2),encoding='utf-8')
        print(counts,flush=True)

if __name__=='__main__':main()
