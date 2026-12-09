"""Separate rate cache so historical research fingerprints remain unchanged."""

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

from io import StringIO
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import requests
from etf_dashboard_backtests import OUT,ROOT

def main(end=None):
 OUT.mkdir(exist_ok=True);cache=OUT/'rate_raw';cache.mkdir(exist_ok=True)
 old=pd.read_parquet(ROOT/'data/china_cgb_1y.parquet');jobs=[]
 cutoff=pd.Timestamp(end) if end is not None else pd.Timestamp('2026-11-11')
 for first,last in [('2009-12-15','2019-12-17'),('2026-11-03',str(cutoff.date()))]:
  for start in pd.date_range(first,last,freq='90D'):jobs.append((start,min(start+pd.Timedelta(days=89),pd.Timestamp(last))))
 def worker(pair):
  begin,end=pair;path=cache/f'{begin:%Y%m%d}_{end:%Y%m%d}.parquet'
  if path.exists():return pd.read_parquet(path)
  s=requests.Session();s.trust_env=False
  r=s.get('https://yield.chinabond.com.cn/cbweb-pbc-web/pbc/historyQuery',params=dict(startDate=str(begin.date()),endDate=str(end.date()),gjqx='1',qxId='hzsylqx',locale='cn_ZH'),timeout=35);r.raise_for_status()
  table=pd.read_html(StringIO(r.text))[-1];table=table[table.iloc[:,0].eq('中债国债收益率曲线')]
  z=pd.DataFrame({'date':pd.to_datetime(table.iloc[:,1]),'yield_pct':pd.to_numeric(table.iloc[:,4])})
  if z.empty or not z.date.between(begin,end).all():raise ValueError('Invalid ChinaBond response')
  z.to_parquet(path,index=False);return z
 with ThreadPoolExecutor(max_workers=4) as pool:parts=list(pool.map(worker,jobs))
 z=pd.concat([old,*parts]).drop_duplicates('date').sort_values('date');z.to_parquet(OUT/'rates.parquet',index=False)
 print('RATES',len(z),z.date.min(),z.date.max(),flush=True)

if __name__=='__main__':main()
