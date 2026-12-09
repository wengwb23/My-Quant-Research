"""Fund NAV supplement to the all-ETF warehouse, separate from exchange prices."""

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
import sys,json
import pandas as pd
from download_etf_full_history import Client,DEST,ranged,save

def main():
 sys.stdout.reconfigure(encoding='utf-8');api=Client();meta=pd.read_parquet(DEST/'catalog.parquet');end=pd.Timestamp('2026-11-12')
 def fetch(row):
  path=DEST/'nav'/f'{row.ts_code}.parquet'
  try:
   if path.exists():z=pd.read_parquet(path)
   else:
    start=max(pd.Timestamp('2010-01-01'),row.listed) if pd.notna(row.listed) else pd.Timestamp('2010-01-01')
    stop=min(end,row.ended) if pd.notna(row.ended) else end
    z=ranged(api,'fund_nav',row.ts_code,start,stop);save(z,path)
   return dict(code=row.ts_code,rows=len(z),ok=True)
  except Exception as exc:return dict(code=row.ts_code,rows=0,ok=False,error=str(exc)[:250])
 rows=[]
 with ThreadPoolExecutor(max_workers=8) as pool:
  for result in pool.map(fetch,list(meta.itertuples())):
   rows.append(result)
   if len(rows)%100==0:
    print('NAV_PROGRESS',len(rows),len(meta),'ERRORS',sum(not r['ok'] for r in rows),flush=True)
    pd.DataFrame(rows).to_csv(DEST/'nav_progress.csv',index=False,encoding='utf-8-sig')
 pd.DataFrame(rows).to_csv(DEST/'nav_coverage.csv',index=False,encoding='utf-8-sig');print('NAV_COMPLETE',len(rows),sum(r['rows'] for r in rows),flush=True)

if __name__=='__main__':main()
