"""ETF metadata inventory, including delisted products; no secrets in output."""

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
import os,time
import pandas as pd
from tushare.pro.client import DataApi

ROOT=PROJECT_ROOT
def main():
    dest=ROOT/'data/etf_catalog_20261104';dest.mkdir(exist_ok=True)
    token=os.environ.get('TUSHARE_TOKEN') or (ROOT/'token.txt').read_text(encoding='utf8').strip()
    api=DataApi(token,timeout=25)
    denied=dest/'etf_basic_unavailable.txt'
    if denied.exists():statuses=[]
    else:statuses=['L','D','P']
    for status in statuses:
        path=dest/f'etf_{status}.parquet'
        if path.exists():z=pd.read_parquet(path)
        else:
            try:z=api.query('etf_basic',list_status=status)
            except Exception as e:
                denied.write_text(str(e).replace(token,'[REDACTED]')[:250],encoding='utf8')
                print('ETF-specific metadata unavailable; using fund_basic.',flush=True);break
            if len(z)>=5000:raise SystemExit('Metadata row cap reached')
            z.to_parquet(path,index=False);time.sleep(.4)
        print(status,len(z),flush=True)
    for status in ['L','D','I']:
        path=dest/f'fund_{status}.parquet'
        if path.exists():z=pd.read_parquet(path)
        else:
            try:z=api.query('fund_basic',market='E',status=status)
            except Exception as e:raise SystemExit(str(e).replace(token,'[REDACTED]')[:200]) from None
            if len(z)>=15000:raise SystemExit('Fund metadata row cap reached')
            z.to_parquet(path,index=False);time.sleep(.4)
        print('fund',status,len(z),flush=True)
if __name__=='__main__':main()
