"""Read newly completed October cohort, preserving every original research input."""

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
import json
import time
import pandas as pd
from tushare.pro.client import DataApi

ROOT=PROJECT_ROOT
DEST=ROOT/'data/monthly_increment_20261103'


def main():
    DEST.mkdir(exist_ok=True)
    token=os.environ.get('TUSHARE_TOKEN') or (ROOT/'token.txt').read_text(encoding='utf-8').strip()
    api=DataApi(token,timeout=25)
    def call(name,key,**params):
        f=DEST/f'{key}.parquet'
        if f.exists():return pd.read_parquet(f)
        try:
            df=api.query(name,**params)
        except Exception as exc:raise SystemExit(str(exc).replace(token,'[REDACTED]')[:250]) from None
        if df is None or df.empty:raise SystemExit(f'{name}: empty response; increment unavailable')
        df.to_parquet(f,index=False);time.sleep(.35);return df
    b=call('index_daily','market',ts_code='000300.SH',start_date='20261022',end_date='20261103')
    print('Incremental market rows',len(b),flush=True)
    frames=[]
    for code in pd.read_parquet(ROOT/'data/sector_etfs/metadata.parquet').ts_code:
        d=call('fund_daily',f'{code}_daily',ts_code=code,start_date='20261022',end_date='20261103')
        a=call('fund_adj',f'{code}_adj',ts_code=code,start_date='20261022',end_date='20261103')
        z=d.merge(a[['ts_code','trade_date','adj_factor']],on=['ts_code','trade_date'],how='left',validate='one_to_one')
        assert z.adj_factor.notna().all()
        z['date']=pd.to_datetime(z.trade_date);z['adj_close']=z.close*z.adj_factor
        frames.append(z);print(code,len(z),flush=True)
    p=pd.concat(frames,ignore_index=True)
    p.to_parquet(DEST/'adjusted_increment.parquet',index=False)
    (DEST/'manifest.json').write_text(json.dumps({'start':'20261022','requested_end':'20261103','actual_end':str(p.date.max().date()),
        'purpose':'newly completed calendar-month cohort, no parameter tuning','original_inputs_unchanged':True},indent=2),encoding='utf-8')


if __name__=='__main__':main()
