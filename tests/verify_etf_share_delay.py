"""Regression checks for late share data without relaxing quote integrity."""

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
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import pandas as pd
import etf_daily_review as daily

class API:
 def __init__(self,filled=False):self.filled=filled;self.calls=[]
 def query(self,endpoint,**kwargs):
  self.calls.append(endpoint);day=kwargs['trade_date'];codes=['510300.SH','510500.SH']
  if endpoint=='fund_daily':return pd.DataFrame(dict(ts_code=codes,trade_date=[day]*2,close=[4.,6.],vol=[100.,100.],amount=[5000.,5000.]))
  if endpoint=='fund_adj':return pd.DataFrame(dict(ts_code=codes,trade_date=[day]*2,adj_factor=[1.,1.]))
  if endpoint=='fund_share':return pd.DataFrame(dict(ts_code=codes,trade_date=[day]*2,fd_share=[999.,999.])) if self.filled else pd.DataFrame(columns=['ts_code','trade_date','fd_share'])
  raise AssertionError(endpoint)

def main():
 root=PROJECT_ROOT
 with TemporaryDirectory(dir=root,prefix='share_delay_test_') as folder:
  temp=Path(folder).resolve();assert temp.is_relative_to(root.resolve())
  cache=temp/'cache';cache.mkdir();data=temp/'data';(data/'raw').mkdir(parents=True)
  date=pd.Timestamp('2026-11-12');codes=['510300.SH','510500.SH']
  meta=pd.DataFrame({'ts_code':codes,'status':['L','L'],'list_date':['20120101','20120101']}).set_index('ts_code')
  base=pd.DataFrame([dict(ts_code=c,trade_date=d.strftime('%Y%m%d'),date=d,close=4.,vol=100.,adj_factor=1.,adj_close=4.,amount=5000.,turnover_quality_proxy_pct=1.) for d in pd.bdate_range('2026-11-02','2026-11-11') for c in codes])
  pd.DataFrame({'trade_date':['20261111','20261113'],'fd_share':[100.,777.]}).to_parquet(data/'raw/510300.SH_fund_share.parquet',index=False)
  pd.DataFrame({'trade_date':['20261103'],'fd_share':[100.]}).to_parquet(data/'raw/510500.SH_fund_share.parquet',index=False)
  with patch.object(daily,'CACHE',cache),patch.object(daily,'DATA',data),patch.object(daily.time,'sleep',lambda seconds:None):
   api=API();d,s=daily.download(api,date,meta);assert len(d)==2 and s.empty and d.date.eq(date).all()
   updated=daily.update(api,base,meta,pd.DatetimeIndex([date]));last=updated[updated.date.eq(date)].set_index('ts_code')
   assert last.at['510300.SH','turnover_quality_proxy_pct']==1.
   assert last.at['510300.SH','record']==pd.Timestamp('2026-11-11')
   assert np.isnan(last.at['510500.SH','turnover_quality_proxy_pct'])
   # Retry the missing observation later; do not download validated prices again.
   filled=API(True);_,s=daily.download(filled,date,meta);assert len(s)==2 and 'fund_daily' not in filled.calls
   updated=daily.update(filled,base,meta,pd.DatetimeIndex([date]));last=updated[updated.date.eq(date)].set_index('ts_code')
   assert last.at['510300.SH','turnover_quality_proxy_pct']==1. # same-day999 and future777 ignored
   class Reply:
    def __init__(self,frame):self.frame=frame
    def query(self,*args,**kwargs):return self.frame
   cases=[('fund_daily',pd.DataFrame(),5000,False),
    ('fund_share',pd.DataFrame({'ts_code':['510300.SH'],'trade_date':['20261111'],'fd_share':[100.]}),2000,True),
    ('fund_share',pd.DataFrame({'ts_code':['510300.SH']*2,'trade_date':['20261112']*2,'fd_share':[100.]*2}),2000,True),
    ('fund_share',pd.DataFrame({'ts_code':['510300.SH'],'trade_date':['20261112'],'fd_share':[100.]}),1,True)]
   for endpoint,frame,cap,allow_empty in cases:
    try:daily.daily_response(Reply(frame),endpoint,'20261112',cap,allow_empty=allow_empty)
    except ValueError:pass
    else:raise AssertionError('Invalid response accepted')
 print('PASS: late shares do not block quotes; old shares expire; same-day/future shares excluded; empty cache retried; malformed/capped quotes and shares rejected.',flush=True)

if __name__=='__main__':main()
