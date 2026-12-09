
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

from etf_daily_review import *
from research_context import hac
Q=ROOT/'research/results/research_etf_frequency_results';Q.mkdir(exist_ok=True)
p=pd.read_parquet(DATA/'research_ready.parquet',columns=['date','ts_code','adj_close','amount','turnover_quality_proxy_pct'])
meta=pd.read_parquet(DATA/'selected_metadata.parquet').set_index('ts_code')
px=p.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
dates=px.index
start,end=pd.Timestamp('2020-01-02'),pd.Timestamp('2026-11-02')
period=dates[(dates>=start)&(dates<=end)]
weekly=list(pd.Series(period,index=period).groupby(period.to_period('W-SUN')).first())
monthly=list(pd.Series(period,index=period).groupby(period.to_period('M')).first())
schedules={'monthly':monthly,'weekly':weekly,'biweekly_A':weekly[::2],'biweekly_B':weekly[1::2]}
schedules={k:sorted(set([start,end]+v)) for k,v in schedules.items()}
cache={};rows=[]
with threadpool_limits(limits=1):
 for name,entries in schedules.items():
  for entry,exit in zip(entries,entries[1:]):
   signal=dates[dates.get_loc(entry)-1]
   if signal not in cache:cache[signal]=select(p,meta,signal)
   t=cache[signal];codes=[r['code'] for r in t['targets']]
   x=px.loc[entry:exit,codes]
   missing=int(x.iloc[[0,-1]].isna().sum().sum())
   rows.append([name,signal,entry,exit,t['breadth'],t['branch'],codes,missing])
  print(name,len(entries)-1,flush=True)
a=pd.DataFrame(rows,columns=['rule','signal','entry','exit','breadth','branch','codes','missing_endpoints'])
a.to_parquet(Q/'holdings.parquet',index=False)
result=[];paths=[]
for cost in [0,5,10,20]:
 fee=cost/10000
 for name,g in a.groupby('rule'):
  if g.missing_endpoints.sum():continue
  cash=1.;path={}
  for r in g.itertuples():
   x=px.loc[r.entry:r.exit,list(r.codes)]
   nav=x.ffill().div(x.iloc[0]).mean(axis=1)
   for d,v in nav.items():path[d]=cash*(1-fee)*v*(1-fee if d==r.exit else 1)
   cash*=nav.iloc[-1]*(1-fee)**2
  y=pd.Series(path).sort_index();values=np.r_[1,y]
  result.append([name,cost,len(g),cash**(365.25/(end-start).days)-1,min(values/np.maximum.accumulate(values)-1),y.iloc[-1]/y.loc['2025-11-03']-1])
  paths.extend((d,name,cost,v) for d,v in y.items())
s=pd.DataFrame(result,columns=['rule','oneway_bp','roundtrips','annual','daily_drawdown','recent_mark_to_mark'])
s.to_parquet(Q/'summary.parquet',index=False)
pd.DataFrame(paths,columns=['date','rule','oneway_bp','nav']).to_parquet(Q/'daily_nav.parquet',index=False)
print('missing',a.groupby('rule').missing_endpoints.sum().to_dict())
print(s.round(4).to_string(index=False))
