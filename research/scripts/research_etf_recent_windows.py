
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
import pandas as pd,numpy as np
q=Path('research/results/research_etf_recent_windows_results');q.mkdir(exist_ok=True)
m=pd.read_json('research/results/research_etf_last_year_domestic_results/monthly.json',convert_dates=['entry','exit'])
v=pd.read_parquet('research/results/research_etf_last_year_domestic_results/daily_nav.parquet')
net=pd.read_parquet('research/results/research_etf_frequency_compare_results/net_and_hybrid_nav.parquet')
net=net[net.rule.eq('monthly')&net.execution.eq('net')&net.oneway_bp.eq(5)].set_index('date').nav
rows=[]
for n in [1,3,6,12]:
 g=m.tail(n);start=g.entry.iloc[0];end=g.exit.iloc[-1]
 # Start the full-turnover simulation from fresh cash, including its first buy fee.
 x=v.loc[start:end]/v.loc[start]*.9995
 for c in x:
  y=np.r_[1,x[c]];rows.append([n,start,end,c,y[-1]-1,(y/np.maximum.accumulate(y)-1).min()])
 np.testing.assert_allclose(x.adjusted_switch.iloc[-1],(1+g.net).prod())
 y=net.loc[start:end]/net.loc[start];a=np.r_[1,y]
 rows.append([n,start,end,'net_continuous_mark',y.iloc[-1]-1,(a/np.maximum.accumulate(a)-1).min()])
r=pd.DataFrame(rows,columns=['months','start','end','rule','return','drawdown'])
r.to_parquet(q/'summary.parquet',index=False)
print(r.to_string(index=False))
b=pd.read_parquet('research/results/research_etf_domestic_check_results/monthly.parquet')
h=pd.read_parquet('research/results/research_etf_domestic_check_results/holdings.parquet')
p=pd.read_parquet('data/etf_broad_validation/daily.parquet',columns=['date','ts_code','adj_close'])
px=p.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
rows=[]
for n in [1,3,6,12]:
 g=m.tail(n);start=g.entry.iloc[0];end=g.exit.iloc[-1]
 for rule in ['adjusted_switch','lowvol','market']:
  units=pd.Series(dtype=float);path={}
  for r in g.itertuples():
   codes=sorted(h[h.signal.eq(r.signal)&h.rule.eq(rule)].code) if rule!='market' else ['510300.SH']
   allcodes=units.index.union(codes);mark=px.loc[r.entry,allcodes]
   assert mark.notna().all()
   old=units.reindex(allcodes,fill_value=0)*mark;pre=old.sum() if len(units) else 1.
   weight=pd.Series(1/len(codes),index=codes).reindex(allcodes,fill_value=0)
   nav=pre
   for _ in range(20):nav=pre-.0005*(nav*weight-old).abs().sum()
   units=nav*weight.loc[codes]/mark.loc[codes]
   x=px.loc[r.entry:r.exit,codes];assert x.iloc[[0,-1]].notna().all().all()
   path.update((x.ffill()*units).sum(axis=1).to_dict())
  path[end]*=.9995
  y=np.r_[1,pd.Series(path).sort_index().to_numpy()]
  rows.append([n,start,end,rule,y[-1]-1,(y/np.maximum.accumulate(y)-1).min()])
t=pd.DataFrame(rows,columns=['months','start','end','rule','return','drawdown'])
t.to_parquet(q/'net_fresh_cash.parquet',index=False)
print(t.to_string(index=False))
