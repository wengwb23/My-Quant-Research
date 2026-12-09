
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
import numpy as np,pandas as pd
Q=Path('research/results/research_etf_frequency_compare_results')
D=Path('data/etf_broad_validation')
p=pd.read_parquet(D/'daily.parquet',columns=['date','ts_code','adj_close'])
px=p.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
a=pd.read_parquet(Q/'holdings.parquet')
start,end=a.entry.min(),a.exit.max()
m=a[a.rule.eq('monthly')].set_index('entry');w=a[a.rule.eq('weekly')].set_index('entry')
chosen=[];branch=None
for d in m.index.union(w.index).sort_values():
 r=m.loc[d] if d in m.index else w.loc[d]
 if d in m.index or r.branch!=branch:
  chosen.append(dict(entry=d,codes=r.codes,branch=r.branch));branch=r.branch
g=pd.DataFrame(chosen).assign(rule='monthly_plus_switch')
g['exit']=g.entry.shift(-1).fillna(end)
a=pd.concat([a,g],ignore_index=True)
a[a.rule.eq('monthly_plus_switch')].to_parquet(Q/'hybrid_holdings.parquet',index=False)
rows=[];paths=[]
for cost in [0,5,10,20]:
 fee=cost/1e4
 for name,g in a.groupby('rule'):
  for execution in ['full','net'] if name=='monthly_plus_switch' else ['net']:
   nav=1.;units=pd.Series(dtype=float);path={};total=0.
   for r in g.sort_values('entry').itertuples():
    codes=list(r.codes);allcodes=units.index.union(codes)
    mark=px.loc[r.entry,allcodes]
    assert mark.notna().all(), (name,r.entry,'missing rebalance quote')
    old=units.reindex(allcodes,fill_value=0)*mark
    pre=old.sum() if len(units) else 1.
    weights=pd.Series(1/len(codes),index=codes).reindex(allcodes,fill_value=0)
    nav=pre
    for _ in range(20):
     turnover=(weights*nav-old).abs().sum() if execution=='net' else nav+old.sum()
     nav=pre-fee*turnover
    total+=turnover/pre
    units=weights[weights.gt(0)]*nav/mark.reindex(codes)
    x=px.loc[r.entry:r.exit,codes]
    assert x.iloc[[0,-1]].notna().all().all(),(name,r.entry,'missing endpoint')
    for date,value in (x.ffill()*units).sum(axis=1).items():path[date]=value
   last=path[end];path[end]=last*(1-fee);total+=1
   y=pd.Series(path).sort_index();v=np.r_[1,y]
   rows.append([name,execution,cost,len(g),y.iloc[-1]**(365.25/(end-start).days)-1,min(v/np.maximum.accumulate(v)-1),total/( (end-start).days/365.25)])
   paths.extend((date,name,execution,cost,value) for date,value in y.items())
s=pd.DataFrame(rows,columns=['rule','execution','oneway_bp','rebalances','annual','daily_drawdown','annual_traded_notional'])
s.to_parquet(Q/'net_and_hybrid.parquet',index=False)
pd.DataFrame(paths,columns=['date','rule','execution','oneway_bp','nav']).to_parquet(Q/'net_and_hybrid_nav.parquet',index=False)
print(s[s.oneway_bp.isin([5,10])].round(4).to_string(index=False))
