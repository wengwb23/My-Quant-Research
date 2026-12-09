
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
import numpy as np
import pandas as pd
from research_context import hac
q=Path('research/results/research_etf_broad_validation_results')
a=pd.read_parquet(q/'monthly.parquet')
w=a.pivot(index='entry',columns='rule',values='gross')
rows=[]
for bp in [5,10]:
 for name in ['adjusted_switch','breadth_switch','lowvol','reversal5','adjusted_strength']:
  for benchmark in ['market','lowvol','breadth_switch']:
   if name==benchmark:continue
   d=(w[name]-w[benchmark])*(1-bp/10000)**2
   v=d.dropna().to_numpy();n=len(v);rng=np.random.default_rng(42)
   indices=(rng.integers(0,n,(2000,int(np.ceil(n/6)),1))+np.arange(6))%n
   lo,hi=np.quantile(v[indices.reshape(2000,-1)[:,:n]].mean(axis=1),[.025,.975])
   rows.append([name,benchmark,bp,n,d.mean(),hac(d,3),lo,hi])
b=pd.DataFrame(rows,columns=['rule','benchmark','oneway_bp','months','mean_active','hac_t','ci_low','ci_high'])
b.to_parquet(q/'comparisons.parquet',index=False)
print(b[b.rule.eq('adjusted_switch')].to_string(index=False))
old=pd.read_parquet('research/results/research_etf_alpha_objective_results/holdings.parquet')
new=pd.read_parquet(q/'holdings.parquet')
for rule in ['lowvol','adjusted_switch']:
 x=old[old.rule.eq(rule)];y=new[new.rule.eq(rule)]
 print(rule,'holdings changed',1-len(x.merge(y,on=['signal','rule','code']))/len(x))
print('missing by rule',a.groupby('rule').missing.sum().to_dict())
z=pd.read_parquet(q/'feature_panel.parquet')
z=z[z.signal.isin(a.signal)]
print('domestic screened candidates',len(z),z.code.nunique())
print('annual comparison by year')
print(w[['adjusted_switch','lowvol','market']].groupby(w.index.year).mean())
oldm=pd.read_parquet('research/results/research_etf_alpha_objective_results/monthly.parquet')
ow=oldm.pivot(index='entry',columns='rule',values='gross')
assert w.index.equals(ow.index), 'Expansion must preserve the original holding calendar'
np.testing.assert_allclose(w.market,ow.market,equal_nan=True)
original=set(pd.read_parquet('data/etf_expanded_20261103/selected_metadata.parquet').ts_code)
print('newly downloaded codes actually selected',new.loc[~new.code.isin(original)].groupby('rule').code.nunique().to_dict())
for name in ['lowvol','adjusted_switch','breadth_switch']:
 x=w[name];y=ow[name]
 print('old-vs-broad',name,((1+y)*.9995**2).prod()**(12/len(y))-1,
       ((1+x)*.9995**2).prod()**(12/len(x))-1 if x.notna().all() else None)
