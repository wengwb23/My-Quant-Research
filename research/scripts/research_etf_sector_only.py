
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

from research_etf_residual import *
q=ROOT/'research/results/research_etf_sector_only_results';q.mkdir(exist_ok=True)
z=pd.read_parquet(OUT/'feature_panel.parquet');z=z[z.entry.dt.year>=2020]
z=z[z.category.isin('consumer software clean_energy semiconductor telecom securities environment oil_gas construction metals healthcare industry_machinery utilities bank defense media realestate electronics coal steel auto agriculture insurance_finance transport chemicals retail_tourism materials appliances'.split())]
rows=[];holds=[]
for signal,g in z.groupby('signal'):
 b=g.sort_values(['vol20','code'])
 for name,h in [('lowvol',b.head(5)),('mix',b.drop_duplicates('category').head(5))]:
  assert len(h)==5
  for r in h.itertuples():holds.append([signal,name,r.code,r.category])
  rows.append([signal,name,h.forward_return.mean() if h.forward_return.notna().all() else np.nan,h.category.nunique(),h.forward_return.isna().sum()])
r=pd.DataFrame(rows,columns=['signal','rule','gross','categories','missing'])
r.to_parquet(q/'monthly.parquet',index=False)
pd.DataFrame(holds,columns=['signal','rule','code','category']).to_parquet(q/'holdings.parquet',index=False)
w=r.pivot(index='signal',columns='rule',values='gross')
print(r.groupby('rule')[['categories','missing']].agg({'categories':'mean','missing':'sum'}))
print(z.category.value_counts())
for name,x in w.items():
 if x.notna().all():
  n=(1+x)*.9995**2;v=np.r_[1,n.cumprod()]
  print(name,len(x),n.prod()**(12/len(x))-1,(v/np.maximum.accumulate(v)-1).min())
d=(w.mix-w.lowvol).dropna();print('active',len(d),d.mean(),hac(d,3))
print(d.groupby((d.index+pd.offsets.MonthBegin()).year).mean())
