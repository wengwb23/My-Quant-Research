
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
q=ROOT/'research/results/research_etf_sector_selection_results';q.mkdir(exist_ok=True)
h=pd.read_parquet(ROOT/'research/results/research_etf_sector_corr_results/holdings.parquet')
z=pd.read_parquet(OUT/'feature_panel.parquet')
cats='consumer software clean_energy semiconductor telecom securities environment oil_gas construction metals healthcare industry_machinery utilities bank defense media realestate electronics coal steel auto agriculture insurance_finance transport chemicals retail_tourism materials appliances'.split()
dates=sorted(h.signal.unique())
fixed=h[h.rule.eq('lowvol') & h.signal.isin(dates[:12])].groupby('category').size().reset_index(name='n').sort_values(['n','category'],ascending=[False,True]).category.head(5).tolist()
rows=[]
for date,g in z[z.signal.isin(dates[12:]) & z.category.isin(cats)].groupby('signal'):
 b=g.sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('category').sort_values(['vol20','code'])
 for name,k in [('dynamic',b.head(5)),('fixed',b[b.category.isin(fixed)]),('equal',b)]:
  missing=k.forward_return.isna().sum()
  gross=k.forward_return.sum()/5 if name=='fixed' else k.forward_return.mean()
  rows.append([date,k.entry.iloc[0] if len(k) else b.entry.iloc[0],name,len(k),missing,gross if not missing else np.nan])
a=pd.DataFrame(rows,columns=['signal','entry','rule','holdings','missing','gross'])
a['net']=(1+a.gross)*(.9995**2)**(np.where(a.rule.eq('fixed'),a.holdings/5,1))-1
a.to_parquet(q/'monthly.parquet',index=False)
w=a.pivot(index='entry',columns='rule',values='net')
print(fixed);print(a.groupby('rule')[['missing','holdings']].agg({'missing':'sum','holdings':'mean'}))
for n,x in w.items():
 if x.notna().all():
  v=np.r_[1,(1+x).cumprod()];print(n,len(x),v[-1]**(12/len(x))-1,min(v/np.maximum.accumulate(v)-1))
d=(w.dynamic-w.fixed).dropna();print(len(d),d.mean(),hac(d,3));print(d.groupby(d.index.year).mean())
