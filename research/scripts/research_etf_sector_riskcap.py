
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
from itertools import combinations
q=ROOT/'research/results/research_etf_sector_riskcap_results';q.mkdir(exist_ok=True)
z=pd.read_parquet(OUT/'feature_panel.parquet')
cats='consumer software clean_energy semiconductor telecom securities environment oil_gas construction metals healthcare industry_machinery utilities bank defense media realestate electronics coal steel auto agriculture insurance_finance transport chemicals retail_tourism materials appliances'.split()
z=z[z.category.isin(cats)&(z.entry.dt.year>=2020)]
p=pd.read_parquet(DATA/'research_ready.parquet')
r=p.pivot(index='date',columns='ts_code',values='adj_close').sort_index().pct_change(fill_method=None)
rows=[]; holdings=[]
for date,g in z.groupby('signal'):
 b=g.sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('category').sort_values(['vol20','code'])
 x=r.loc[:date,b.code].tail(120)
 c=x.corr(min_periods=100).to_numpy()
 def score(ix):
  a=c[np.ix_(ix,ix)][np.triu_indices(5,1)]
  return a.mean() if np.isfinite(a).all() else np.inf
 x=x.iloc[:,:min(10,len(b))].dropna()
 c=x.corr().to_numpy()
 base=tuple(range(5))
 def risk(k):return x.iloc[:,list(k)].mean(axis=1).std()
 feasible=[k for k in combinations(range(x.shape[1]),5) if risk(k)<=risk(base)+1e-12 and np.isfinite(score(k))] if len(x)>=100 else [base]
 ix=min(feasible,key=lambda k:(score(k),k)) if feasible else base
 for name,k in [('lowvol',tuple(range(5))),('lowcorr',ix)]:
  h=b.iloc[list(k)]; y=h.forward_return
  a=x[h.code].dropna()
  rows.append([date,h.entry.iloc[0],name,y.mean() if y.notna().all() else np.nan,y.isna().sum(),score(k),(y<0).sum() if y.notna().all() else np.nan,len(a),risk(k),ix!=base])
  holdings.extend((date,name,t.code,t.category) for t in h.itertuples())
a=pd.DataFrame(rows,columns=['signal','entry','rule','gross','missing','corr','losers','history','estimated_vol','changed'])
a.to_parquet(q/'monthly.parquet',index=False)
pd.DataFrame(holdings,columns=['signal','rule','code','category']).to_parquet(q/'holdings.parquet',index=False)
w=a.pivot(index='entry',columns='rule',values='gross')
print(a.groupby('rule').agg(missing=('missing','sum'),corr=('corr','mean'),joint_down=('losers',lambda x:(x==5).sum())))
for name,x in w.items():
 if x.notna().all():
  v=np.r_[1,((1+x)*.9995**2).cumprod()];print(name,len(x),v[-1]**(12/len(x))-1,min(v/np.maximum.accumulate(v)-1),x.std()*np.sqrt(12))
d=(w.lowcorr-w.lowvol).dropna();print('active',len(d),d.mean(),hac(d,3));print(d.groupby(d.index.year).mean())

print(a.groupby('rule')[['estimated_vol','changed','history']].mean());print(w.min());print(w.apply(lambda x:x.nsmallest(8).mean()))
