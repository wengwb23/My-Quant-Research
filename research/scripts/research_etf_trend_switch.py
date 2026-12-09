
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
q=ROOT/'research/results/research_etf_trend_switch_results';q.mkdir(exist_ok=True)
p=pd.read_parquet(DATA/'research_ready.parquet')
px=p.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
h=pd.read_parquet(ROOT/'research/results/research_etf_sector_corr_results/holdings.parquet')
z=pd.read_parquet(OUT/'feature_panel.parquet')
cats='consumer software clean_energy semiconductor telecom securities environment oil_gas construction metals healthcare industry_machinery utilities bank defense media realestate electronics coal steel auto agriculture insurance_finance transport chemicals retail_tourism materials appliances'.split()
rows=[]; trades=[]
for date,g in z[z.signal.isin(h.signal)&z.category.isin(cats)].groupby('signal'):
 b=g.sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('category').copy()
 x=px.loc[:date,b.code]; rr=x.iloc[-1]/x.iloc[-21]-1
 breadth=rr.gt(0).sum()/rr.notna().sum()
 state='broad_up' if breadth>=.7 else 'broad_down' if breadth<=.3 else 'mixed'
 b['prior']=b.code.map(x.iloc[-21]/x.iloc[-41]-1)
 b['recent']=b.code.map(rr)
 for c in ['prior','recent']:b[c]-=b[c].median()
 strong=b[b.prior.gt(0)&b.recent.gt(0)].forward_return
 weak=b[b.prior.lt(0)&b.recent.lt(0)].forward_return
 rows.append([date,b.entry.iloc[0],breadth,state,b.forward_return.mean(),strong.mean(),weak.mean(),strong.count(),weak.count()])

 base=b.sort_values(['vol20','code']).head(5)
 b['persistent']=b.prior.gt(0)&b.recent.gt(0)
 chosen=b.sort_values(['persistent','recent','vol20','code'],ascending=[False,False,True,True])
 # Fill remaining slots using the original low-volatility order.
 chosen=pd.concat([chosen[chosen.persistent],b[~b.persistent].sort_values(['vol20','code'])]).head(5) if state=='broad_up' else base
 for name,k in [('baseline',base),('switch',chosen)]:
  trades.extend((date,name,t.code,t.category) for t in k.itertuples())
  assert len(k)==5
  rows[-1].extend([k.forward_return.mean() if k.forward_return.notna().all() else np.nan,int(k.forward_return.isna().sum())])
a=pd.DataFrame(rows,columns=['signal','entry','breadth','state','pool_gross','leaders','laggards','leader_count','laggard_count','baseline','baseline_missing','switch','switch_missing'])
a['active']=(a.switch-a.baseline)*.9995**2
a.to_parquet(q/'monthly.parquet',index=False)
pd.DataFrame(trades,columns=['signal','rule','code','category']).to_parquet(q/'holdings.parquet',index=False)
print(a[['baseline_missing','switch_missing']].sum())
for c in ['baseline','switch']:
 x=a[c]
 if x.notna().all():
  v=np.r_[1,((1+x)*.9995**2).cumprod()]
  print(c,len(x),v[-1]**(12/len(x))-1,min(v/np.maximum.accumulate(v)-1))
print(a.groupby('state').active.agg(['count','mean']))
d=a.active.dropna();print('active',d.mean(),hac(d,3))
print(a.groupby(a.entry.dt.year).active.agg(['count','mean']))
print('omit2020',a.loc[a.entry.dt.year.ne(2020),'active'].mean())
