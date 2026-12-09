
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
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from research_context import hac
Q=Path('research/results/research_etf_breadth_calibration_results');Q.mkdir(exist_ok=True)
D=Path('data/etf_broad_validation')
z=pd.read_parquet('research/results/research_etf_broad_validation_results/feature_panel.parquet')
p=pd.read_parquet(D/'daily.parquet')
px=p.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
amt=p.pivot(index='date',columns='ts_code',values='amount').reindex_like(px)
daily=px.pct_change(fill_method=None)
cats='consumer software clean_energy semiconductor telecom securities environment oil_gas construction metals healthcare industry_machinery utilities bank defense media realestate electronics coal steel auto agriculture insurance_finance transport chemicals retail_tourism materials appliances'.split()
rows=[]
for signal,g in z[z.category.isin(cats)].groupby('signal'):
 b=g.sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('category').set_index('code')
 if len(b)<5:continue
 x=px.loc[:signal,b.index];m=px.loc[:signal,['510300.SH','510500.SH']]
 r=x.iloc[-1]/x.iloc[-21]-1;old=x.iloc[-21]/x.iloc[-41]-1
 f=m.iloc[-21]/m.iloc[-41]-1
 a=b.resid_ret20;prior=old-b.beta_market*f.iloc[0]-b.beta_size*(f.iloc[1]-f.iloc[0])
 strong=(a>a.median())&(prior>prior.median())
 low=b.sort_values(['vol20','code']).head(5)
 leader=pd.concat([b[strong].sort_values(['resid_ret20','vol20','code'],ascending=[False,True,True]),b[~strong].sort_values(['vol20','code'])]).head(5)
 ratio=amt.loc[:signal,b.index].tail(5).mean()/amt.loc[:signal,b.index].iloc[-25:-5].mean()
 hist=daily.loc[:signal,b.index].tail(20)
 c=hist.corr(min_periods=15).to_numpy()
 rows.append([signal,b.entry.iloc[0],b.exit.iloc[0],r.gt(0).sum()/r.notna().sum(),a.std(),daily.loc[:signal,'510300.SH'].tail(20).std(),np.nanmean(c[np.triu_indices(len(b),1)]),np.log(ratio.where(ratio>0)).median(),low.forward_return.mean() if low.forward_return.notna().all() else np.nan,leader.forward_return.mean() if leader.forward_return.notna().all() else np.nan,px.at[b.exit.iloc[0],'510300.SH']/px.at[b.entry.iloc[0],'510300.SH']-1])
a=pd.DataFrame(rows,columns=['signal','entry','exit','breadth','dispersion','market_vol','correlation','activity','low','strong','market'])
a['spread']=a.strong-a.low
grid=np.round(np.arange(.4,.91,.05),2)
out=[]
cols=['breadth','dispersion','market_vol','correlation','activity']
for r in a[a.entry.dt.year>=2020].itertuples():
 tr=a[a.exit.lt(r.signal)].dropna(subset=cols+['spread'])
 if len(tr)<24:continue
 # Threshold search uses only completed outcomes and requires at least 8 months on each side.
 candidates=[t for t in grid if 8<=tr.breadth.ge(t).sum()<=len(tr)-8]
 cut=max(candidates,key=lambda t:(tr.spread.where(tr.breadth.ge(t),0).mean(),-abs(t-.7))) if candidates else .7
 q=tr.breadth.quantile(.75)
 test=pd.DataFrame([{c:getattr(r,c) for c in cols}])
 preds={}
 for name,features in [('breadth_ridge',['breadth']),('state_ridge',cols)]:
  sc=StandardScaler().fit(tr[features])
  preds[name]=Ridge(alpha=20).fit(sc.transform(tr[features]),tr.spread).predict(sc.transform(test[features]))[0] if test[features].notna().all().all() else 0
 gates={'low':False,'fixed70':r.breadth>=.7,'rolling_quantile':r.breadth>=q,'learned_threshold':r.breadth>=cut,**{k:v>0 for k,v in preds.items()}}
 for name,on in gates.items():out.append([r.entry,r.signal,r.exit,name,on,r.strong if on else r.low,r.low,r.market,cut,q,len(tr),preds['breadth_ridge'],preds['state_ridge']])
o=pd.DataFrame(out,columns=['entry','signal','exit','rule','on','gross','low','market','cut','quantile','training_months','breadth_prediction','state_prediction'])
o.to_parquet(Q/'monthly.parquet',index=False);a.to_parquet(Q/'features.parquet',index=False)
for name,g in o.groupby('rule'):
 d=(g.gross-g.low)*.9995**2;m=(g.gross-g.market)*.9995**2
 print(name,len(g),g.on.sum(),g.gross.isna().sum(),(((1+g.gross)*.9995**2).prod()**(12/len(g))-1) if g.gross.notna().all() else None,d.mean(),hac(d,3),m.mean(),d[g.entry.dt.year>=2023].mean())
print(o.groupby(o.entry.dt.year)[['cut','quantile']].median())
print('sensitivity fixed',[(round(t,2),round(a.loc[a.entry.dt.year>=2020].assign(d=lambda x:x.spread.where(x.breadth>=t,0)).d.mean(),5)) for t in grid])

ref=pd.read_parquet('research/results/research_etf_broad_validation_results/monthly.parquet').query("rule == 'adjusted_switch'").set_index('entry').gross
w=o.pivot(index='entry',columns='rule',values='gross')
np.testing.assert_allclose(w.fixed70,ref.reindex(w.index))
rng=np.random.default_rng(42)
n=len(w);ix=(rng.integers(0,n,(2000,int(np.ceil(n/6)),1))+np.arange(6))%n
ix=ix.reshape(2000,-1)[:,:n]
compare=[]
for name in w:
 d=(w[name]-w.fixed70)*.9995**2
 assert d.notna().all()
 lo,hi=np.quantile(d.to_numpy()[ix].mean(axis=1),[.025,.975])
 compare.append([name,d.mean(),hac(d,3),lo,hi])
res=pd.DataFrame(compare,columns=['rule','monthly_vs_fixed70','hac_t','ci_low','ci_high'])
res.to_parquet(Q/'comparisons.parquet',index=False)
print(res.to_string(index=False))
