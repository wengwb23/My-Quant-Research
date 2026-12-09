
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
from scipy.optimize import linear_sum_assignment
q=ROOT/'research/results/research_etf_share_results';q.mkdir(exist_ok=True)
z=pd.read_parquet(OUT/'feature_panel.parquet');z=z[z.entry.dt.year>=2020].copy()
p=pd.read_parquet(DATA/'research_ready.parquet')
s=p.pivot(index='date',columns='ts_code',values='prior_record_shares').sort_index()
px=p.pivot(index='date',columns='ts_code',values='adj_close').reindex(s.index)
age=p.pivot(index='date',columns='ts_code',values='share_age_sessions').reindex_like(s)
s=s.where(age<=5)
rows=[];pairs=[]
for lag in [0,5]:
 f=s.shift(lag)/s.shift(20+lag)-1
 for date,g in z.groupby('signal'):
  g=g.copy()
  g['flow']=[f.at[date,c] for c in g.code]
  g=g.replace([np.inf,-np.inf],np.nan).dropna(subset=['flow'])
  if len(g)<10:continue
  b=g.sort_values(['vol20','code']);pool=b.head(10).copy()
  pool['priority']=(pool.resid_ret20<0)&(pool.flow>0)
  for name,h in [('equal',b),('lowvol',b.head(5)),('flow',pool.sort_values(['priority','vol20','code'],ascending=[False,True,True]).head(5))]:
   r=h.forward_return
   rows.append([lag,date,name,len(h),r.isna().sum(),r.mean() if r.notna().all() else np.nan])
  a=g[g.resid_ret20<0].copy()
  cols=['resid_ret20','vol20','amount20'];a[cols]=a[cols].rank(pct=True)
  u=a[a.flow>0];v=a[a.flow<0]
  if min(len(u),len(v))==0:continue
  dist=np.abs(u[cols].to_numpy()[:,None]-v[cols].to_numpy()[None,:])
  cost=np.where((dist<=.25).all(axis=2),dist.sum(axis=2),100)
  ii,jj=linear_sum_assignment(cost)
  for i,j in zip(ii,jj):
   if cost[i,j]>=100:continue
   x,y=u.iloc[i],v.iloc[j];day=px.index[px.index.get_loc(x.entry)+4]
   short=px.at[day,x.code]/px.at[x.entry,x.code]-px.at[day,y.code]/px.at[y.entry,y.code]
   pairs.append([lag,date,x.code,y.code,x.forward_return-y.forward_return,x.forward_residual-y.forward_residual,short])
r=pd.DataFrame(rows,columns=['lag','signal','rule','n','missing','gross'])
r.to_parquet(q/'portfolios.parquet',index=False)
m=pd.DataFrame(pairs,columns=['lag','signal','increase','decrease','raw','residual','first5'])
m.to_parquet(q/'pairs.parquet',index=False)
for lag,g in r.groupby('lag'):
 w=g.pivot(index='signal',columns='rule',values='gross')
 print('lag',lag,'months',len(w),'missing',g.groupby('rule').missing.sum().to_dict())
 for name in ['equal','lowvol','flow']:
  x=w[name].dropna(); print(name,len(x),x.mean(),((1+x)*.9995**2).prod()**(12/len(x))-1 if len(x)==len(w) else None)
 d=(w.flow-w.lowvol).dropna();print('increment',len(d),d.mean(),hac(d,3))
 print(d.groupby(d.index.year).mean().to_dict())
for lag,g in m.groupby('lag'):
 print('pairs',lag,len(g))
 for col in ['raw','residual','first5']:
  x=g.groupby('signal')[col].mean().dropna();print(col,len(x),x.mean(),hac(x,3))
