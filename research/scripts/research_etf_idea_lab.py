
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
from scipy.stats import norm
q=ROOT/'research/results/research_etf_idea_lab_results';q.mkdir(exist_ok=True)
z=pd.read_parquet(OUT/'feature_panel.parquet')
cats='consumer software clean_energy semiconductor telecom securities environment oil_gas construction metals healthcare industry_machinery utilities bank defense media realestate electronics coal steel auto agriculture insurance_finance transport chemicals retail_tourism materials appliances'.split()
p=pd.read_parquet(DATA/'research_ready.parquet')
px=p.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
s=p.pivot(index='date',columns='ts_code',values='prior_record_shares').reindex_like(px)
age=p.pivot(index='date',columns='ts_code',values='share_age_sessions').reindex_like(px)
s=s.where(age<=5);flow=s.shift(5)/s.shift(25)-1
rows=[];holds=[]
for date,g in z[z.category.isin(cats)&(z.entry.dt.year>=2020)].groupby('signal'):
 b=g.sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('category').copy()
 x=px.loc[:date,b.code]
 def ret(i,j):return x.iloc[-1-i]/x.iloc[-1-j]-1
 r20=ret(0,20);prev=ret(20,40)
 rank=lambda v:v.rank(pct=True)
 rr=x.pct_change(fill_method=None)
 b=b.set_index('code')
 lo=rank(-b.vol20); mom=rank(r20); older=rank(prev)
 fl=rank(flow.loc[date,b.index].replace([np.inf,-np.inf],np.nan)).fillna(.5)
 persist=(r20>r20.median())&(prev>prev.median())
 breadth=r20.gt(0).sum()/r20.notna().sum()
 short=rr.tail(5).std()
 prior=rr.iloc[-25:-5].std()
 down=rr.tail(60).clip(upper=0).pow(2).mean().pow(.5)
 positive=rr.tail(20).gt(0).mean()
 scores={'lowvol':lo,'momentum20':mom,'momentum60_skip5':rank(ret(5,60)),
 'persistent_strength':persist.astype(float)+mom,'reversal5':rank(-ret(0,5)),
 'reversal20':1-mom,'trend_consistency':rank(positive),
 'risk_adjusted_trend':rank(r20/b.vol20),'low_downside_risk':rank(-down),
 'vol_contraction':rank(-short/prior),'vol_expansion':rank(short/prior),
 'share_growth_lag5':fl,'weak_with_inflows':(r20.lt(r20.median())&fl.gt(.5)).astype(float)+lo,
 'strong_with_inflows':(mom+fl)/2,'quiet_strength':(lo+mom)/2,
 'breadth_switch':persist.astype(float)+mom if breadth>=.7 else lo,
 'defensive_switch':rank(-down) if breadth<=.3 else lo}
 for name,score in scores.items():
  if name=='breadth_switch' and breadth>=.7:score=persist.astype(float)+mom.where(persist,lo)
  k=b.assign(score=score).sort_values(['score','vol20','code'],ascending=[False,True,True]).head(5)
  assert len(k)==5
  rows.append([date,k.entry.iloc[0],name,k.forward_return.mean() if k.forward_return.notna().all() else np.nan,k.forward_return.isna().sum()])
  holds.extend((date,name,c) for c in k.index)
a=pd.DataFrame(rows,columns=['signal','entry','rule','gross','missing'])
a.to_parquet(q/'monthly.parquet',index=False)
pd.DataFrame(holds,columns=['signal','rule','code']).to_parquet(q/'holdings.parquet',index=False)
w=a.pivot(index='entry',columns='rule',values='gross')
out=[]
for cost in [5,10]:
 for name,x in w.items():
  n=(1+x)*(1-cost/10000)**2;d=(n-(1+w.lowvol)*(1-cost/10000)**2).dropna()
  v=np.r_[1,n.cumprod()]
  out.append([name,cost,len(d),x.isna().sum(),n.prod()**(12/len(n))-1 if x.notna().all() else np.nan,min(v/np.maximum.accumulate(v)-1) if x.notna().all() else np.nan,d.mean(),hac(d,3),d[d.index.year<2023].mean(),d[d.index.year>=2023].mean()])
t=pd.DataFrame(out,columns=['rule','oneway_bp','paired_months','missing_months','annual','drawdown','active','t','early','late'])
for cost,g in t[t.rule.ne('lowvol')].groupby('oneway_bp'):
 pv=2*norm.sf(g.t.abs());order=np.argsort(pv);adj=np.minimum.accumulate((pv[order]*len(pv)/np.arange(1,len(pv)+1))[::-1])[::-1]
 t.loc[g.index[order],'bh_q']=adj.clip(max=1)
t.to_parquet(q/'summary.parquet',index=False)
print(t[t.oneway_bp.eq(5)].sort_values('annual',ascending=False).round(4).to_string(index=False))
