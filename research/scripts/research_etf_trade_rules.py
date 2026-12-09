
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
q=ROOT/'research/results/research_etf_trade_rules_results';q.mkdir(exist_ok=True)
z=pd.read_parquet(OUT/'feature_panel.parquet')
cats='consumer software clean_energy semiconductor telecom securities environment oil_gas construction metals healthcare industry_machinery utilities bank defense media realestate electronics coal steel auto agriculture insurance_finance transport chemicals retail_tourism materials appliances'.split()
p=pd.read_parquet(DATA/'research_ready.parquet')
px=p.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
op=p.assign(ao=p.open*p.adj_factor).pivot(index='date',columns='ts_code',values='ao').reindex_like(px)
amount=p.pivot(index='date',columns='ts_code',values='amount').reindex_like(px)
ab=amount/amount.shift().rolling(20).mean()
intra=np.log(px/op)
gap=np.log(op/px.shift())
market=px['510300.SH'];vol=market.pct_change(fill_method=None).rolling(20).std()
high=vol.gt(vol.shift().rolling(252,min_periods=120).quantile(.75))
sp=pd.read_parquet(ROOT/'data/prices.parquet',columns=['date','code','adj_close']).sort_values('date')
sp=sp.pivot(index='date',columns='code',values='adj_close').reindex(px.index).pct_change(20,fill_method=None).rename_axis(index='date',columns='code').stack().rename('r20').reset_index()
mem=pd.read_parquet(ROOT/'research/results/research_industry_results/daily_industry_map.parquet')
stock=mem.merge(sp,on=['date','code']).dropna(subset=['r20']).assign(up=lambda x:x.r20>0).groupby('date').up.mean()
rows=[];holds=[];states=[];disp_hist=[]
for date,g in z[z.category.isin(cats)&(z.entry.dt.year>=2020)].groupby('signal'):
 b=g.sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('category').copy()
 x=px.loc[:date,b.code]
 def ret(i,j):return x.iloc[-1-i]/x.iloc[-1-j]-1
 r20=ret(0,20);prev=ret(20,40)
 rank=lambda v:v.rank(pct=True)
 rr=x.pct_change(fill_method=None)
 b=b.set_index('code')
 lo=rank(-b.vol20); mom=rank(r20); older=rank(prev)

 persist=(r20>r20.median())&(prev>prev.median())
 breadth=r20.gt(0).sum()/r20.notna().sum()
 short=rr.tail(5).std()
 prior=rr.iloc[-25:-5].std()
 down=rr.tail(60).clip(upper=0).pow(2).mean().pow(.5)
 positive=rr.tail(20).gt(0).mean()
 m=px.loc[:date,['510300.SH','510500.SH']]
 old=m.iloc[-21]/m.iloc[-41]-1
 prior_adj=prev-b.beta_market*old.iloc[0]-b.beta_size*(old.iloc[1]-old.iloc[0])
 adj=b.resid_ret20
 flag=(adj>adj.median())&(prior_adj>prior_adj.median())
 adjlead=flag.astype(float)+rank(adj).where(flag,lo)
 rawlead=persist.astype(float)+mom.where(persist,lo)
 prior_down=old.iloc[0]<0
 stress=bool(high.loc[date]) and market.loc[date]/m.iloc[-21,0]<1
 rebound=breadth>=.7 and prior_down and bool(high.loc[m.index[-21]])
 disp=adj.std()
 structural=.3<breadth<.7 and len(disp_hist)>=12 and disp>np.median(disp_hist)
 state='rebound' if rebound else 'broad_up' if breadth>=.7 else 'stress' if stress else 'broad_down' if breadth<=.3 else 'structural' if structural else 'mixed'
 disp_hist.append(disp)
 dates=x.index[-20:]
 ri=intra.loc[dates,b.index].sub(intra.loc[dates,'510300.SH'],axis=0)
 rg=gap.loc[dates,b.index].sub(gap.loc[dates,'510300.SH'],axis=0)
 weight=np.log(ab.loc[dates,b.index].clip(lower=1,upper=5))
 # Positive weighted intraday return means active sessions ended stronger than the market.
 activity=(ri*weight).mean().where((ri*weight).count()>=15)
 # Overnight gains followed by intraday weakness are a distinct price-path proxy.
 fade=(-ri.where(rg>0)).mean().where((rg>0).sum()>=5)
 ar=rank(activity).fillna(.5);fr=rank(-fade).fillna(.5)
 # Measure the last five sessions against a disjoint preceding20-session ranking.
 earlier=ret(5,25); latest=ret(0,5)
 leaders=earlier.nlargest(5).index; laggards=earlier.nsmallest(5).index
 catchup=latest.loc[laggards].mean()-latest.loc[leaders].mean()
 scores={'lowvol':lo,'adjusted_switch':adjlead if breadth>=.7 else lo,
         'catchup_guard':adjlead if breadth>=.7 and pd.notna(catchup) and catchup<=0 else lo}
 states.append([date,state,breadth,stock.get(date,np.nan),disp,bool(high.loc[date]),activity.notna().sum(),fade.notna().sum(),catchup])
 entry=b.entry.iloc[0];end=b.exit.iloc[0]
 rows.append([date,entry,'market',px.at[end,'510300.SH']/px.at[entry,'510300.SH']-1,0])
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


st=pd.DataFrame(states,columns=['signal','state','etf_breadth','stock_breadth','dispersion','highvol','activity_coverage','gap_coverage','catchup'])
st.to_parquet(q/'states.parquet',index=False)
print(st.state.value_counts(),st.etf_breadth.corr(st.stock_breadth))
wide=a.pivot(index='signal',columns='rule',values='gross')
d=wide.subtract(wide.adjusted_switch,axis=0)*.9995**2
print('versus existing switch')
for name in ['catchup_guard']:
 x=d[name].dropna();print(name,len(x),x.mean(),hac(x,3))
print((wide.adjusted_switch-wide.lowvol).groupby(st.set_index('signal').state).agg(['count','mean']))


print('catchup broad up',st[(st.etf_breadth>=.7)&(st.catchup>0)].shape[0])
hh=pd.DataFrame(holds,columns=['signal','rule','code'])
last=hh.signal.max()
ticket=hh[hh.signal.eq(last)].copy()
ticket['target_weight']=.2
ticket['planned_entry']=a.loc[a.signal.eq(last),'entry'].iloc[0]
ticket['mode']='historical_replay_only'
ticket.to_json(q/'historical_targets.json',orient='records',date_format='iso',indent=2)
