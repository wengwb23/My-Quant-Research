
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

from etf_daily_review import *
from research_context import hac
Q=ROOT/'research/results/research_etf_frequency_compare_results';Q.mkdir(exist_ok=True)
p=pd.read_parquet(DATA/'research_ready.parquet',columns=['date','ts_code','adj_close','amount','turnover_quality_proxy_pct'])
meta=pd.read_parquet(DATA/'selected_metadata.parquet').set_index('ts_code')
px=p.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
dates=px.index
start,end=pd.Timestamp('2020-01-02'),pd.Timestamp('2026-11-02')
period=dates[(dates>=start)&(dates<=end)]
weekly=list(pd.Series(period,index=period).groupby(period.to_period('W-SUN')).first())
monthly=list(pd.Series(period,index=period).groupby(period.to_period('M')).first())
schedules={'monthly':monthly,'weekly':weekly,'biweekly_A':weekly[::2],'biweekly_B':weekly[1::2]}
schedules={k:sorted(set([start,end]+v)) for k,v in schedules.items()}
# Reuse rolling calculations across signal dates; equivalent to the daily selector.
ret=px.pct_change(fill_method=None)
r=ret.to_numpy()
market=r[:,px.columns.get_loc(PROXIES[0])]
size=r[:,px.columns.get_loc(PROXIES[1])]-market
design=np.column_stack([np.ones(len(r)),market,size])
turn=p.pivot(index='date',columns='ts_code',values='turnover_quality_proxy_pct').reindex_like(px)
amt=p.pivot(index='date',columns='ts_code',values='amount').reindex_like(px).rolling(20).mean()
f=frames(px,turn)
ok=(px.notna().rolling(252).sum()>=240)&px.gt(0)&amt.ge(5000)
for v in f.values():ok &= np.isfinite(v)
text=meta.name.fillna('')+' '+meta.benchmark.fillna('')
allowed=meta.fund_type.eq('股票型')&~text.str.contains(ORIGINAL_EXCLUDE)
extra=text.str.contains(EXTRA_EXCLUDE,case=False)
bmkey=meta.benchmark.astype(str).map(lambda x:re.sub(r'[\s×*%]|收益率|收益','',x))
col=px.columns
def fast(signal):
 i=dates.get_loc(signal)
 valid=ok.iloc[i]&allowed.reindex(col,fill_value=False)
 ff=design[i-251:i+1]
 mr=px.loc[:,PROXIES].iloc[i]/px.loc[:,PROXIES].iloc[i-20]-1
 old=px.loc[:,PROXIES].iloc[i-20]/px.loc[:,PROXIES].iloc[i-40]-1
 short=px.loc[:,PROXIES].iloc[i]/px.loc[:,PROXIES].iloc[i-5]-1
 def adjusted(raw,m,b):return raw-b[0]*m.iloc[0]-b[1]*(m.iloc[1]-m.iloc[0])
 rows=[]
 for j in np.flatnonzero(valid.to_numpy()):
  code=col[j];y=r[i-251:i+1,j]
  mask=np.isfinite(y)&np.isfinite(ff).all(axis=1)
  if mask.sum()<200 or mask[-60:].sum()<50:continue
  fit=lambda x,y,m:np.linalg.lstsq(x[m],y[m],rcond=None)[0][1:]
  beta=(fit(ff,y,mask)+fit(ff[-60:],y[-60:],mask[-60:]))/2
  raw=px.iat[i,j]/px.iat[i-20,j]-1
  now=adjusted(raw,mr,beta)
  if not np.isfinite(now) or not np.isfinite(adjusted(px.iat[i,j]/px.iat[i-5,j]-1,short,beta)):continue
  rows.append([code,bmkey[code],meta.at[code,'category_proxy'],amt.iat[i,j],f['vol20'].iat[i,j],raw,now,adjusted(px.iat[i-20,j]/px.iat[i-40,j]-1,old,beta)])
 b=pd.DataFrame(rows,columns=['code','benchmark','category','amt','vol','ret','now','prior'])
 b=b.sort_values(['amt','code'],ascending=[False,True]).drop_duplicates('benchmark')
 assert len(b)>=10
 b=b[b.category.isin(CATEGORIES)&~b.code.isin(meta.index[extra])].drop_duplicates('category')
 assert len(b)>=5
 breadth=b.ret.gt(0).mean()
 b['strong']=b.now.gt(b.now.median())&b.prior.gt(b.prior.median())
 low=b.sort_values(['vol','code'])
 k=(pd.concat([b[b.strong].sort_values(['now','vol','code'],ascending=[False,True,True]),low[~low.strong]]) if breadth>=.7 else low).head(5)
 return dict(breadth=breadth,branch='persistent_strength' if breadth>=.7 else 'low_volatility',targets=k[['code']].to_dict('records'))

cache={};rows=[]
with threadpool_limits(limits=1):
 for name,entries in schedules.items():
  for entry,exit in zip(entries,entries[1:]):
   signal=dates[dates.get_loc(entry)-1]
   if signal not in cache:cache[signal]=fast(signal)
   t=cache[signal];codes=[r['code'] for r in t['targets']]
   x=px.loc[entry:exit,codes]
   missing=int(x.iloc[[0,-1]].isna().sum().sum())
   rows.append([name,signal,entry,exit,t['breadth'],t['branch'],codes,missing])
  print(name,len(entries)-1,flush=True)
a=pd.DataFrame(rows,columns=['rule','signal','entry','exit','breadth','branch','codes','missing_endpoints'])
ref=pd.read_parquet(ROOT/'research/results/research_etf_domestic_check_results/holdings.parquet')
ref=ref[ref.rule.eq('adjusted_switch')].groupby('signal').code.apply(set)
for r0 in a[a.rule.eq('monthly')].itertuples():
 assert set(r0.codes)==ref.loc[r0.signal], f'Monthly parity failed on {r0.signal}'
a.to_parquet(Q/'holdings.parquet',index=False)
result=[];paths=[]
for cost in [0,5,10,20]:
 fee=cost/10000
 for name,g in a.groupby('rule'):
  if g.missing_endpoints.sum():continue
  cash=1.;path={}
  for r in g.itertuples():
   x=px.loc[r.entry:r.exit,list(r.codes)]
   nav=x.ffill().div(x.iloc[0]).mean(axis=1)
   for d,v in nav.items():path[d]=cash*(1-fee)*v*(1-fee if d==r.exit else 1)
   cash*=nav.iloc[-1]*(1-fee)**2
  y=pd.Series(path).sort_index();values=np.r_[1,y]
  result.append([name,cost,len(g),cash**(365.25/(end-start).days)-1,min(values/np.maximum.accumulate(values)-1),y.iloc[-1]/y.loc['2025-11-03']-1])
  paths.extend((d,name,cost,v) for d,v in y.items())
s=pd.DataFrame(result,columns=['rule','oneway_bp','roundtrips','annual','daily_drawdown','recent_mark_to_mark'])
s.to_parquet(Q/'summary.parquet',index=False)
pd.DataFrame(paths,columns=['date','rule','oneway_bp','nav']).to_parquet(Q/'daily_nav.parquet',index=False)
print('missing',a.groupby('rule').missing_endpoints.sum().to_dict())
print(s.round(4).to_string(index=False))
