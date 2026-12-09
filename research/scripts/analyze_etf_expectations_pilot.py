"""Small stock-level feasibility study; does not stand in for sector ETF evidence."""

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

import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from research_etf_expectations import OUT,ROOT,forecasts,revision_at
from research_etf_frozen_validation import context

def main():
 from threadpoolctl import threadpool_limits
 threadpool_limits(limits=1)
 import statsmodels.formula.api as smf
 base,_,px,_=context();dates=px.index
 source=ROOT/'research/results/research_etf_three_drivers_v2_results'
 stock=pd.read_parquet(source/'stock_prices.parquet').pivot(index='date',columns='ts_code',values='adj_close').reindex(dates)
 weights=pd.read_parquet(source/'index_weights.parquet');weights['date']=pd.to_datetime(weights.trade_date)
 snapshots={i:{d:g for d,g in z.groupby('date')} for i,z in weights.groupby('index_code')}
 cache={}
 def members(day):
  if day not in cache:
   members=set()
   for snaps in snapshots.values():
    available=[d for d in snaps if d<=day-pd.Timedelta(days=31)]
    if available:
     d=max(available)
     if (day-d).days<=180:members.update(snaps[d].con_code)
   cache[day]=members
  return cache[day]
 f=forecasts();rows=[]
 for code,g in f.groupby('ts_code'):
  if code not in stock:continue
  for j,r in enumerate(base.itertuples()):
   if code not in members(r.signal):continue
   t=dates.get_loc(r.signal);earlier=dates[t-20]
   prior=stock.at[r.signal,code]/stock.at[earlier,code]-1
   prior_market=px.at[r.signal,'510300.SH']/px.at[earlier,'510300.SH']-1
   post=stock.at[r.exit,code]/stock.at[r.entry,code]-1
   market=px.at[r.exit,'510300.SH']/px.at[r.entry,'510300.SH']-1
   if not np.isfinite([prior,post]).all():continue
   for lag in [1,5]:
    v=revision_at(g,r.signal,earlier,lag)
    if v is None:continue
    row=dict(code=code,signal=r.signal,entry=r.entry,low=r.breadth<.7,breadth=r.breadth,lag=lag,prior=prior,prior_excess=prior-prior_market,
     post=post,post_excess=post-market,revision=v['revision'],brokers=v['brokers'],changed=v['changed'],latest=v['latest'],up=v['revision']>1e-12)
    rows.append(row)
 m=pd.DataFrame(rows);m.to_parquet(OUT/'stock_pilot_panel.parquet',index=False)
 calendar=pd.DatetimeIndex(base.entry);n=len(calendar);rng=np.random.default_rng(2026111321)
 indices=((rng.integers(0,n,(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def interval(v):
  z=v.reindex(calendar).to_numpy();valid=np.isfinite(z);den=valid[indices].sum(axis=1)
  boot=np.nan_to_num(z)[indices].sum(axis=1)/np.maximum(den,1)
  return np.quantile(boot[den>0],[.025,.975]) if valid.sum()>=2 else [np.nan,np.nan]
 summary=[];paired=[];reg=[];sub=[];interactions=[];continuous_sub=[]
 for lag in [1,5]:
  z=m[m.lag.eq(lag)].copy();z['month']=z.entry.dt.strftime('%Y-%m')
  z['unpriced']=z.up&z.prior_excess.le(z.groupby('entry').prior_excess.transform('median'))
  zz=z.copy();zz['low_num']=zz.low.astype(float);zz['up_num']=zz.up.astype(float)
  if zz.entry.nunique()>=12:
   fit=smf.ols('post_excess ~ up_num + up_num:low_num + prior_excess + C(code) + C(month)',data=zz).fit(cov_type='cluster',cov_kwds={'groups':zz.month})
   lo,hi=fit.conf_int().loc['up_num:low_num'];interactions.append(dict(lag=lag,feature='up_x_low',coef=fit.params['up_num:low_num'],t=fit.tvalues['up_num:low_num'],ci_low=lo,ci_high=hi))
  for scope,s in [('all',z),('low',z[z.low]),('high',z[~z.low])]:
   for flag in ['up','unpriced']:
    for label,y in [('prior','prior_excess'),('next','post_excess')]:
     for state in [True,False]:
      chosen=s[s[flag].eq(state)];monthly=chosen.groupby('entry')[y].mean();lo,hi=interval(monthly)
      summary.append(dict(lag=lag,scope=scope,flag=flag,state=state,period=label,observations=len(chosen),months=len(monthly),mean=monthly.mean(),ci_low=lo,ci_high=hi))
     v=pd.Series({d:g[g[flag]][y].mean()-g[~g[flag]][y].mean() for d,g in s.groupby('entry') if g[flag].any() and (~g[flag]).any()},dtype=float)
     lo,hi=interval(v)
     paired.append(dict(lag=lag,scope=scope,flag=flag,period=label,months=len(v),spread=v.mean(),ci_low=lo,ci_high=hi))
   if len(s)>=30 and s.entry.nunique()>=12:
    for feature in ['revision','up_num']:
     s=s.copy();s['up_num']=s.up.astype(float)
     for control in [False,True]:
      formula='post_excess ~ '+feature+(' + prior_excess + C(code) + C(month)' if control else '')
      fit=smf.ols(formula,data=s).fit(cov_type='cluster',cov_kwds={'groups':s.month})
      lo,hi=fit.conf_int().loc[feature]
      reg.append(dict(lag=lag,scope=scope,feature=feature,controls=control,n=len(s),months=s.month.nunique(),coef=fit.params[feature],t=fit.tvalues[feature],ci_low=lo,ci_high=hi))
   if lag==1 and scope=='low':
    for label,ss in [(str(yr),g) for yr,g in s.groupby(s.entry.dt.year)]+[(f'omit_{code}',s[s.code.ne(code)]) for code in sorted(s.code.unique())]:
     v=pd.Series({d:g[g.up].post_excess.mean()-g[~g.up].post_excess.mean() for d,g in ss.groupby('entry') if g.up.any() and (~g.up).any()},dtype=float)
     lo,hi=interval(v);sub.append(dict(group=label,months=len(v),spread=v.mean(),ci_low=lo,ci_high=hi))
    # Sensitivity of the apparent continuous relation; no candidate is promoted from this search.
    for label,ss in [(f'omit_{code}',s[s.code.ne(code)]) for code in sorted(s.code.unique())]+[(f'omit_year_{yr}',s[s.entry.dt.year.ne(yr)]) for yr in sorted(s.entry.dt.year.unique())]:
     if len(ss)<30 or ss.revision.std()<1e-12:continue
     fit=smf.ols('post_excess ~ revision + prior_excess + C(code) + C(month)',data=ss).fit(cov_type='cluster',cov_kwds={'groups':ss.month})
     lo,hi=fit.conf_int().loc['revision'];continuous_sub.append(dict(group=label,n=len(ss),coef=fit.params['revision'],t=fit.tvalues['revision'],ci_low=lo,ci_high=hi))
 for name,data in [('stock_summary',summary),('stock_paired',paired),('stock_regressions',reg),('stock_subgroups',sub),('stock_interactions',interactions),('stock_continuous_subgroups',continuous_sub)]:pd.DataFrame(data).to_csv(OUT/f'{name}.csv',index=False)
 raw=[pd.read_parquet(p) for p in (OUT/'raw').glob('*_20190101_20261030.parquet')]
 raw=[z.dropna(axis=1,how='all') for z in raw if not z.empty]
 available=pd.concat(raw,ignore_index=True)
 updated=pd.to_datetime(available.get('create_time',pd.Series(dtype=str)),errors='coerce')
 audit=dict(stock_month_rows=len(m),stocks=int(m.code.nunique()),months=int(m.entry.nunique()),up_rows_lag1=int(m[m.lag.eq(1)].up.sum()),
  known_date_check=bool((m.latest<m.signal).all()),earliest=str(m.entry.min().date()),latest=str(m.entry.max().date()),
  create_time_nonnull=int(updated.notna().sum()),create_time_min=str(updated.min()),create_time_max=str(updated.max()),
  raw_rows=len(available),limitation='Historical broker forecast archive, no first-publication vintage audit. Stock pilot only, not ETF-wide evidence or net strategy backtest.')
 (OUT/'stock_pilot_checks.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
 print('STOCK_PILOT',json.dumps(audit,ensure_ascii=False),flush=True)
 print(pd.DataFrame(paired).query('lag==1').round(5).to_string(index=False),flush=True)
 print(pd.DataFrame(reg).query('lag==1').round(5).to_string(index=False),flush=True)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
