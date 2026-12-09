"""Monthly evidence and announcement timing, using expanded histories."""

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
from datetime import datetime
import numpy as np
import pandas as pd
from research_etf_three_drivers_v2 import OUT,CACHE,INDEX
from research_etf_frozen_validation import context,select

def financial_at(z,signal):
 z=z[(z.ann_date<signal)&(z.end_date<=z.ann_date)].sort_values(['end_date','ann_date']).drop_duplicates('end_date',keep='last').dropna(subset=['netprofit_yoy'])
 if z.empty:return None
 r=z.iloc[-1];prev=(r.end_date.to_period('Q')-1).end_time.normalize();p=z[z.end_date.eq(prev)]
 if p.empty:return None
 return np.array([r.netprofit_yoy,r.netprofit_yoy-p.iloc[-1].netprofit_yoy,r.or_yoy]),r.ann_date

def bootstrap(values,calendar,indices):
 v=values.reindex(calendar).to_numpy();good=np.isfinite(v);den=good[indices].sum(axis=1)
 if good.sum()<2:return (np.nan,np.nan)
 boot=(np.nan_to_num(v)[indices]*good[indices]).sum(axis=1)/np.maximum(den,1);return tuple(np.quantile(boot[den>0],[.025,.975]))

def main():
 sys.stdout.reconfigure(encoding='utf-8')
 supplement=OUT/'timing_protocol.json'
 if not supplement.exists():supplement.write_text(json.dumps(dict(registered_at=datetime.now().astimezone().isoformat(),
  added_tests='Internal breadth change current20 vs preceding20, same known constituents; first financial confirmation vs previous-signal information using same constituents.',
  announcement='First valid announcement per stock/report period; historical member at announcement with31day snapshot lag; first market session strictly after announcement close as entry; +20 sessions exit; previous20-session price return ending strictly before announcement.',
  comparisons='Improving disclosed growth vs others; raw and CSI300 excess; monthly block uncertainty; not surprise relative to analyst expectations; not a tradable tested strategy'),indent=2),encoding='utf-8')
 base,groups,px,codes=context();dates=px.index
 prices=pd.read_parquet(OUT/'stock_prices.parquet').pivot(index='date',columns='ts_code',values='adj_close').sort_index()
 weights=pd.read_parquet(OUT/'index_weights.parquet');weights['date']=pd.to_datetime(weights.trade_date)
 byindex={index:{d:g.drop_duplicates('con_code') for d,g in z.groupby('date')} for index,z in weights.groupby('index_code')}
 financials={}
 for code in weights.con_code.unique():
  path=CACHE/f'{code}_financial.parquet'
  if not path.exists():continue
  z=pd.read_parquet(path)
  for c in ['ann_date','end_date']:z[c]=pd.to_datetime(z[c],errors='coerce')
  for c in ['netprofit_yoy','or_yoy']:z[c]=pd.to_numeric(z[c],errors='coerce')
  financials[code]=z.dropna(subset=['ann_date','end_date'])
 rows=[];audit=[]
 for j,r in enumerate(base.itertuples()):
  t=dates.get_loc(r.signal);previous_signal=base.iloc[j-1].signal if j else dates[max(0,t-20)]
  for etf,index in INDEX.items():
   if etf not in px or not px.at[r.signal,etf]>0:continue
   snaps=byindex[index];available=[d for d in snaps if d<=r.signal-pd.Timedelta(days=31)]
   if not available:continue
   snapshot=max(available)
   if (r.signal-snapshot).days>180:continue
   w=snaps[snapshot].copy();w['weight']=w.weight/w.weight.sum()
   fvals=[];pfvals=[];fw=[];pfw=[];width=[];priorwidth=[];pw=[];fresh=0.
   for item in w.itertuples():
    f=financials.get(item.con_code)
    if f is not None:
     current=financial_at(f,r.signal);prior=financial_at(f,previous_signal)
     if current is not None:
      fvals.append(current[0]);fw.append(item.weight);fresh+=item.weight*(current[1]>previous_signal)
      audit.append(dict(signal=r.signal,ann_date=current[1],snapshot=snapshot,stock=item.con_code))
     if prior is not None:pfvals.append(prior[0]);pfw.append(item.weight)
    if item.con_code in prices:
     values=prices[item.con_code].reindex([dates[t],dates[t-20],dates[t-40]])
     if values.notna().all():
      width.append(values.iloc[0]>values.iloc[1]);priorwidth.append(values.iloc[1]>values.iloc[2]);pw.append(item.weight)
   fc=sum(fw);pc=sum(pw);med=np.nanmedian(np.array(fvals),axis=0) if fvals else [np.nan]*3
   pmed=np.nanmedian(np.array(pfvals),axis=0) if pfvals else [np.nan]*3
   internal=np.dot(width,pw)/pc if pc else np.nan;prior_internal=np.dot(priorwidth,pw)/pc if pc else np.nan
   # Original A formula estimated independently for this fixed ETF; no future membership or return is used.
   daily=px[['510300.SH','510500.SH',etf]].pct_change(fill_method=None)
   fit=daily.iloc[max(0,t-251):t+1].dropna();short=fit[fit.index>=dates[max(0,t-59)]]
   a=np.nan
   if len(fit)>=200 and len(short)>=50:
    def beta(z):return np.linalg.lstsq(np.column_stack([np.ones(len(z)),z.iloc[:,0],z.iloc[:,1]-z.iloc[:,0]]),z.iloc[:,2],rcond=None)[0][1:]
    b=.5*beta(fit)+.5*beta(short);recent=px.iloc[t]/px.iloc[t-20]-1
    a=recent[etf]-b[0]*recent['510300.SH']-b[1]*(recent['510500.SH']-recent['510300.SH'])
   ret20=px.iloc[t][etf]/px.iloc[t-20][etf]-1;prior40=px.iloc[t-20][etf]/px.iloc[t-60][etf]-1
   confirmed=fc>=.6 and med[0]>0 and med[1]>0
   confirmed_prev=sum(pfw)>=.6 and pmed[0]>0 and pmed[1]>0
   row=dict(entry=r.entry,signal=r.signal,exit=r.exit,etf=etf,index=index,breadth=r.breadth,low=r.breadth<.7,A=a,return20=ret20,prior40=prior40,
    financial_coverage=fc,price_coverage=pc,profit_yoy=med[0],profit_change=med[1],revenue_yoy=med[2],internal_breadth=internal,
    breadth_change=internal-prior_internal,fresh_financial_weight=fresh,earnings=confirmed,
    revenue_confirmed=confirmed and med[2]>0,price_expansion=fc>=.6 and not confirmed and pc>=.6 and internal>=.5 and ret20>0 and a>0,
    repair=ret20>0 and prior40<0,common_candidate=ret20>0 and a>0,
    first_confirmation=confirmed and not confirmed_prev and fresh>0,
    original_representative=etf in groups[j].index)
   for horizon in [1,2,3]:
    row[f'next{horizon}']=px.at[base.iloc[j+horizon-1].exit,etf]/px.at[r.entry,etf]-1 if j+horizon<=len(base) else np.nan
   rows.append(row)
 m=pd.DataFrame(rows);m.to_parquet(OUT/'driver_panel.parquet',index=False)
 a=pd.DataFrame(audit);assert (a.ann_date<a.signal).all() and ((a.signal-a.snapshot).dt.days>=31).all();a.to_parquet(OUT/'asof_audit.parquet',index=False)
 calendar=pd.DatetimeIndex(base.entry);n=len(calendar);rng=np.random.default_rng(2026111241)
 indices=((rng.integers(0,n,(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 summaries=[];paired=[]
 for scope,z in [('all',m),('low',m[m.low]),('2020_2021',m[m.entry.dt.year.le(2021)]),('2022_2024',m[m.entry.dt.year.between(2022,2024)]),('2025_2026',m[m.entry.dt.year.ge(2025)])]:
  for flag in ['earnings','revenue_confirmed','price_expansion','repair','first_confirmation']:
   selected=z[z[flag]]
   if selected.empty:continue
   for horizon in [1,2,3]:
    monthly=selected.groupby('entry')[f'next{horizon}'].mean();lo,hi=bootstrap(monthly,calendar,indices)
    summaries.append(dict(scope=scope,flag=flag,horizon=horizon,observations=int(selected[f'next{horizon}'].notna().sum()),months=int(monthly.notna().sum()),mean=monthly.mean(),ci_low=lo,ci_high=hi))
  common=z[z.common_candidate&z.financial_coverage.ge(.6)&z.price_coverage.ge(.6)].copy()
  for label in ['earnings','revenue_confirmed','repair','internal_majority','expanding_breadth']:
   common['flag']=common.internal_breadth.ge(.5) if label=='internal_majority' else common.breadth_change.gt(0) if label=='expanding_breadth' else common[label]
   pairs={entry:g[g.flag].next1.mean()-g[~g.flag].next1.mean() for entry,g in common.groupby('entry') if g.flag.any() and (~g.flag).any()}
   values=pd.Series(pairs,dtype=float);lo,hi=bootstrap(values,calendar,indices)
   paired.append(dict(scope=scope,feature=label,months=len(values),mean=values.mean(),ci_low=lo,ci_high=hi))
 pd.DataFrame(summaries).to_csv(OUT/'horizon_summary.csv',index=False);pd.DataFrame(paired).to_csv(OUT/'paired_summary.csv',index=False)
 timing=m[m.first_confirmation].copy();timing['post_minus_pre']=timing.next1-timing.return20;timing.to_csv(OUT/'confirmation_timing.csv',index=False)
 print('PANEL',len(m),m.entry.nunique(),flush=True)
 print(pd.DataFrame(paired).query("scope=='low'").round(5).to_string(index=False),flush=True)
 print('TIMING',timing[['return20','next1','post_minus_pre']].mean().to_dict(),'n',len(timing),flush=True)
 announcement_events(financials,weights,prices,px)

def announcement_events(financials,weights,prices,px):
 dates=px.index;events=[]
 byindex={index:{d:g for d,g in z.groupby('date')} for index,z in weights.groupby('index_code')};universe_cache={}
 def universe(day):
  if day in universe_cache:return universe_cache[day]
  members=set()
  for snapshots in byindex.values():
   available=[d for d in snapshots if d<=day-pd.Timedelta(days=31)]
   if available:
    d=max(available)
    if (day-d).days<=180:members.update(snapshots[d].con_code)
  universe_cache[day]=members;return members
 for code,f in financials.items():
  if code not in prices:continue
  f=f[(f.end_date<=f.ann_date)&f.ann_date.between(pd.Timestamp('2020-01-01'),pd.Timestamp('2026-11-02'))].dropna(subset=['netprofit_yoy']).sort_values(['end_date','ann_date']).drop_duplicates('end_date',keep='first')
  stock=prices[code].reindex(dates)
  for r in f.itertuples():
   day=r.ann_date
   if code not in universe(day):continue
   prev=(r.end_date.to_period('Q')-1).end_time.normalize();previous=financials[code]
   previous=previous[(previous.end_date.eq(prev))&(previous.ann_date<day)].dropna(subset=['netprofit_yoy']).sort_values('ann_date')
   if previous.empty:continue
   change=r.netprofit_yoy-previous.iloc[-1].netprofit_yoy
   before=int(dates.searchsorted(day,side='left'))-1;entry=int(dates.searchsorted(day,side='right'));exit=entry+20
   if before<20 or exit>=len(dates):continue
   levels=stock.iloc[[before-20,before,entry,exit]]
   if levels.isna().any():continue
   pre=levels.iloc[1]/levels.iloc[0]-1;post=levels.iloc[3]/levels.iloc[2]-1
   market_pre=px.iloc[before]['510300.SH']/px.iloc[before-20]['510300.SH']-1
   market_post=px.iloc[exit]['510300.SH']/px.iloc[entry]['510300.SH']-1
   events.append(dict(code=code,ann_date=day,end_date=r.end_date,entry=dates[entry],exit=dates[exit],improving=r.netprofit_yoy>0 and change>0,
    profit_yoy=r.netprofit_yoy,change=change,pre20=pre,post20=post,pre_excess=pre-market_pre,post_excess=post-market_post))
 events=pd.DataFrame(events);events.to_parquet(OUT/'announcement_events.parquet',index=False)
 summary=events.groupby('improving')[['pre20','post20','pre_excess','post_excess']].mean();summary['events']=events.groupby('improving').size();summary.to_csv(OUT/'announcement_summary.csv')
 print('ANNOUNCEMENTS',summary.round(5).to_string(),flush=True)
 import statsmodels.formula.api as smf
 from threadpoolctl import threadpool_limits
 events['month']=events.ann_date.dt.to_period('M').astype(str)
 events['improving_num']=events.improving.astype(float)
 regressions=[]
 with threadpool_limits(limits=1):
  for controlled in [False,True]:
   formula='post_excess ~ improving_num'+(' + pre_excess + C(code) + C(month)' if controlled else '')
   fit=smf.ols(formula,data=events).fit(cov_type='cluster',cov_kwds={'groups':events.month})
   lo,hi=fit.conf_int().loc['improving_num'];regressions.append(dict(controls=controlled,events=len(events),months=events.month.nunique(),coefficient=fit.params.improving_num,t=fit.tvalues.improving_num,ci_low=lo,ci_high=hi))
 pd.DataFrame(regressions).to_csv(OUT/'announcement_regressions.csv',index=False)
 print('ANNOUNCEMENT_REGRESSION',pd.DataFrame(regressions).round(5).to_string(index=False),flush=True)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
