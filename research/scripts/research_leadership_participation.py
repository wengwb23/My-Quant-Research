"""Predefined leadership stability and stock participation diagnostics; no trading edits."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
import statsmodels.api as sm
from research_etf_frozen_validation import context,select
from research_limitup_flow_history import read_members

OUT=ROOT/'research/results/research_leadership_participation_results'
MAP={'bank':'801780.SI','coal':'801950.SI','steel':'801040.SI','auto':'801880.SI',
 'defense':'801740.SI','media':'801760.SI','realestate':'801180.SI','telecom':'801770.SI',
 'electronics':'801080.SI','appliances':'801110.SI','agriculture':'801010.SI',
 'transport':'801170.SI','chemicals':'801030.SI','healthcare':'801150.SI',
 'utilities':'801160.SI','metals':'801050.SI','environment':'801970.SI',
 'industry_machinery':'801890.SI'}
LIVE=['etf_daily_review.py','etf_rotation_frozen_v1.json','etf_strategy_weights.py']
def hashes():return {f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in LIVE}
def top(x):return set(x.sort_values(ascending=False,kind='stable').head(5).index)

def main():
 OUT.mkdir(exist_ok=True);before=hashes()
 protocol={'date':'2026-11-15','live_before':before,'hypotheses':[
 'H1: same eligible ETF pool, top5 raw20-return overlap with previous nonoverlapping20 predicts next-period A-momentum minus low-vol return beyond continuous breadth.',
 'H2: within-industry fraction of stocks with positive20-day return moderates cross-sectional A ranking predictive association. Monthly rank-IC high-participation minus low-participation, descriptive only.'],
 'no_optimization':'20 days and five leaders inherited. No grid or threshold selection. H1 continuous regressions; H2 within-month median for description only; unchanged original execution.',
 'mapping':MAP,'limits':'Historical L1 proxy, not actual ETF holdings. Reused exploratory sample, not independent OOS. No fund-flow or causal claim. Gross holding-period price returns, no executable strategy or net Alpha.',
 'tests':'H1 HAC3, secondary controls market20,size20,marketvol20. H2 monthly equal-weight rank IC, six-month circular blocks5000. Report annual and early/late.'}
 p=OUT/'protocol.json'
 if not p.exists():p.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 base,groups,px,_=context();base=base.reset_index(drop=True)
 rows=[];monthly=[]
 for j,r in enumerate(base.itertuples()):
  g=groups[j];t=px.index.get_loc(r.signal)
  now=(px.iloc[t]/px.iloc[t-20]-1);past=(px.iloc[t-20]/px.iloc[t-40]-1)
  assert now[g.index].notna().all() and past[g.index].notna().all()
  leaders=top(now[g.index]);previous=top(past[g.index]);retention=len(leaders&previous)/5
  _,_,_,a,_,low=select(g,px,r.signal,fixed_breadth=r.breadth)
  aa=pd.Series(a,index=g.index);leadA=aa.sort_values(ascending=False,kind='stable').head(5).index
  f=px.loc[r.exit,g.index]/px.loc[r.entry,g.index]-1;assert f.notna().all()
  # Equal weights isolate selection; the current rule's forced-high branch is also reported.
  chosen,w,*_=select(g,px,r.signal,fixed_breadth=1.)
  monthly.append(dict(signal=r.signal,entry=r.entry,exit=r.exit,breadth=r.breadth,retention=retention,
   market20=now['510300.SH'],size20=now['510500.SH']-now['510300.SH'],
   marketvol20=px['510300.SH'].iloc[t-20:t+1].pct_change(fill_method=None).std(),
   a_minus_low=f[leadA].mean()-f[low[:5]].mean(),raw_minus_low=f[list(leaders)].mean()-f[low[:5]].mean(),
   original_high_minus_low=float(f[chosen]@w)-f[low[:5]].mean(),
   leaders=','.join(sorted(g.loc[list(leaders),'category'])),previous_leaders=','.join(sorted(g.loc[list(previous),'category']))))
  for c in g.index:rows.append(dict(signal=r.signal,entry=r.entry,code=c,category=g.at[c,'category'],A=aa[c],raw20=now[c],vol20=g.at[c,'vol20'],future=f[c],pool_excess=f[c]-f.mean()))
 m=pd.DataFrame(monthly);z=pd.DataFrame(rows)
 # Build only contemporaneously known stock membership, never future ETF constituents.
 members=read_members();files=sorted((ROOT/'data/limitup_flow/daily').glob('*.parquet'))
 days=pd.DatetimeIndex([pd.Timestamp(f.stem) for f in files]);cache={};part=[]
 for k,signal in enumerate(sorted(z.signal.unique())):
  signal=pd.Timestamp(signal);ds=days[days<=signal][-20:]
  if len(ds)!=20 or ds[-1]!=signal:continue
  for d in ds:
   if d not in cache:
    q=pd.read_parquet(ROOT/f'data/limitup_flow/daily/{d:%Y%m%d}.parquet',columns=['ts_code','close','pre_close'])
    assert not q.ts_code.duplicated().any()
    cache[d]=np.log(q.set_index('ts_code').close/q.set_index('ts_code').pre_close).replace([np.inf,-np.inf],np.nan)
  logs=pd.concat([cache[d].rename(d) for d in ds],axis=1);ret=np.expm1(logs.sum(axis=1,min_count=20))
  mem=members[members.start.lt(signal)&(members.end.isna()|members.end.gt(signal))].copy()
  bad=mem.groupby('ts_code').l1_code.nunique(dropna=False).gt(1)
  mem=mem[~mem.ts_code.isin(bad[bad].index)].sort_values('start').drop_duplicates('ts_code',keep='last')
  mem['r20']=mem.ts_code.map(ret)
  for sector,g in mem.groupby('l1_code'):
   valid=g.r20.dropna()
   if len(valid)>=20:part.append(dict(signal=signal,l1=sector,participation=float(valid.gt(0).mean()),stocks=len(valid),coverage=len(valid)/len(g)))
  cache={d:v for d,v in cache.items() if d>=ds[0]}
  if k%15==0:print('PARTICIPATION',k+1,len(base),flush=True)
 participation=pd.DataFrame(part);participation.to_parquet(OUT/'stock_participation.parquet',index=False)
 z['l1']=z.category.map(MAP);z=z.merge(participation,on=['signal','l1'],how='left',validate='many_to_one')
 m.to_csv(OUT/'monthly.csv',index=False);z.to_parquet(OUT/'panel.parquet',index=False)
 regress=[]
 for target in ['a_minus_low','raw_minus_low','original_high_minus_low']:
  for controls in [[],['breadth'],['breadth','market20','size20','marketvol20']]:
   x=sm.add_constant(m[['retention']+controls]);fit=sm.OLS(m[target],x).fit(cov_type='HAC',cov_kwds={'maxlags':3})
   lo,hi=fit.conf_int().loc['retention']
   regress.append(dict(target=target,controls=','.join(controls) or 'none',n=len(m),coefficient=fit.params['retention'],ci_low=lo,ci_high=hi,p=fit.pvalues['retention']))
 pd.DataFrame(regress).to_csv(OUT/'stability_regressions.csv',index=False)
 # Each month's IC is one observation; no pretending stocks/months are independent.
 ics=[]
 for entry,g in z.dropna(subset=['participation']).groupby('entry'):
  if len(g)<8:continue
  med=g.participation.median();hi=g[g.participation>med];lo=g[g.participation<=med]
  if min(len(hi),len(lo))<4:continue
  def ic(v,c):return v[c].corr(v.future,method='spearman')
  ics.append(dict(entry=entry,n=len(g),coverage=g.coverage.mean(),high_A_IC=ic(hi,'A'),low_A_IC=ic(lo,'A'),
   A_IC_diff=ic(hi,'A')-ic(lo,'A'),raw_IC_diff=ic(hi,'raw20')-ic(lo,'raw20'),participation_IC=ic(g,'participation')))
 ic=pd.DataFrame(ics);ic.to_csv(OUT/'monthly_ic.csv',index=False)
 rng=np.random.default_rng(20261115);n=len(m);idx=((rng.integers(0,n,(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def ci(v):
  a=v.reindex(pd.DatetimeIndex(m.entry)).to_numpy();den=np.isfinite(a)[idx].sum(1);vals=np.nan_to_num(a)[idx].sum(1)/np.maximum(den,1)
  return np.quantile(vals[den>0],[.025,.975])
 summaries=[]
 for scope,s in [('all',ic),('2020_2022',ic[ic.entry.dt.year<=2022]),('2023_2026',ic[ic.entry.dt.year>=2023])]+[(str(y),g) for y,g in ic.groupby(ic.entry.dt.year)]:
  for metric in ['A_IC_diff','raw_IC_diff','participation_IC']:
   v=s.set_index('entry')[metric].dropna();lo,hi=ci(v)
   summaries.append(dict(scope=scope,metric=metric,months=len(v),mean=v.mean(),ci_low=lo,ci_high=hi))
 pd.DataFrame(summaries).to_csv(OUT/'participation_summary.csv',index=False)
 # Descriptive cells fixed from existing breadth convention; stability split is not a rule.
 cells=[]
 for high,g in m.groupby(m.breadth.ge(.7)):
  for retained,s in g.groupby(g.retention.ge(.6)):
   v=s.set_index('entry').a_minus_low;lo,hi=ci(v)
   cells.append(dict(high_breadth=bool(high),retained_at_least3=bool(retained),months=len(s),mean=v.mean(),ci_low=lo,ci_high=hi))
 pd.DataFrame(cells).to_csv(OUT/'descriptive_cells.csv',index=False)
 assert hashes()==before
 checks=dict(live_unchanged=True,months=len(m),participation_months=len(ic),signal_before_entry=bool((m.signal<m.entry).all()),
  target_after_entry=bool((m.exit>m.entry).all()),matched_rows=int(z.participation.notna().sum()),total_rows=len(z),
  coverage_min=float(z.coverage.min()),coverage_mean=float(z.coverage.mean()))
 assert checks['signal_before_entry'] and checks['target_after_entry']
 (OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
 print('CHECKS',checks);print(pd.DataFrame(regress).to_string(index=False));print(pd.DataFrame(summaries).to_string(index=False));print(pd.DataFrame(cells).to_string(index=False))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
