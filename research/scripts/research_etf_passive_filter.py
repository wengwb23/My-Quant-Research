"""Confirm the fixed passive-only 500-CNY implementation candidate."""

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
from datetime import datetime
import json,sys,hashlib
import numpy as np
import pandas as pd
from research_etf_frozen_validation import context,market_arrays,arrays_for
from research_etf_module_mechanisms import OUT as MODULES
from etf_validation_engine import risk_metrics

ROOT=PROJECT_ROOT
OUT=ROOT/'research/results/research_etf_passive_filter_results'
PREVIOUS=ROOT/'research/results/research_etf_turnover_value_results'
CORE=[('original',0,0),('all_500',500,0),('passive_500',500,1)]

def setup():
 OUT.mkdir(exist_ok=True)
 files=[source_path('etf_validation_engine.py'),source_path('etf_strategy_weights.py'),source_path('etf_frozen_tracking.py'),MODULES/'plans.npz',PREVIOUS/'audit_engine.py']
 hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
 protocol=dict(registered_at=datetime.now().astimezone().isoformat(),live_changes=False,inputs=hashes,
  primary='Confirm passive-only fixed 500-CNY candidate without changing A, breadth, pool, dates or weights. Same ETF prescribed weight must equal previous month weight; never block entry, complete exit, changed weights or terminal liquidation.',
  primary_comparator='Original, all-continuing 500, passive-only 500. No highest-return threshold selected.',
  sensitivity_cny=[250,375,500,625,750,1000,1500,2000],
  capital=[10000,30000,100000,1000000],costs=['standard','combined','no_minimum','zero_cost','fee_x2','next_open','slip_15bp'],
  resets='Yearly and recent5/3/1; 70 overlapping 12-month starts for 10000/30000/100000, standard/combined; 58 24-month and 46 36-month starts for 10000; independent 2020-21/2022-23/2024-2026 blocks.',
  drift='Actual closing weights compared with original prescribed target, daily until next signal execution; cash includes dividend receivable; L1/2 allocation deviation and max single ETF absolute deviation. Month-end rebalance drift is distinct from intramonth drift.',
  inference='5000 circular block bootstrap draws. Block lengths in monthly account starts 12/24/36 by holding horizon. Approximate, overlapping dependent historical observations, no multiplicity adjustment.',
  scope='Original historical representatives, 70-code union, 2020-01 to 2026-11-02; adverse execution terminal Nov03. Does not establish expanded-pool, 2010-history or unseen out-of-sample validity.',
  cost_description='Standard .0005 min5, ETF tax0, 100-share buys, cash no interest. Combined .001 min10, extra day delay/open, .0015 adverse each side. Fixed 500 threshold even when minimum fee changes.')
 p=OUT/'protocol.json'
 if p.exists():assert json.loads(p.read_text(encoding='utf-8'))['inputs']==hashes
 else:p.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 source=(PREVIOUS/'audit_engine.py').read_text(encoding='utf-8').replace('def simulate_audit(','def simulate_passive(',1)
 source=source.replace(' for s in prange(count):',' daily_observations=np.full((count,days,3),np.nan)\n for s in prange(count):',1)
 source=source.replace('  targets=np.zeros(codes,dtype=np.int64)','  desired_weights=np.zeros(codes)\n  targets=np.zeros(codes,dtype=np.int64)',1)
 needle='   if is_entry or terminal:\n'
 extra='''    for c in range(codes):desired_weights[c]=0.
    if is_entry and not terminal:
     for k in range(kmax):
      c=ids[s,month,k]
      if c>=0:desired_weights[c]=weights[s,month,k]
'''
 assert source.count(needle)==1;source=source.replace(needle,needle+extra,1)
 needle='   nav[s,t]=np.nan if invalid or cash<-.00001 else value\n'
 extra='''   max_gap=0.;sum_gap=0.;desired_cash=1.
   for c in range(codes):
    gap=abs(positions[c]*close[t,c]/value-desired_weights[c])
    max_gap=max(max_gap,gap);sum_gap+=gap;desired_cash-=desired_weights[c]
   cash_weight=(cash+receivable)/value
   daily_observations[s,t,0]=max_gap
   daily_observations[s,t,1]=(sum_gap+abs(cash_weight-desired_cash))/2
   daily_observations[s,t,2]=cash_weight
'''
 assert source.count(needle)==1;source=source.replace(needle,needle+extra,1)
 source=source.replace('rebals_out,diagnostics,skipped_actions','rebals_out,diagnostics,skipped_actions,daily_observations',1)
 p=OUT/'passive_engine.py'
 if not p.exists() or p.read_text(encoding='utf-8')!=source:p.write_text(source,encoding='utf-8')
 sys.path.insert(0,str(OUT));from passive_engine import simulate_passive
 return hashes,simulate_passive

def main():
 hashes,simulate=setup();base,_,_,codes=context()
 names=json.loads((MODULES/'specifications.json').read_text());j=next(j for j,s in enumerate(names) if s['name']=='A_dual_tilt')
 p=np.load(MODULES/'plans.npz');ids0=p['ids'][j];weights0=p['weights'][j]
 dates,mark,opening,closing,split,rounding,div,pay,rf,market=market_arrays(codes)
 rows=[];navs={};drifts={};events=[]
 def execute(defs,capital,cost,test='full',start=0,stop=None):
  n=len(defs);scale=capital/10000.
  params=arrays_for([{'name':cost if cost not in ['standard','no_minimum','zero_cost'] else 'original'}]*n,base,dates)
  entries,ends,modes,commission,minimum=params
  if cost=='no_minimum':minimum[:]=0
  if cost=='zero_cost':minimum[:]=0;commission[:]=0
  minimum/=scale
  if stop is not None:ends[:]=entries[:,stop]
  offset=int(entries[0,start]);entries=entries[:,start:]-offset;ends-=offset
  active=int((entries[0]<ends[0]).sum());subpay=pay[offset:].copy();subpay[subpay>=0]-=offset
  month_count=len(base)-start
  result=simulate(np.ascontiguousarray(np.repeat(ids0[None,start:],n,axis=0)),np.ascontiguousarray(np.repeat(weights0[None,start:],n,axis=0)),
   entries,ends,modes,commission,minimum,mark[offset:]/scale,opening[offset:]/scale,closing[offset:]/scale,split[offset:],rounding[offset:],div[offset:]/scale,subpay,
   np.array([[d[1]/scale]*month_count for d in defs]),np.array([d[2] for d in defs],dtype=np.int32),np.ones((n,month_count,len(codes)),dtype=np.float32),np.zeros(n))
  metrics=risk_metrics(*result[:5],dates[offset:],ends,rf[offset:],market[offset:])
  for k,(name,threshold,filter_mode) in enumerate(defs):
   row=metrics.iloc[k].to_dict();row.update(name=name,threshold=threshold,filter_mode=filter_mode,capital=capital,cost=cost,test=test)
   row['final']*=scale;row['fees']*=scale
   diag=result[5][k];daily=result[7][k,:ends[k]] # terminal liquidated cash excluded
   row.update(skips=int(diag[0]),eligible=int(diag[1]),passive_skips=int(diag[5]),active_skips=int(diag[6]),slippage=diag[9]*scale,
    max_entry_single_gap=diag[7],mean_entry_allocation_deviation=diag[8]/active,
    max_daily_single_gap=float(daily[:,0].max()),mean_daily_allocation_deviation=float(daily[:,1].mean()),
    p95_daily_allocation_deviation=float(np.quantile(daily[:,1],.95)),fraction_days_single_gap_gt5pp=float((daily[:,0]>.05).mean()),mean_cash_weight=float(daily[:,2].mean()))
   returns=result[0][k,1:ends[k]+1]/result[0][k,:ends[k]]-1
   row['worst_day']=float(returns.min());row['tail_mean_95']=float(returns[returns<=np.quantile(returns,.05)].mean())
   rows.append(row)
   if filter_mode==1:assert diag[6]==0
   if test=='full':
    key=f'{capital}_{cost}_{name}';navs[key]=pd.Series(result[0][k,:ends[k]+1]*scale,index=dates[offset:offset+ends[k]+1])
    if capital==10000 and name in [d[0] for d in CORE]:
     for col,field in enumerate(['max_single_gap','allocation_deviation','cash_weight']):
      drifts[f'{cost}_{name}_{field}']=pd.Series(result[7][k,:ends[k],col],index=dates[offset:offset+ends[k]])
   if test=='full' and cost=='standard' and capital==10000 and name=='passive_500':
    for m,c in np.argwhere(result[6][k]!=0):
     previous=dict(zip(ids0[m-1],weights0[m-1])) if m>0 else {}
     current=dict(zip(ids0[m],weights0[m]));assert abs(previous.get(c,-1)-current[c])<1e-10
     signed=int(result[6][k,m,c]);notional=abs(signed)*closing[dates.get_loc(base.entry.iloc[m]),c]
     assert 0<notional<500
     events.append(dict(entry=base.entry.iloc[m],code=codes[c],previous_weight=previous[c],current_weight=current[c],signed_shares=signed,notional=notional))
 # Full-period amount sensitivity; 500 is the fixed primary candidate.
 sensitivity=[('original',0,0),('all_500',500,0)]+[(f'passive_{x}',x,1) for x in [250,375,500,625,750,1000,1500,2000]]
 for capital in [10000,30000,100000,1000000]:
  for cost in ['standard','combined']:execute(sensitivity,capital,cost)
 for cost in ['no_minimum','zero_cost','fee_x2','next_open','slip_15bp']:execute(CORE,10000,cost)
 print('FULL GRID DONE',flush=True)
 # Annual and calendar-aligned retrospective independent blocks.
 tests=[]
 for k,r in enumerate(base.itertuples()):
  if r.entry.month==1:tests.append((str(r.entry.year),k,k+12 if k+12<len(base) else None))
 for years in [5,3,1]:
  k=int(np.flatnonzero(base.entry.ge(pd.Timestamp('2026-11-02')-pd.DateOffset(years=years)).to_numpy())[0]);tests.append((f'recent_{years}y',k,None))
 for first,last in [(2020,2021),(2022,2023),(2024,2026)]:
  k=int(np.flatnonzero(base.entry.dt.year.eq(first).to_numpy())[0]);ends_=np.flatnonzero(base.entry.dt.year.gt(last).to_numpy());tests.append((f'block_{first}_{last}',k,int(ends_[0]) if len(ends_) else None))
 for capital in [10000,100000]:
  for cost in ['standard','combined']:
   for test,start,stop in tests:execute(CORE,capital,cost,test,start,stop)
 print('CALENDAR RESETS DONE',flush=True)
 for horizon in [12,24,36]:
  for capital in ([10000,30000,100000] if horizon==12 else [10000]):
   for cost in ['standard','combined']:
    defs=CORE+[('passive_250',250,1),('passive_750',750,1)] if horizon==12 else CORE
    for start in range(len(base)-horizon):execute(defs,capital,cost,f'rolling{horizon}_{base.entry.iloc[start]:%Y-%m}',start,start+horizon)
    print('ROLLING DONE',horizon,capital,cost,flush=True)
 metrics=pd.DataFrame(rows);metrics.to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig')
 pd.DataFrame(navs).to_parquet(OUT/'full_nav.parquet');pd.DataFrame(drifts).to_parquet(OUT/'daily_drift.parquet');pd.DataFrame(events).to_csv(OUT/'suppressed_events.csv',index=False,encoding='utf-8-sig')
 prior=pd.read_csv(PREVIOUS/'metrics.csv')
 checks={}
 for name,oldname in [('original','band_0'),('all_500','band_500'),('passive_500','passive_500')]:
  new=metrics.query("capital==10000 and cost=='standard' and test=='full' and name==@name").iloc[0]
  old=prior.query("capital==10000 and cost=='standard' and test=='full' and name==@oldname").iloc[0]
  assert np.isclose(new.final,old.final,atol=1e-7)
  checks[f'{name}_previous_final_parity']=True
 oldnav=pd.read_parquet(PREVIOUS/'full_period_nav.parquet')['10000_standard_full_band_0'].dropna()
 assert np.allclose(navs['10000_standard_original'],oldnav,atol=1e-7)
 checks.update(original_daily_nav_parity=True,active_adjustments_never_suppressed=True,event_eligibility_and_500_threshold_checked=True,
  live_hashes_unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items()),rows=len(metrics))
 assert checks['live_hashes_unchanged']
 (OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8');print('DONE',checks,flush=True)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
