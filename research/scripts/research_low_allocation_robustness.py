"""Fixed exposure and concentration candidates, cold resets and cost controls."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from research_etf_frozen_validation import context,market_arrays,arrays_for
from research_etf_passive_filter import MODULES
from etf_validation_engine import risk_metrics
from research_leadership_participation import hashes

OUT=ROOT/'research/results/research_low_allocation_robustness_results'
DEFS=[('full5',1.,5),('low75_5',.75,5),('low50_5',.5,5),('low0',0.,0),('low50_3',.5,3),('low50_1',.5,1)]

def main():
 OUT.mkdir(exist_ok=True);before=hashes()
 engine=ROOT/'research/results/research_etf_passive_filter_results/passive_engine.py'
 sys.path.insert(0,str(engine.parent));from passive_engine import simulate_passive
 base,groups,px,codes=context();spec=json.loads((MODULES/'specifications.json').read_text());k=next(i for i,d in enumerate(spec) if d['name']=='A_dual_tilt')
 plan=np.load(MODULES/'plans.npz');ids0=plan['ids'][k];w0=plan['weights'][k]
 dates,mark,opening,closing,split,rounding,div,pay,rf,market=market_arrays(codes)
 protocol=dict(date='2026-11-15',candidates=DEFS,
  fixed='Inherited .7 breadth state; high state original five and30/25/20/15/10. Low state fixed exposure, equal selected bottom-vol20 firstK, K3 andK1 are concentration sensitivities, not derived optimum. 500CNY passive-only adjustment filter. Cash earns0.',
  tests='10000 cold resets: full, annual, rolling12 and24 at all feasible monthly starts,2021-23,June2026. Standard and combined on all; full10000/100000 with standard,combined,no_minimum,zero_cost. No best candidate promoted.',
  stress='Combined .001 eachside,min10,extra1marketday entry and terminal,nextopen fill,and15bp adverse eachside. Standard .0005,min5,original monthly close. ETFstamp0,lots100,verified dividends/splits.',
  calendar='Original history2020-Jan02 to2026-Nov02; stressed terminalNov03. No expansion or2010-history claimed.12month windows70,24month58; independent account starts, overlapping tests not independent.',
  statistics='Paired rolling net-return differences vs full5 and half5. Calendar-start block bootstrap5000/block12 or24 descriptive. Long overlapping24month windows have few effective blocks. No multiplicity correction. Old history not OOS.',
  inputs={'engine_sha256':hashlib.sha256(engine.read_bytes()).hexdigest(),'plans_sha256':hashlib.sha256((MODULES/'plans.npz').read_bytes()).hexdigest()},live_before=before)
 (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 ids=np.repeat(ids0[None,:,:],len(DEFS),axis=0);weights=np.repeat(w0[None,:,:],len(DEFS),axis=0)
 low=base.breadth.lt(.7).to_numpy()
 for s,(name,exposure,count) in enumerate(DEFS):
  for j in np.flatnonzero(low):
   ids[s,j,:]=-1;weights[s,j,:]=0.
   if count:
    selected=groups[j].sort_values(['vol20','code']).head(count).index
    ids[s,j,:count]=[codes.index(c) for c in selected];weights[s,j,:count]=exposure/count
  assert np.array_equal(ids[s,~low],ids0[~low]) and np.array_equal(weights[s,~low],w0[~low])
  assert np.allclose(weights[s,low].sum(axis=1),exposure)
 assert np.array_equal(ids[0],ids0) and np.allclose(weights[0],w0)
 np.savez_compressed(OUT/'plans.npz',ids=ids,weights=weights)
 rows=[];navs={};monthly_paths=[]
 def run(label,start,stop,cost,capital,save=False):
  n=len(DEFS);scale=capital/10000.
  p=arrays_for([dict(name='combined' if cost=='combined' else 'original')]*n,base,dates)
  entries,ends,modes,commission,minimum=p
  if cost=='no_minimum':minimum[:]=0.
  if cost=='zero_cost':minimum[:]=0.;commission[:]=0.
  if stop is not None:ends[:]=entries[:,stop]
  offset=int(entries[0,start]);entries=entries[:,start:]-offset;ends-=offset
  assert (entries[:,0]==0).all()
  subpay=pay[offset:].copy();subpay[subpay>=0]-=offset
  result=simulate_passive(np.ascontiguousarray(ids[:,start:]),np.ascontiguousarray(weights[:,start:]),entries,ends,modes,commission,minimum/scale,
   mark[offset:]/scale,opening[offset:]/scale,closing[offset:]/scale,split[offset:],rounding[offset:],div[offset:]/scale,subpay,
   np.full((n,len(base)-start),500./scale),np.ones(n,dtype=np.int32),np.ones((n,len(base)-start,len(codes)),dtype=np.float32),np.zeros(n))
  met=risk_metrics(*result[:5],dates[offset:],ends,rf[offset:],market[offset:])
  for s,(name,exposure,count) in enumerate(DEFS):
   row=met.iloc[s].to_dict();row.update(test=label,cost=cost,capital=capital,rule=name,low_exposure=exposure,low_positions=count,account_start_index=start)
   row['final']*=scale;row['fees']*=scale
   obs=result[7][s,:ends[s]]
   row['mean_cash_weight']=float(np.mean(obs[:,2]));row['mean_actual_equity_weight']=1-row['mean_cash_weight']
   row['slippage']=result[5][s,9]*scale
   row['rebalance_frequency_per_year']=row['rebalance_days']/(max(1,(dates[offset+ends[s]]-dates[offset]).days)/365.25)
   rows.append(row)
   if save:
    key=f'{capital}_{cost}_{name}';navs[key]=pd.Series(result[0][s,:ends[s]+1]*scale,index=dates[offset:offset+ends[s]+1])
   if label=='full' and capital==10000:
    # Boundaries are after each rebalance, so changes include both implementations' execution effects.
    boundary=np.r_[entries[s,:len(base)],ends[s]];boundary=np.unique(boundary[boundary<=ends[s]])
    for a,b in zip(boundary[:-1],boundary[1:]):
     absolute=offset+int(a);month=int(np.searchsorted(pd.DatetimeIndex(base.entry),dates[absolute],side='right')-1)
     monthly_paths.append(dict(rule=name,cost=cost,period_start=dates[absolute],period_end=dates[offset+int(b)],signal_breadth=float(base.iloc[month].breadth),return_=result[0][s,int(b)]/result[0][s,int(a)]-1))
 for capital in [10000,100000]:
  for cost in ['standard','combined','no_minimum','zero_cost']:run('full',0,None,cost,capital,True)
 print('FULL ACCOUNTS DONE',flush=True)
 tests=[('2021_2023',int(np.flatnonzero(base.entry.dt.year.eq(2021))[0]),int(np.flatnonzero(base.entry.dt.year.eq(2024))[0])),('2026_Jun',int(np.flatnonzero(base.entry.ge('2026-06-01'))[0]),None)]
 for year in range(2020,2027):
  start=np.flatnonzero(base.entry.dt.year.eq(year));stop=np.flatnonzero(base.entry.dt.year.gt(year))
  if len(start):tests.append((str(year),int(start[0]),int(stop[0]) if len(stop) else None))
 for cost in ['standard','combined']:
  for label,start,stop in tests:run(label,start,stop,cost,10000)
  for horizon in [12,24]:
   for start in range(len(base)-horizon):run(f'rolling{horizon}',start,start+horizon,cost,10000)
   print('ROLLING DONE',cost,horizon,flush=True)
 metrics=pd.DataFrame(rows);metrics.to_csv(OUT/'metrics.csv',index=False);pd.DataFrame(navs).to_parquet(OUT/'daily_nav.parquet')
 mp=pd.DataFrame(monthly_paths);mp.to_csv(OUT/'continuous_period_returns.csv',index=False)
 old=pd.read_parquet(ROOT/'research/results/research_low_breadth_allocation_results/daily_nav.parquet')
 for rule,col in [('full5','1.0'),('low75_5','0.75'),('low50_5','0.5'),('low0','0.0')]:assert np.allclose(navs[f'10000_standard_{rule}'].reindex(old.index),old[col],atol=1e-7)
 rolling=[];rng=np.random.default_rng(202611155)
 for (test,cost),g in metrics[metrics.test.str.startswith('rolling')].groupby(['test','cost']):
  h=int(test.replace('rolling',''));pivot=g.pivot(index='account_start_index',columns='rule',values='net_return').sort_index();n=len(pivot)
  ix=((rng.integers(0,n,(5000,int(np.ceil(n/h))))[:,:,None]+np.arange(h))%n).reshape(5000,-1)[:,:n]
  for ref in ['full5','low50_5']:
   for rule in pivot.columns:
    if ref==rule:continue
    delta=(pivot[rule]-pivot[ref]).to_numpy();boot=delta[ix].mean(axis=1);lo,hi=np.quantile(boot,[.025,.975])
    rolling.append(dict(horizon=h,cost=cost,rule=rule,reference=ref,n=n,wins=int((delta>0).sum()),mean_delta=delta.mean(),median_delta=np.median(delta),worst_delta=delta.min(),ci_low=lo,ci_high=hi))
 pd.DataFrame(rolling).to_csv(OUT/'rolling_comparisons.csv',index=False)
 # Compare risk and fee changes independently of total-return ranking.
 concentration=[]
 full=metrics[metrics.test.eq('full')]
 for (capital,cost),g in full.groupby(['capital','cost']):
  ref=g[g.rule.eq('low50_5')].iloc[0]
  for rule in ['low50_3','low50_1']:
   r=g[g.rule.eq(rule)].iloc[0];concentration.append(dict(capital=capital,cost=cost,rule=rule,net_return_delta=r.net_return-ref.net_return,commission_saved=ref.fees-r.fees,net_pnl_delta=r.final-ref.final,other_path_delta=r.final-ref.final-(ref.fees-r.fees),beta_delta=r.beta-ref.beta,volatility_delta=r.volatility-ref.volatility))
 pd.DataFrame(concentration).to_csv(OUT/'concentration_attribution.csv',index=False)
 assert hashes()==before
 (OUT/'checks.json').write_text(json.dumps(dict(high_state_plans_identical=True,low_target_exposures_checked=True,cold_reset_entries_zero=True,previous_four_daily_paths_match=True,live_files_unchanged=True,accounts=len(metrics)),indent=2),encoding='utf-8')
 print(full.query("capital==10000 and cost in ['standard','combined']")[['cost','rule','net_return','sharpe','max_drawdown','fees']].to_string(index=False))
 print(pd.DataFrame(rolling).query("reference=='full5'").to_string(index=False))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8')
 with threadpool_limits(limits=1):main()
