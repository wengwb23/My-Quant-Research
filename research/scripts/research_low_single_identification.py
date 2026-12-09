"""Frozen low-state single-name candidate: sector exclusions and random controls."""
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
OUT=ROOT/'research/results/research_low_single_identification_results'

def main():
 OUT.mkdir(exist_ok=True);before=hashes();engine=ROOT/'research/results/research_etf_passive_filter_results/passive_engine.py'
 sys.path.insert(0,str(engine.parent));from passive_engine import simulate_passive
 base,groups,px,codes=context();spec=json.loads((MODULES/'specifications.json').read_text());idx=next(i for i,v in enumerate(spec) if v['name']=='A_dual_tilt')
 p=np.load(MODULES/'plans.npz');oi=p['ids'][idx];ow=p['weights'][idx]
 dates,mark,opening,closing,split,rounding,div,pay,rf,market=market_arrays(codes)
 definitions=[dict(name='full5',k=5,exposure=1.),dict(name='half5',k=5,exposure=.5),dict(name='half1',k=1,exposure=.5),dict(name='cash',k=0,exposure=0.)]
 exclusions=[['bank'],['transport'],['utilities'],['realestate'],['bank','transport','utilities','realestate']]
 for excluded in exclusions:
  for k in [1,5]:definitions.append(dict(name='half'+str(k)+'_no_'+'_'.join(excluded),k=k,exposure=.5,excluded=excluded))
 definitions += [dict(name='half_bank',k=1,exposure=.5,mode='bank'),dict(name='half_second',k=1,exposure=.5,rank=1),dict(name='half_fifth',k=1,exposure=.5,rank=4)]
 protocol=dict(date='2026-11-15',primary='Fixed half1 candidate vs half5: remove bank from LOW-STATE choices only, keep original breadth and HIGH plans; both comparator and candidate exclude same sector. Secondary remove transport/utilities/realestate and allfour, chosen by prior frequency not returns.',
  controls='Same high plans, same .5 low exposure: fixed bank when eligible else cash; second/fifth vol ranks;500 independently seeded uniform single-name plans from all eligible sectors and500 from bottom5. Fixed bank benchmark is post-hoc mechanism diagnostic. No randomness in actual candidate.',
  leave_year='For full5/half5/half1/cash set all target weights0 during each omitted calendar year, preserving calendar/cash continuity; not simply deleting returns or claiming independent years. Standard and combined, plus cold year and June accounts.',
  execution='Inherited verified account .0005/min5 standard, combined .001/min10,nextdayopen/15bp; ETFstamp0,lots100,passive500,initial10000,cash0,original corporate actions and CGB1y risk metrics. Full standard2020-Jan02 through2026-Nov02; combinedNov03.',
  limitations='Retrospective next test chosen after half1 performed well. Exclusions fixed low branch only, not sector-neutral strategy.1000 random controls conditional on existing data, not independent OOS or full research multiple-test correction.',
  inputs={'engine':hashlib.sha256(engine.read_bytes()).hexdigest(),'plans':hashlib.sha256((MODULES/'plans.npz').read_bytes()).hexdigest()},live_before=before)
 (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 low=base.breadth.lt(.7).to_numpy();n=len(definitions)
 ids=np.repeat(oi[None],n,axis=0);weights=np.repeat(ow[None],n,axis=0);trace=[]
 for s,d in enumerate(definitions):
  for j in np.flatnonzero(low):
   ordered=groups[j].sort_values(['vol20','code']);ordered=ordered[~ordered.category.isin(d.get('excluded',[]))]
   if d.get('mode')=='bank':selected=ordered[ordered.category.eq('bank')].head(1)
   elif d.get('rank') is not None:selected=ordered.iloc[d['rank']:d['rank']+1]
   else:selected=ordered.head(d['k'])
   assert len(selected)==d['k'] or d.get('mode')=='bank'
   ids[s,j]=-1;weights[s,j]=0.
   if len(selected):
    ids[s,j,:len(selected)]=[codes.index(c) for c in selected.index];weights[s,j,:len(selected)]=d['exposure']/len(selected)
   trace.append(dict(rule=d['name'],entry=base.iloc[j].entry,codes=','.join(selected.index),categories=','.join(selected.category),target_exposure=float(weights[s,j].sum())))
  assert np.array_equal(ids[s,~low],oi[~low]) and np.array_equal(weights[s,~low],ow[~low])
 for s,d in enumerate(definitions):
  excluded=set(d.get('excluded',[]))
  for j in np.flatnonzero(low):assert not(set(groups[j].loc[[codes[c] for c in ids[s,j] if c>=0],'category'])&excluded)
 pd.DataFrame(trace).to_csv(OUT/'selection_trace.csv',index=False);np.savez_compressed(OUT/'plans.npz',ids=ids,weights=weights)
 rows=[];navs={}
 def run(plans,w,names,test,cost,start=0,stop=None,save=False):
  n=len(names);entries,ends,modes,comm,minimum=arrays_for([dict(name='combined' if cost=='combined' else 'original')]*n,base,dates)
  if cost=='zero_cost':comm[:]=0.;minimum[:]=0.
  if stop is not None:ends[:]=entries[:,stop]
  offset=int(entries[0,start]);entries=entries[:,start:]-offset;ends-=offset;spay=pay[offset:].copy();spay[spay>=0]-=offset
  result=simulate_passive(np.ascontiguousarray(plans[:,start:]),np.ascontiguousarray(w[:,start:]),entries,ends,modes,comm,minimum,mark[offset:],opening[offset:],closing[offset:],split[offset:],rounding[offset:],div[offset:],spay,
   np.full((n,len(base)-start),500.),np.ones(n,dtype=np.int32),np.ones((n,len(base)-start,len(codes)),dtype=np.float32),np.zeros(n))
  met=risk_metrics(*result[:5],dates[offset:],ends,rf[offset:],market[offset:])
  for s,name in enumerate(names):
   row=met.iloc[s].to_dict();row.update(rule=name,test=test,cost=cost);rows.append(row)
   if save:navs[cost+'_'+name]=pd.Series(result[0][s,:ends[s]+1],index=dates[offset:offset+ends[s]+1])
  return met,result[0]
 names=[d['name'] for d in definitions]
 for cost in ['standard','combined','zero_cost']:run(ids,weights,names,'full',cost,save=True)
 print('DETERMINISTIC FULL DONE',flush=True)
 for cost in ['standard','combined']:
  for year in range(2020,2027):
   en=np.flatnonzero(base.entry.dt.year.eq(year));nxt=np.flatnonzero(base.entry.dt.year.gt(year))
   run(ids,weights,names,str(year),cost,int(en[0]),int(nxt[0]) if len(nxt) else None)
   omitted=weights[:4].copy();omitted[:,en]=0.
   run(ids[:4],omitted,names[:4],f'omit_{year}',cost)
  june=int(np.flatnonzero(base.entry.ge('2026-06-01'))[0]);run(ids,weights,names,'2026_Jun',cost,june)
 print('YEAR TESTS DONE',flush=True)
 old=pd.read_parquet(ROOT/'research/results/research_low_allocation_robustness_results/daily_nav.parquet')
 for name,ref in [('full5','full5'),('half5','low50_5'),('half1','low50_1'),('cash','low0')]:
  for cost in ['standard','combined','zero_cost']:
   reference=old['10000_'+cost+'_'+ref].dropna();assert np.allclose(navs[cost+'_'+name].reindex(reference.index),reference,atol=1e-7)
 # Return-only conditional permutation-style randomization: full execution and metrics for every path.
 rng=np.random.default_rng(202611156);random_rows=[]
 for pool in ['all','bottom5']:
  for batch in range(5):
   draws=100;rid=np.repeat(oi[None],draws,axis=0);rw=np.repeat(ow[None],draws,axis=0)
   for j in np.flatnonzero(low):
    ordered=groups[j].sort_values(['vol20','code']);available=ordered if pool=='all' else ordered.head(5)
    picked=rng.choice([codes.index(c) for c in available.index],size=draws)
    rid[:,j]=-1;rw[:,j]=0.;rid[:,j,0]=picked;rw[:,j,0]=.5
   labels=[f'random_{pool}_{batch*100+k}' for k in range(draws)]
   for cost in ['standard','combined']:
    met,_=run(rid,rw,labels,'random_'+pool,cost)
    for k,r in met.iterrows():random_rows.append(dict(pool=pool,cost=cost,draw=batch*100+k,net_return=r.net_return,sharpe=r.sharpe,max_drawdown=r.max_drawdown,fees=r.fees))
   print('RANDOM',pool,(batch+1)*100,flush=True)
 m=pd.DataFrame(rows);m.to_csv(OUT/'metrics.csv',index=False);pd.DataFrame(navs).to_parquet(OUT/'daily_nav.parquet');random=pd.DataFrame(random_rows);random.to_csv(OUT/'random_controls.csv',index=False)
 distribution=[]
 for (pool,cost),g in random.groupby(['pool','cost']):
  candidate=m[(m.test=='full')&(m.cost==cost)&(m.rule=='half1')].iloc[0]
  exceeded=int(g.net_return.ge(candidate.net_return).sum())
  distribution.append(dict(pool=pool,cost=cost,n=len(g),candidate_return=candidate.net_return,random_mean=g.net_return.mean(),random_median=g.net_return.median(),random_p05=g.net_return.quantile(.05),random_p95=g.net_return.quantile(.95),at_or_above=exceeded,conditional_rank_fraction=float(g.net_return.lt(candidate.net_return).mean()),tail_fraction_plus1=(exceeded+1)/(len(g)+1)))
 pd.DataFrame(distribution).to_csv(OUT/'random_summary.csv',index=False)
 assert hashes()==before
 (OUT/'checks.json').write_text(json.dumps(dict(high_branch_unchanged=True,excluded_low_categories_absent=True,previous_daily_nav_parity=True,live_unchanged=True,accounts=len(m),random_paths=1000,random_execution_accounts=len(random)),indent=2),encoding='utf-8')
 print(m[(m.test=='full')&(m.cost=='standard')][['rule','net_return','sharpe','max_drawdown','fees']].to_string(index=False));print(pd.DataFrame(distribution).to_string(index=False))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8')
 with threadpool_limits(limits=1):main()
