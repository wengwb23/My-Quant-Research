"""Value of not trading: fixed-signal execution experiments, no live changes."""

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
OUT=ROOT/'research/results/research_etf_turnover_value_results'
THRESHOLDS=[0,100,250,375,500,625,750,1000,1500,2000]
CAPITALS=[10000,30000,100000,1000000]
COSTS=['standard','no_minimum','zero_cost','fee_x2','next_open','slip_15bp','combined']
N_RANDOM=1000

def register():
 OUT.mkdir(exist_ok=True)
 inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source_path('etf_validation_engine.py'),source_path('etf_strategy_weights.py'),source_path('etf_frozen_tracking.py'),MODULES/'plans.npz']}
 protocol=dict(registered_at=datetime.now().astimezone().isoformat(),live_changes=False,inputs=inputs,
  primary='Does suppressing expensive continuing-position adjustments improve net implementation? Rankings, ETF choices, state definitions, weights, monthly dates remain frozen.',
  amounts_cny=THRESHOLDS,capital_cny=CAPITALS,costs=COSTS,
  threshold='Fixed CNY thresholds across cost controls, including zero commissions, to isolate costs; stress dynamic 1000-CNY threshold is separately labelled. Original candidate is 500 CNY, not re-optimized.',
  eligibility='Only nonzero adjustments where actual position and rounded target are both positive. New purchases, full exits, terminal liquidation always execute.',
  passive_control='500 CNY filter only if same ETF had exactly same prescribed weight at preceding monthly target; contrast all continuing versus passive-drift-only versus changed-weight-only.',
  accounting='Exact terminal gain difference = commission saving + slippage saving + other price/dividend/position-path difference. Other includes reinvestment of saved costs and changed affordable lots, not causal pure timing skill.',
  no_cost_control='Re-simulate both paths with no cost; still use fixed 500-CNY threshold. This changes affordable shares; distinct from fixed-share accounting decomposition.',
  dates='2020-01 to 2026-11-02, joint stress terminal 2026-11-03. Original 70-code historical union; no full-market historical claims.',
  validation='Full grid; annual resets and near5/3/1 years for 10000/100000 capital, original/500 and passive500 with standard/combined costs. 70 rolling one-year 10000 accounts for original/250/375/500/625/750 under standard/combined; 500 fixed candidate, no best-grid promotion.',
  random_control=dict(draws_per_cost=N_RANDOM,costs=['standard','combined'],seed=2026111217,
   rule='Bernoulli suppress any continuing adjustment, calibrated skip probability = skips/eligible from observed 500-CNY filter full path. Global matching uses historical information ONLY as an ex post diagnostic, not a deployable rule or predictive p-value. Check realized skip-count differences.'),
  inference='Circular blocks of 12 rolling-account starts; 5000 draws, no multiple-testing correction. These are overlapping historical windows, not new out-of-sample.',
  caveats='This study cannot establish universally optimal threshold, alpha forecasting value, elimination of industry rotation costs, or reduced weak-market beta.')
 p=OUT/'protocol.json'
 if p.exists():assert json.loads(p.read_text(encoding='utf-8'))['inputs']==inputs
 else:p.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 return inputs

def engine():
 source=(source_path('etf_validation_engine.py')).read_text(encoding='utf-8')
 source=source.replace('def simulate(','def simulate_audit(',1).replace('dividend,pay_index):','dividend,pay_index,bands,filter_modes,draws,probabilities):',1)
 source=source.replace(' for s in prange(count):',' diagnostics=np.zeros((count,10))\n skipped_actions=np.zeros((count,months,codes),dtype=np.int32)\n for s in prange(count):',1)
 insertion='''    if is_entry and not terminal:
     for c in range(codes):
      delta=targets[c]-positions[c]
      if positions[c]>0 and targets[c]>0 and delta!=0:
       diagnostics[s,1]+=1
       previous_weight=-1.
       current_weight=0.
       if month>0:
        for k in range(kmax):
         if ids[s,month-1,k]==c:previous_weight=weights[s,month-1,k]
       for k in range(kmax):
        if ids[s,month,k]==c:current_weight=weights[s,month,k]
       passive=abs(previous_weight-current_weight)<1e-10
       price=opening[t,c] if fill_modes[s] else closing[t,c]
       eligible=(filter_modes[s]==0 or (filter_modes[s]==1 and passive) or (filter_modes[s]==2 and not passive))
       suppress=(abs(delta)*price<bands[s,month] and eligible) or draws[s,month,c]<probabilities[s]
       if suppress:
        skipped_actions[s,month,c]=delta
        diagnostics[s,0]+=1
        diagnostics[s,2 if delta>0 else 3]+=1
        diagnostics[s,4]+=abs(delta)*price
        diagnostics[s,5 if passive else 6]+=1
        targets[c]=positions[c]
'''
 assert source.count('    before=orders\n')==1
 source=source.replace('    before=orders\n',insertion+'    before=orders\n',1)
 source=source.replace('      cash-=diff*price+fee;', '      diagnostics[s,9]+=-diff*price/(1-commission[s,1])*commission[s,1]\n      cash-=diff*price+fee;',1)
 source=source.replace('       cash-=diff*price+fee;', '       diagnostics[s,9]+=diff*price/(1+commission[s,1])*commission[s,1]\n       cash-=diff*price+fee;',1)
 needle='    if is_entry:\n     if month>0'
 drift='''    if is_entry and not terminal:
     execution_value=cash+receivable
     for c in range(codes):
      price=opening[t,c] if fill_modes[s] else closing[t,c]
      execution_value+=positions[c]*price
     deviation=0.
     desired_cash=1.
     for k in range(kmax):
      if ids[s,month,k]>=0:desired_cash-=weights[s,month,k]
     for c in range(codes):
      desired=0.
      for k in range(kmax):
       if ids[s,month,k]==c:desired=weights[s,month,k]
      price=opening[t,c] if fill_modes[s] else closing[t,c]
      gap=abs(positions[c]*price/execution_value-desired)
      diagnostics[s,7]=max(diagnostics[s,7],gap)
      deviation+=gap
     diagnostics[s,8]+=(deviation+abs((cash+receivable)/execution_value-desired_cash))/2
'''
 assert needle in source
 source=source.replace(needle,drift+needle,1)
 source=source.replace(' return nav,fees_out,amount_out,orders_out,rebals_out',' return nav,fees_out,amount_out,orders_out,rebals_out,diagnostics,skipped_actions',1)
 p=OUT/'audit_engine.py'
 if not p.exists() or p.read_text(encoding='utf-8')!=source:p.write_text(source,encoding='utf-8')
 sys.path.insert(0,str(OUT))
 from audit_engine import simulate_audit
 return simulate_audit

def spec(capital=10000,threshold=0,cost='standard',mode=0,name=None):
 return dict(capital=capital,threshold=threshold,cost=cost,filter_mode=mode,name=name or f'band_{threshold}')

def main():
 inputs=register();simulate=engine();base,_,px,codes=context()
 names=json.loads((MODULES/'specifications.json').read_text());i=next(i for i,s in enumerate(names) if s['name']=='A_dual_tilt')
 plans=np.load(MODULES/'plans.npz');ids0=plans['ids'][i];w0=plans['weights'][i]
 dates,mark,opening,closing,split,rounding,div,pay,rf,market=market_arrays(codes)
 rows=[];navs={};actions=[]
 def execute(specs,label='full',start=0,stop=None,random_seed=None,probability=0.,save_nav=False):
  # A group has one capital and one cost; quote/min-fee scaling exactly reproduces a larger cash account with unchanged 100-share lots.
  n=len(specs);capital=specs[0]['capital'];scale=capital/10000.;cost=specs[0]['cost']
  assert all(s['capital']==capital and s['cost']==cost for s in specs)
  params=arrays_for([{'name':cost if cost not in ['standard','zero_cost','no_minimum'] else 'original'}]*n,base,dates)
  entries,ends,modes,commission,minimum=params
  if cost=='no_minimum':minimum[:]=0
  if cost=='zero_cost':minimum[:]=0;commission[:]=0
  minimum/=scale
  if stop is not None:ends[:]=entries[:,stop]
  offset=int(entries[0,start]);entries=entries[:,start:]-offset;ends-=offset
  active_months=int(np.sum(entries[0]<ends[0]))
  subpay=pay[offset:].copy();subpay[subpay>=0]-=offset
  m=len(base)-start
  bands=np.array([[s['threshold']/scale]*m for s in specs])
  modes_filter=np.array([s['filter_mode'] for s in specs],dtype=np.int32)
  draws=(np.random.default_rng(random_seed).random((n,m,len(codes)),dtype=np.float32) if random_seed is not None else np.ones((n,m,len(codes)),dtype=np.float32))
  result=simulate(np.ascontiguousarray(np.repeat(ids0[None,start:],n,axis=0)),np.ascontiguousarray(np.repeat(w0[None,start:],n,axis=0)),
   entries,ends,modes,commission,minimum,mark[offset:]/scale,opening[offset:]/scale,closing[offset:]/scale,split[offset:],rounding[offset:],div[offset:]/scale,subpay,
   bands,modes_filter,draws,np.full(n,probability))
  metrics=risk_metrics(*result[:5],dates[offset:],ends,rf[offset:],market[offset:])
  collected=[]
  for s,definition in enumerate(specs):
   row=metrics.iloc[s].to_dict();row.update(definition);row['test']=label
   for col in ['fees','final']:row[col]*=scale
   diag=result[5][s]
   row.update(skips=int(diag[0]),eligible=int(diag[1]),skip_buys=int(diag[2]),skip_sells=int(diag[3]),skipped_notional=diag[4]*scale,passive_skips=int(diag[5]),weight_change_skips=int(diag[6]),max_single_weight_gap=diag[7],mean_allocation_deviation=diag[8]/active_months,slippage=diag[9]*scale)
   row['gross_price_dividend_pnl']=row['final']-capital+row['fees']+row['slippage']
   collected.append(row)
   if save_nav:navs[f'{capital}_{cost}_{label}_{definition["name"]}']=pd.Series(result[0][s,:ends[s]+1]*scale,index=dates[offset:offset+ends[s]+1])
   if capital==10000 and cost=='standard' and label=='full':
    for j,c in np.argwhere(result[6][s]!=0):
     shares=int(result[6][s,j,c]);code=codes[c];b=base.iloc[j]
     previous=dict(zip(ids0[j-1],w0[j-1])) if j>0 else {}
     current=dict(zip(ids0[j],w0[j]))
     notional=shares*closing[dates.get_loc(b.entry),c]
     future=float(px.at[b.exit,code]/px.at[b.entry,code]-1)
     actions.append(dict(name=definition['name'],signal=b.signal,entry=b.entry,exit=b.exit,code=code,side='buy' if shares>0 else 'sell',signed_shares=shares,signed_notional=notional,passive=abs(previous.get(c,-1)-current[c])<1e-10,next_month_total_return=future,skip_pnl_proxy=-notional*future))
  return pd.DataFrame(collected),result[0]
 # Complete full-period grid, including cost-ablation controls.
 for capital in CAPITALS:
  for cost in COSTS:
   specs=[spec(capital,t,cost) for t in THRESHOLDS]
   specs.extend([spec(capital,500,cost,1,'passive_500'),spec(capital,500,cost,2,'weight_change_500')])
   z,paths=execute(specs,save_nav=True);rows.extend(z.to_dict('records'))
   if capital==10000 and cost=='standard':
    old=pd.read_parquet(MODULES/'daily_nav.parquet').A_dual_tilt.loc[:'2026-11-02']
    assert np.allclose(paths[0,:len(old)],old,atol=1e-7)
    prior=pd.read_csv(ROOT/'research/results/research_etf_four_objectives_results/metrics.csv').query("cost=='standard' and test=='full' and rule=='band_1pct'").iloc[0]
    assert np.isclose(z[z.name.eq('band_500')].iloc[0].final,prior.final)
   print('GRID',capital,cost,flush=True)
 # Yearly resets, near-period resets and rolling starts: not independent validations.
 tests=[]
 for j,r in enumerate(base.itertuples()):
  if r.entry.month==1:tests.append((str(r.entry.year),j,j+12 if j+12<len(base) else None))
 for years in [5,3,1]:
  j=int(np.flatnonzero(base.entry.ge(pd.Timestamp('2026-11-02')-pd.DateOffset(years=years)).to_numpy())[0]);tests.append((f'recent_{years}y',j,None))
 for capital in [10000,100000]:
  for cost in ['standard','combined']:
   for label,start,stop in tests:
    specs=[spec(capital,t,cost) for t in [0,500]]+[spec(capital,500,cost,1,'passive_500')]
    z,_=execute(specs,label,start,stop);rows.extend(z.to_dict('records'))
 for cost in ['standard','combined']:
  for j in range(len(base)-12):
   specs=[spec(10000,t,cost) for t in [0,250,375,500,625,750]]
   z,_=execute(specs,f'rolling_{base.entry.iloc[j]:%Y-%m}',j,j+12);rows.extend(z.to_dict('records'))
  print('RESETS',cost,flush=True)
 metrics=pd.DataFrame(rows);metrics.to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig')
 pd.DataFrame(navs).to_parquet(OUT/'full_period_nav.parquet')
 pd.DataFrame(actions).to_csv(OUT/'suppressed_actions.csv',index=False,encoding='utf-8-sig')
 # Exact accounting attribution in actual currency; no double counting of saved fees.
 comparison=[]
 for keys,g in metrics.groupby(['capital','cost','test'],sort=False):
  b=g[g.name.eq('band_0')].iloc[0]
  for r in g.itertuples():
   if r.name=='band_0':continue
   row=dict(capital=keys[0],cost=keys[1],test=keys[2],name=r.name,net_pnl_delta=r.final-b.final,commission_saved=b.fees-r.fees,slippage_saved=b.slippage-r.slippage,other_pnl_delta=r.gross_price_dividend_pnl-b.gross_price_dividend_pnl)
   assert np.isclose(row['net_pnl_delta'],row['commission_saved']+row['slippage_saved']+row['other_pnl_delta'],atol=1e-6)
   comparison.append(row)
 pd.DataFrame(comparison).to_csv(OUT/'pnl_attribution.csv',index=False,encoding='utf-8-sig')
 random_rows=[]
 for ci,cost in enumerate(['standard','combined']):
  candidate=metrics.query("capital==10000 and test=='full' and name=='band_500'");candidate=candidate[candidate.cost.eq(cost)].iloc[0]
  probability=candidate.skips/candidate.eligible
  specs=[spec(10000,0,cost,name=f'random_{j}') for j in range(N_RANDOM)]
  z,_=execute(specs,random_seed=2026111217+ci,probability=probability)
  z['skip_probability']=probability;z['seed']=2026111217+ci;random_rows.append(z)
  print('RANDOM',cost,'p',probability,flush=True)
 pd.concat(random_rows,ignore_index=True).to_csv(OUT/'random_controls.csv',index=False,encoding='utf-8-sig')
 checks=dict(original_full_nav_parity=True,prior_500_filter_parity=True,pnl_attribution_exact=True,live_hashes_unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in inputs.items()),rows=len(metrics),random_paths=N_RANDOM*2)
 assert checks['live_hashes_unchanged']
 (OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
 print('DONE',checks,flush=True)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
