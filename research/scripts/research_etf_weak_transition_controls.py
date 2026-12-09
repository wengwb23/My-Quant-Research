"""Supplementary controls after observing the exploratory participation results."""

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

from datetime import datetime
import json,sys
import numpy as np
import pandas as pd
from research_etf_weak_transitions import OUT,ROOT
from research_etf_frozen_validation import context,market_arrays,arrays_for
from research_etf_passive_filter import setup as passive_setup
from research_etf_module_mechanisms import OUT as MODULES
from etf_validation_engine import risk_metrics

def main():
 p=OUT/'supplement_protocol.json'
 protocol=dict(registered_at=datetime.now().astimezone().isoformat(),after_initial_results_seen=True,
  reason='no_repair5_half looked favorable; test matched exposure/timing, 10-day repair sensitivity and leave every year before interpreting it.',
  variants=['passive500','all_low_half','matched_equity','no_repair5_half','no_repair10_half'],
  matched_equity='Constant low-state equity weight equal to retrospective no_repair5 mean target; ex post diagnostic only, not deployable calibration.',
  leave_year='Each 2020-2026 holding-entry year fully cash for all variants; subsequent signals retain past data. This is a paired counterfactual, not a genuinely unseen holdout.',
  random=dict(draws=1000,seed=2026111221,rule='Permute exactly42 reduced-exposure months (or actual observed count) among58 low months; retain .5/1 distribution and high-state selections. Diagnostics condition on realized sample counts, not forecast p-values; beta and fees not exactly matched.'),
  extra='No best rule promoted. Expanded chronological prediction still has only33 low-state forecasts.')
 if not p.exists():p.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
 _,simulate=passive_setup();base,_,_,codes=context();f=pd.read_parquet(OUT/'feature_panel.parquet').query("sample=='ETF_2020_2026'").reset_index(drop=True)
 definitions=json.loads((MODULES/'specifications.json').read_text());s=next(i for i,d in enumerate(definitions) if d['name']=='A_dual_tilt')
 plan=np.load(MODULES/'plans.npz');ids0=plan['ids'][s];w0=plan['weights'][s]
 low=f.low.to_numpy();q5=np.where(low&~f.repair5,.5,1.);q10=np.where(low&~f.repair10,.5,1.)
 qconst=np.where(low,q5[low].mean(),1.);qhalf=np.where(low,.5,1.)
 names=protocol['variants'];qs=np.array([np.ones(len(f)),qhalf,qconst,q5,q10]);dates,mark,opening,closing,split,rounding,div,pay,rf,market=market_arrays(codes)
 rows=[]
 def execute(q,labels,cost,test):
  n=len(q);entries,ends,modes,commission,minimum=arrays_for([{'name':'original' if cost=='standard' else 'combined'}]*n,base,dates)
  offset=int(entries[0,0]);entries-=offset;ends-=offset
  subpay=pay[offset:].copy();subpay[subpay>=0]-=offset
  result=simulate(np.ascontiguousarray(np.repeat(ids0[None,:,:],n,axis=0)),np.ascontiguousarray(w0[None,:,:]*q[:,:,None]),entries,ends,modes,commission,minimum,
   mark[offset:],opening[offset:],closing[offset:],split[offset:],rounding[offset:],div[offset:],subpay,np.full((n,len(f)),500.),np.ones(n,dtype=np.int32),np.ones((n,len(f),len(codes)),dtype=np.float32),np.zeros(n))
  metrics=risk_metrics(*result[:5],dates[offset:],ends,rf[offset:],market[offset:])
  for col in ['recovery_trading_days','peak_to_recovery_trading_days','unrecovered_observation_days']:metrics[col]=pd.to_numeric(metrics[col],errors='coerce').astype(float)
  metrics['rule']=labels;metrics['cost']=cost;metrics['test']=test
  return metrics
 for cost in ['standard','combined']:
  rows.append(execute(qs,names,cost,'full'))
  for year in range(2020,2027):
   q=qs.copy();q[:,base.entry.dt.year.eq(year).to_numpy()]=0
   rows.append(execute(q,names,cost,f'omit_{year}'))
  print('CONTROLS',cost,flush=True)
 pd.concat(rows,ignore_index=True).to_csv(OUT/'supplement_metrics.csv',index=False,encoding='utf-8-sig')
 rng=np.random.default_rng(2026111221);reduced=int((q5[low]<1).sum());lowids=np.flatnonzero(low)
 random_q=np.ones((1000,len(f)))
 for k in range(1000):random_q[k,rng.choice(lowids,reduced,replace=False)]=.5
 random=[]
 for cost in ['standard','combined']:
  z=execute(random_q,[f'random_{k}' for k in range(1000)],cost,'random_full');random.append(z)
  print('RANDOM',cost,flush=True)
 pd.concat(random,ignore_index=True).to_csv(OUT/'random_exposure_metrics.csv',index=False,encoding='utf-8-sig')
 (OUT/'matched_exposure.json').write_text(json.dumps(dict(mean_low_equity=float(q5[low].mean()),low_months=int(low.sum()),reduced_months=reduced,full_months=int((q5[low]==1).sum())),indent=2),encoding='utf-8')

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
