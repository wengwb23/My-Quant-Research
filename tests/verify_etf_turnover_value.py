"""Accounting and rule-boundary checks for the turnover research only."""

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
import numpy as np
import pandas as pd
from research_etf_turnover_value import OUT,ROOT,engine
from research_etf_frozen_validation import context,market_arrays,arrays_for
from research_etf_module_mechanisms import OUT as MODULES

def main():
 f=engine()
 ids=np.array([[[0],[0],[1]]],dtype=np.int32);w=np.array([[[.5],[.52],[.5]]])
 en=np.array([[0,1,2]],dtype=np.int32);end=np.array([3],dtype=np.int32);mode=np.zeros(1,dtype=np.int32)
 fees=np.array([[.0005,0.]]);minimum=np.array([5.]);prices=np.ones((4,2));rounding=np.zeros((4,2),dtype=np.int32);div=np.zeros_like(prices);pay=np.full((4,2),-1,dtype=np.int32)
 args=(ids,w,en,end,mode,fees,minimum,prices,prices,prices,np.ones_like(prices),rounding,div,pay,np.full((1,3),500.))
 all_adjustments=f(*args,np.array([0],dtype=np.int32),np.ones((1,3,2),dtype=np.float32),np.zeros(1))
 passive=f(*args,np.array([1],dtype=np.int32),np.ones((1,3,2),dtype=np.float32),np.zeros(1))
 assert all_adjustments[3][0]==4 and passive[3][0]==5
 assert all_adjustments[5][0,6]==1 and passive[5][0,0]==0
 assert all_adjustments[1][0]==20 and passive[1][0]==25
 # A 100-share difference at price 1 equals the 100-CNY threshold and must execute.
 boundary=f(*(args[:-1]+(np.full((1,3),100.),)),np.array([0],dtype=np.int32),np.ones((1,3,2),dtype=np.float32),np.zeros(1))
 assert boundary[3][0]==5
 # Independent capital check: change initial cash in original unscaled engine, instead of quote-unit scaling.
 source=(source_path('etf_validation_engine.py')).read_text(encoding='utf-8').replace('def simulate(','def simulate_capital_reference(',1).replace('cash=10000.;','cash=100000.;',1)
 p=OUT/'capital_reference_engine.py'
 if not p.exists() or p.read_text(encoding='utf-8')!=source:p.write_text(source,encoding='utf-8')
 sys.path.insert(0,str(OUT));from capital_reference_engine import simulate_capital_reference
 base,_,_,codes=context();a=market_arrays(codes);dates=a[0]
 definitions=json.loads((MODULES/'specifications.json').read_text());j=next(j for j,s in enumerate(definitions) if s['name']=='A_dual_tilt')
 plan=np.load(MODULES/'plans.npz');params=arrays_for([{'name':'original'}],base,dates)
 result=simulate_capital_reference(np.ascontiguousarray(plan['ids'][j:j+1]),np.ascontiguousarray(plan['weights'][j:j+1]),*params,*a[1:8])
 saved=pd.read_parquet(OUT/'full_period_nav.parquet')['100000_standard_full_band_0'].dropna()
 error=float(np.max(np.abs(result[0][0,:len(saved)]-saved.to_numpy())))
 assert error<1e-6
 checks=json.loads((OUT/'checks.json').read_text());checks.update(active_weight_change_not_filtered_by_passive_mode=True,new_entries_exits_terminal_preserved=True,threshold_equality_executes=True,capital_100000_unscaled_reference_max_error=error)
 (OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8');print(checks,flush=True)

if __name__=='__main__':main()
