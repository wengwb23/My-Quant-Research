"""Independent daily-ledger parity and execution arithmetic checks."""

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

import json
import numpy as np
import pandas as pd
from research_etf_frozen_validation import OUT,market_arrays,arrays_for
from etf_validation_engine import simulate


def main():
 q=OUT/'independent_reference_check'
 codes=json.loads((OUT/'codes.json').read_text())
 names=json.loads((q/'strategy_names.json').read_text())
 months=pd.read_parquet(OUT/'months.parquet')
 h=pd.read_parquet(q/'holdings.parquet')
 ids=np.full((len(names),len(months),5),-1,dtype=np.int32);weights=np.zeros(ids.shape)
 for s,name in enumerate(names):
  for j,date in enumerate(months.entry):
   g=h[h.rule.eq(name)&h.entry.eq(date)]
   ids[s,j,:len(g)]=[codes.index(c) for c in g.code]
   weights[s,j,:len(g)]=g.weight
 dates,close,opening,closing,split,rounding,dv,pay,rf,market=market_arrays(codes)
 params=arrays_for([dict(name=n) for n in names],months,dates)
 nav,fees,amount,orders,rebals=simulate(ids,weights,*params,close,opening,closing,split,rounding,dv,pay)
 reference=pd.read_parquet(q/'accounts_continuous_10000/daily_nav.parquet')
 summary=pd.read_parquet(q/'accounts_continuous_10000/summary.parquet').set_index('rule')
 for s,name in enumerate(names):
  r=reference[reference.rule.eq(name)].set_index('date').value.sort_index()
  delta=nav[s,:len(r)]-r.to_numpy()
  print(name,'maximum absolute NAV difference',abs(delta).max(),flush=True)
  assert np.allclose(delta,0,atol=1e-7),name
  assert np.isclose(fees[s],summary.at[name,'fees'])
  assert orders[s]==summary.at[name,'orders']
 assert np.isclose(summary.at['original','final'],31458.3)
 i=np.array([[[0]]],dtype=np.int32);w=np.ones((1,1,1))
 entries=np.array([[0]],dtype=np.int32);ends=np.array([1],dtype=np.int32)
 marks=np.array([[11.],[9.]]);op=np.array([[10.],[12.]])
 split=np.ones((2,1));rounding=np.zeros((2,1),dtype=np.int32)
 div=np.zeros((2,1));pay=np.full((2,1),-1,dtype=np.int32)
 v,*_=simulate(i,w,entries,ends,np.array([1],dtype=np.int32),np.array([[.0005,0.]]),np.array([5.]),
               marks,op,marks,split,rounding,div,pay)
 assert np.allclose(v[0],[10895.,11789.6])
 (OUT/'independent_engine_check.json').write_text(json.dumps(dict(paths=10,daily_nav_match=True,
                  fees_and_orders_match=True,opening_arithmetic_check=True),indent=2))
 print('PASS: all daily reference NAVs; baseline final unchanged; opening execution arithmetic.',flush=True)


if __name__=='__main__':main()
