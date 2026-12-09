"""Historical extension of the fixed below-10%, half-risk defense rule."""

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

import pandas as pd
import numpy as np
from research_etf_extended_history import ROOT, DATA, OUT as HISTORY

OUT=ROOT/'research/results/research_etf_gold_defense_history_results'
OUT.mkdir(exist_ok=True)
etf=pd.read_parquet(HISTORY/'monthly.parquet').query("status=='ok'").copy()
proxy=pd.read_parquet(HISTORY/'early_proxy_monthly.parquet')
p=pd.read_parquet(DATA/'research_ready.parquet',columns=['date','ts_code','adj_close'])
gold=p[p.ts_code.eq('518880.SH')].set_index('date').adj_close
allrows=[]
for label, frame in [('etf_early',etf[etf.entry.dt.year.lt(2020)]),('etf_recent',etf[etf.entry.dt.year.ge(2020)]),
                     ('index_full',proxy),('index_post_launch',proxy[proxy.signal.ge('2009-07-03')])]:
 x=frame[['entry','exit','breadth','lowvol','market']].copy()
 x['trigger']=x.breadth.lt(.10)
 x['gold']=gold.reindex(x.exit).to_numpy()/gold.reindex(x.entry).to_numpy()-1
 x['cash_delta']=np.where(x.trigger,-.5*x.lowvol,0)
 x['gold_delta']=np.where(x.trigger,.5*(x.gold-x.lowvol),0)
 x['sample']=label
 allrows.append(x)
 t=x[x.trigger]; z=t.dropna(subset=['gold'])
 print(label,'months',len(x),'triggers',len(t),'gold usable',len(z))
 print(t[['entry','breadth','lowvol','gold','market','cash_delta','gold_delta']].round(4).to_string(index=False))
 print('cash all triggers',t.cash_delta.mean(),'wins',t.cash_delta.gt(0).sum(),
       'gold paired',z.gold_delta.mean(),'cash paired',z.cash_delta.mean(),'gold > cash',z.gold.gt(0).sum())
 # Compare growth only within available matched observations; earlier ETF months have calendar gaps.
 for name, g in [('cash',x),('gold',x[x.entry.ge(gold.first_valid_index())].dropna(subset=['gold']))]:
  if g.empty:continue
  print(name,len(g),(1+g.lowvol).prod()-1,(1+g.lowvol+g[name+'_delta']).prod()-1)
pd.concat(allrows,ignore_index=True).to_parquet(OUT/'monthly.parquet',index=False)
print('gold history starts',gold.first_valid_index())
