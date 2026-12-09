"""Low breadth: distinguish risk reduction from narrow leadership selection."""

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
import sys,json,hashlib
import numpy as np
import pandas as pd
from research_etf_frozen_validation import context,select,market_arrays,arrays_for,OUT as PRIOR
from etf_validation_engine import simulate,risk_metrics

OUT=PROJECT_ROOT/'research/results/research_etf_low_breadth_options_results'
NAMES=['original','cash','half_low','positive','persistent_positive','matched_low']

def register():
 OUT.mkdir(exist_ok=True)
 p=OUT/'protocol.json'
 note=dict(registered_at=datetime.now().astimezone().isoformat(),live_changes=False,history_end='2026-11-02',
  high_branch='Unchanged original 30/25/20/15/10 dual-window A',low_branch=dict(
   original='Original five low vol at .2 each',cash='No equities, cash earns zero',half_low='Original low vol with half target weights; diagnostic midpoint, not optimized',
   positive='Current 20d raw return>0 and A>0, rank current A, buy at most5, .2 per name, unused slots cash',
   persistent_positive='Same as positive plus prior nonoverlap20 A>0, .2 per name; no forced fill',
   matched_low='Same aggregate target equity weight as positive, original low vol five equally weighted'),
  evaluation='Full and independent January-to-next-January accounts 2020-2025; 2026 YTD; standard and combined fee/delay/slippage; paired low-month gross comparisons',
  statistics=dict(draws=5000,block=6,seed=2026111211),
  limitations='Exploratory rules suggested after observing weak years; not OOS. No grid or post-result replacement. Matched target exposure does not exactly match beta or actual integer-share exposure.',
  inputs={f:hashlib.sha256((PRIOR/f).read_bytes()).hexdigest() for f in ['deterministic_plans.npz','months.parquet','input_fingerprints.json']})
 if p.exists():assert json.loads(p.read_text(encoding='utf-8'))['inputs']==note['inputs']
 else:p.write_text(json.dumps(note,ensure_ascii=False,indent=2),encoding='utf-8')
 print('REGISTERED',flush=True)

def run():
 base,groups,px,codes=context();lookup={c:i for i,c in enumerate(codes)}
 original=np.load(PRIOR/'deterministic_plans.npz')
 ids=np.repeat(original['ids'][0:1,:,:5],len(NAMES),axis=0);weights=np.repeat(original['weights'][0:1,:,:5],len(NAMES),axis=0)
 labels=[]
 for j,row in enumerate(base.itertuples()):
  g=groups[j];_,_,_,a,p,low=select(g,px,row.signal,fixed_breadth=row.breadth)
  t=px.index.get_loc(row.signal);raw=(px.iloc[t]/px.iloc[t-20]-1).reindex(g.index).to_numpy()
  order=np.lexsort((np.array(g.index),g.vol20.to_numpy(),-a))
  positive=order[(raw[order]>0)&(a[order]>0)][:5]
  persistent=order[(raw[order]>0)&(a[order]>0)&(p[order]>0)][:5]
  future=(px.loc[row.exit,g.index]/px.loc[row.entry,g.index]-1).to_numpy()
  lowids=[lookup[c] for c in low[:5]]
  if row.breadth<.7:
   for k,name in enumerate(NAMES):
    if name=='original':continue
    ids[k,j]=-1;weights[k,j]=0
    if name=='cash':continue
    if name in ['positive','persistent_positive']:
     chosen=positive if name=='positive' else persistent
     ids[k,j,:len(chosen)]=[lookup[c] for c in g.index[chosen]];weights[k,j,:len(chosen)]=.2
    else:
     ids[k,j]=lowids;weights[k,j]=(.1 if name=='half_low' else len(positive)*.2/5)
  for k,name in enumerate(NAMES):
   selected=ids[k,j]>=0;chosen=[codes[c] for c in ids[k,j,selected]];w=weights[k,j,selected]
   gross=float(w@np.array([future[g.index.get_loc(c)] for c in chosen]))
   labels.append(dict(rule=name,entry=row.entry,exit=row.exit,signal=row.signal,breadth=row.breadth,high=row.breadth>=.7,
    gross=gross,equity_weight=float(w.sum()),positive_count=len(positive),persistent_count=len(persistent),
    market20=float(px.iloc[t]['510300.SH']/px.iloc[t-20]['510300.SH']-1)))
 high=base.breadth.to_numpy()>=.7
 assert np.array_equal(ids[:,high],np.repeat(original['ids'][0:1,high,:5],len(NAMES),axis=0))
 dates,close,opening,closing,split,rounding,dv,pay,rf,market=market_arrays(codes)
 rows=[];navs={}
 for cost in ['standard','combined']:
  for year in [0,*range(2020,2027)]:
   j=0 if year==0 else int(np.flatnonzero(base.entry.dt.year.eq(year))[0])
   params=arrays_for([{'name':'combined' if cost=='combined' else 'original'}]*len(NAMES),base.iloc[j:],dates)
   entries,ends,modes,fee,minimum=params
   if year and year<2026:
    nextj=int(np.flatnonzero(base.entry.dt.year.eq(year+1))[0]);ends[:]=dates.get_loc(base.entry.iloc[nextj])+(cost=='combined')
   offset=int(entries[0,0]);entries-=offset;ends-=offset
   subpay=pay[offset:].copy();subpay[subpay>=0]-=offset
   result=simulate(np.ascontiguousarray(ids[:,j:]),np.ascontiguousarray(weights[:,j:]),entries,ends,modes,fee,minimum,
    close[offset:],opening[offset:],closing[offset:],split[offset:],rounding[offset:],dv[offset:],subpay)
   metrics=risk_metrics(*result,dates[offset:],ends,rf[offset:],market[offset:])
   for k,name in enumerate(NAMES):
    z=metrics.iloc[k].to_dict();z.update(rule=name,cost=cost,year=year);rows.append(z)
    if year==0:navs[f'{cost}_{name}']=pd.Series(result[0][k,:ends[k]+1],index=dates[offset:offset+ends[k]+1])
   print('DONE',cost,year,flush=True)
 metrics=pd.DataFrame(rows);metrics.to_csv(OUT/'account_metrics.csv',index=False,encoding='utf-8-sig')
 nav=pd.DataFrame(navs);nav.to_parquet(OUT/'full_nav.parquet')
 ref=pd.read_parquet(PRIOR/'deterministic_nav.parquet').original.loc[:'2026-11-02']
 assert np.allclose(nav.standard_original.reindex(ref.index),ref,atol=1e-7)
 m=pd.DataFrame(labels);m.to_parquet(OUT/'monthly.parquet',index=False)
 np.savez_compressed(OUT/'plans.npz',ids=ids,weights=weights)
 print(metrics.query("year==0")[['rule','cost','net_return','sharpe','max_drawdown','fees']].round(4).to_string(index=False),flush=True)
 print(metrics.query("cost=='standard' and year in [2022,2023]").pivot(index='rule',columns='year',values='net_return').round(4).to_string(),flush=True)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8')
 if sys.argv[1]=='register':register()
 else:run()
