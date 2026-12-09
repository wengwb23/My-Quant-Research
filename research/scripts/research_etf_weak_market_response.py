"""Separate breadth, market direction and defensive exposure; keep passive500 fixed."""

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
from research_etf_frozen_validation import context,market_arrays,arrays_for
from research_etf_module_mechanisms import OUT as MODULES
from research_etf_passive_filter import setup as passive_setup
from etf_validation_engine import risk_metrics

ROOT=PROJECT_ROOT
OUT=ROOT/'research/results/research_etf_weak_market_response_results'
RULES=['passive500','all_low_half','all_low_cash','down20_half','down20_cash','down20_60_half','down20_60_cash','minority_down20_half','minority_down20_cash']

def main():
 OUT.mkdir(exist_ok=True)
 protocol=dict(registered_at=datetime.now().astimezone().isoformat(),live_changes=False,
  primary='Keep passive-only 500-CNY filter as common execution candidate. Separate low breadth from market decline; test reduction of exposure, not new security ranking.',
  definitions=dict(low='Original B<.7, high branch unchanged.',down20='Low AND market past20 simple cumulative return<0.',down20_60='Low AND market past20<0 AND past60<0.',minority_down20='B<.5 AND market past20<0; .5 means fewer than half eligible industries rose, not selected by return maximization.'),
  risk_sizes='For each condition compare original low positions scaled .5 or 0. These are risk-budget scenarios, not mathematically optimal weights.',
  market_states='High B; otherwise four sign combinations of market R20/R60. Zero treated as nonnegative. Lookbacks20/60 represent roughly month/quarter conventions, not first-principles derived optimal horizons.',
  assets='518880 gold ETF and 511010 government-bond ETF adjusted-price next-month observations only; not executed net portfolios, no automatic safe-haven assumption. Money ETF excluded because price alone can miss income distributions.',
  accounts='10000 initial, annual independent resets, recent5/3/1 and 70 rolling one-year starts; standard and combined cost. Exact prior passive500 full-path parity.',
  costs='Standard .0005 min5, ETF tax0, 100-share buys, idle cash zero return. Combined .001 min10, extra trading day delay/open, adverse15bp buy/sell. Passive filter never blocks changed target weights or complete exits.',
  scope='Original historical representatives, 70-code union, 2020-01 to 2026-11-02. Exploratory after weak-year diagnosis, not new OOS. No live change or threshold selection.',
  inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [MODULES/'plans.npz',source_path('etf_strategy_weights.py'),source_path('etf_frozen_tracking.py'),source_path('etf_validation_engine.py')]})
 p=OUT/'protocol.json'
 if p.exists():assert json.loads(p.read_text(encoding='utf-8'))['inputs']==protocol['inputs']
 else:p.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 _,simulate=passive_setup();base,groups,px,codes=context()
 specs=json.loads((MODULES/'specifications.json').read_text());k=next(k for k,s in enumerate(specs) if s['name']=='A_dual_tilt')
 plan=np.load(MODULES/'plans.npz');ids=np.repeat(plan['ids'][k:k+1],len(RULES),axis=0);weights=np.repeat(plan['weights'][k:k+1],len(RULES),axis=0)
 monthly=[]
 for j,row in enumerate(base.itertuples()):
  t=px.index.get_loc(row.signal);r20=float(px.iloc[t]['510300.SH']/px.iloc[t-20]['510300.SH']-1);r60=float(px.iloc[t]['510300.SH']/px.iloc[t-60]['510300.SH']-1)
  low=row.breadth<.7
  state=('high_breadth' if not low else 'low_'+('up20' if r20>=0 else 'down20')+'_'+('up60' if r60>=0 else 'down60'))
  selected=[codes[c] for c in ids[0,j] if c>=0]
  futures=(px.loc[row.exit,selected]/px.loc[row.entry,selected]-1).to_numpy();gross=float(weights[0,j,:len(selected)]@futures)
  record=dict(entry=row.entry,signal=row.signal,exit=row.exit,breadth=row.breadth,market20=r20,market60=r60,state=state,low=low,original_gross=gross,
    market_next=float(px.at[row.exit,'510300.SH']/px.at[row.entry,'510300.SH']-1))
  for label,code in [('gold','518880.SH'),('govbond','511010.SH')]:
   a=px.at[row.entry,code];b=px.at[row.exit,code];record[label+'_next']=float(b/a-1) if np.isfinite(a) and np.isfinite(b) else np.nan
  for s,name in enumerate(RULES):
   condition=False
   if name.startswith('all_low'):condition=low
   elif name.startswith('down20_60'):condition=low and r20<0 and r60<0
   elif name.startswith('down20_'):condition=low and r20<0
   elif name.startswith('minority_'):condition=row.breadth<.5 and r20<0
   q=(.5 if name.endswith('_half') else 0.) if condition else 1.
   weights[s,j]*=q;record[name+'_equity_weight']=q
  monthly.append(record)
 high=base.breadth.ge(.7).to_numpy()
 assert np.allclose(weights[:,high],np.repeat(weights[0:1,high],len(RULES),axis=0))
 pd.DataFrame(monthly).to_parquet(OUT/'monthly_states.parquet',index=False)
 np.savez_compressed(OUT/'plans.npz',ids=ids,weights=weights)
 dates,mark,opening,closing,split,rounding,div,pay,rf,market=market_arrays(codes)
 tests=[('full',0,None)]
 for j,row in enumerate(base.itertuples()):
  if row.entry.month==1:tests.append((str(row.entry.year),j,j+12 if j+12<len(base) else None))
 for years in [5,3,1]:
  j=int(np.flatnonzero(base.entry.ge(pd.Timestamp('2026-11-02')-pd.DateOffset(years=years)).to_numpy())[0]);tests.append((f'recent_{years}y',j,None))
 for j in range(len(base)-12):tests.append((f'rolling_{base.entry.iloc[j]:%Y-%m}',j,j+12))
 rows=[];navs={};checks={}
 for cost in ['standard','combined']:
  entries0,ends0,modes,commission,minimum=arrays_for([{'name':'original' if cost=='standard' else 'combined'}]*len(RULES),base,dates)
  for test,j,stop in tests:
   entries=entries0[:,j:].copy();ends=ends0.copy()
   if stop is not None:ends[:]=entries0[:,stop]
   offset=int(entries[0,0]);entries-=offset;ends-=offset
   subpay=pay[offset:].copy();subpay[subpay>=0]-=offset
   result=simulate(np.ascontiguousarray(ids[:,j:]),np.ascontiguousarray(weights[:,j:]),entries,ends,modes,commission,minimum,
    mark[offset:],opening[offset:],closing[offset:],split[offset:],rounding[offset:],div[offset:],subpay,np.full((len(RULES),len(base)-j),500.),np.ones(len(RULES),dtype=np.int32),np.ones((len(RULES),len(base)-j,len(codes)),dtype=np.float32),np.zeros(len(RULES)))
   metrics=risk_metrics(*result[:5],dates[offset:],ends,rf[offset:],market[offset:])
   for s,name in enumerate(RULES):
    d=metrics.iloc[s].to_dict();d.update(rule=name,cost=cost,test=test)
    r=result[0][s,1:ends[s]+1]/result[0][s,:ends[s]]-1;d.update(worst_day=float(r.min()),tail_mean_95=float(r[r<=np.quantile(r,.05)].mean()))
    rows.append(d)
    if test=='full':navs[f'{cost}_{name}']=pd.Series(result[0][s,:ends[s]+1],index=dates[offset:offset+ends[s]+1])
   if test=='full' and cost=='standard':
    prior=pd.read_parquet(ROOT/'research/results/research_etf_passive_filter_results/full_nav.parquet')['10000_standard_passive_500'].dropna()
    assert np.allclose(result[0][0,:len(prior)],prior,atol=1e-7);checks['passive500_daily_nav_parity']=True
  print('FINISHED',cost,flush=True)
 metrics=pd.DataFrame(rows);metrics.to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig');pd.DataFrame(navs).to_parquet(OUT/'daily_nav.parquet')
 checks.update(high_breadth_targets_unchanged=True,rows=len(metrics),live_files_unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in protocol['inputs'].items()))
 assert checks['live_files_unchanged'];(OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
 print(metrics.query("cost=='standard' and test=='full'")[['rule','net_return','sharpe','beta','max_drawdown','fees']].round(5).to_string(index=False),flush=True)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
