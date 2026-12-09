"""Participation/leader decay and chronological forecasts; frozen selection retained."""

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
from research_etf_passive_filter import setup as passive_setup
from etf_validation_engine import risk_metrics

ROOT=PROJECT_ROOT;OUT=ROOT/'research/results/research_etf_weak_transitions_results'
RULES=['passive500','contract5_half','contract5_cash','leader_contract5_half','sync_contract5_half','no_repair5_half','contract10_half','ridge_base_half','ridge_extended_half']
BASE=['breadth20','market20','market60']
EXTRA=['breadth_change5','short_minus_long5','old_leader_return5','corr_change20']

def register():
 OUT.mkdir(exist_ok=True)
 files=[MODULES/'plans.npz',source_path('etf_strategy_weights.py'),source_path('etf_frozen_tracking.py'),source_path('etf_validation_engine.py')]
 protocol=dict(registered_at=datetime.now().astimezone().isoformat(),live_changes=False,
  features='All breadth changes use current signal-date industry representatives and fixed denominator, never subtract breadth calculated on different baskets. B5/10, B20, change in B20 over5/10 sessions; prior nonoverlap20-return top5 leader recent5-return; correlation20 minus previous nonoverlap20.',
  flags='Contraction: Bshort<B20 and B20 lower than 5/10 sessions earlier. Repair: both signs reversed. Leader contraction: contraction5 and prior leaders mean5-return<0. Synchronized contraction: contraction5 and correlation20 has risen.',
  rules='Original high branch untouched; respective flags scale original low weights .5. Only contraction5 also has cash variant. no_repair5_half scales .5 unless repair5 flag. 10-day is fixed sensitivity, not optimized.',
  ridge='Low-state monthly lowvol-target gross return. Baseline predictors B20,Rmarket20,Rmarket60; expanded adds four participation/leader/correlation features. Training feature means/std only; mean squared error plus coefficient squared penalty1; intercept unpenalized. Need24 previously observed low-state outcomes. Train only rows exit<=current signal, purge still-unavailable monthly outcome. Negative predicted gross return scales low weights .5. Initial unavailable predictions leave original weight unchanged.',
  samples='ETF 2020-2026; independent historical 9-sector PRICE-index diagnostics 2010-2016, no invented ETF execution before launch. Distinct universes/eras, no pooling. No pre-2009 reconstructed observations.',
  limitations='All history has been examined in related research. Expanding-time replay is not genuinely unseen OOS. Index prices exclude dividends; broad sectors differ from modern ETF themes; no net strategy claim for index diagnostic.',
  costs='Retained passive500 common execution; initial10000, commission .0005 min5, ETF tax0, lots100. Combined fees2 min10, extra1session delay/open, adverse15bp each side. Cash0.',
  accounts='Full, annual resets, near5/3/1 and70 rolling one-year starts; standard and combined. No parameter selected by maximum backtest.',
  inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
 p=OUT/'protocol.json'
 if p.exists():assert json.loads(p.read_text(encoding='utf-8'))['inputs']==protocol['inputs']
 else:p.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 return protocol

def features(px,industries,market,signal):
 h=px.loc[:signal];p=h[industries];r20=p.iloc[-1]/p.iloc[-21]-1;prior20=p.iloc[-21]/p.iloc[-41]-1
 logret=np.log(p).diff();c=logret.iloc[-20:].corr().to_numpy();old=logret.iloc[-40:-20].corr().to_numpy();upper=np.triu_indices(len(industries),1)
 leaders=prior20.rename('r').reset_index().sort_values(['r',prior20.index.name or 'index'],ascending=[False,True]).iloc[:5,0].tolist()
 out=dict(breadth20=float(r20.gt(0).mean()),market20=float(h.iloc[-1][market]/h.iloc[-21][market]-1),market60=float(h.iloc[-1][market]/h.iloc[-61][market]-1),corr_change20=float(np.mean(c[upper]-old[upper])))
 for short in [5,10]:
  recent=p.iloc[-1]/p.iloc[-short-1]-1;past20=p.iloc[-short-1]/p.iloc[-short-21]-1
  width=float(recent.gt(0).mean());delta=out['breadth20']-float(past20.gt(0).mean())
  out.update({f'breadth{short}':width,f'breadth_change{short}':delta,f'short_minus_long{short}':width-out['breadth20']})
  out[f'contract{short}']=width<out['breadth20'] and delta<0
  out[f'repair{short}']=width>out['breadth20'] and delta>0
  if short==5:out['old_leader_return5']=float(recent[leaders].mean());out['old_leader_up5']=float(recent[leaders].gt(0).mean())
 out['leader_contract5']=out['contract5'] and out['old_leader_return5']<0
 out['sync_contract5']=out['contract5'] and out['corr_change20']>0
 assert all(np.isfinite(out[x]) for x in BASE+EXTRA)
 return out

def panels():
 base,groups,px,codes=context();rows=[]
 for r,g in zip(base.itertuples(),groups):
  f=features(px,g.index.tolist(),'510300.SH',r.signal);assert np.isclose(f['breadth20'],r.breadth)
  low=g.sort_values(['vol20','code']).head(5).index
  forward=px.loc[r.exit,g.index]/px.loc[r.entry,g.index]-1
  rows.append(dict(sample='ETF_2020_2026',signal=r.signal,entry=r.entry,exit=r.exit,low=r.breadth<.7,industries=len(g),
   forward_lowvol=float(forward[low].mean()),forward_breadth=float(forward.gt(0).mean()),**f))
 recent=pd.DataFrame(rows)
 # Old index sample is diagnostic only, official-price observations from cached data.
 sectors=['000928.SH','399929.SZ','399930.SZ','000932.SH','000933.SH','000934.SH','000935.SH','399936.SZ','399937.SZ']
 frames=[]
 for code in sectors+['000300.SH']:
  for p in sorted((ROOT/'data/industry/extension_index').glob(f'{code}_*.parquet')):
   a=pd.read_parquet(p)
   if len(a):frames.append(a[['trade_date','ts_code','close']])
 raw=pd.concat(frames,ignore_index=True);raw['date']=pd.to_datetime(raw.trade_date);raw['close']=pd.to_numeric(raw.close)
 assert not raw.duplicated(['date','ts_code']).any()
 oldpx=raw.pivot(index='date',columns='ts_code',values='close').sort_index()
 oldbase=pd.read_parquet(ROOT/'research/results/research_etf_extended_history_results/early_proxy_monthly.parquet').query("entry >= '2010-01-01'")
 oldrows=[]
 for r in oldbase.itertuples():
  f=features(oldpx,sectors,'000300.SH',r.signal);assert np.isclose(f['breadth20'],r.breadth)
  forward=oldpx.loc[r.exit,sectors]/oldpx.loc[r.entry,sectors]-1
  oldrows.append(dict(sample='INDEX_2010_2016',signal=r.signal,entry=r.entry,exit=r.exit,low=r.breadth<.7,industries=9,
   forward_lowvol=r.lowvol,forward_breadth=float(forward.gt(0).mean()),**f))
 panel=pd.concat([pd.DataFrame(oldrows),recent],ignore_index=True)
 panel['phase']=np.where(panel.market20.lt(0),np.where(panel.market60.ge(0),'down20_up60','down20_down60'),np.where(panel.market60.ge(0),'up20_up60','up20_down60'))
 panel.to_parquet(OUT/'feature_panel.parquet',index=False)
 return base,recent,codes

def forecasts(recent,save=True):
 outputs=[]
 for j,row in recent.iterrows():
  if not row.low:continue
  train=recent[recent.low & recent.exit.le(row.signal)]
  if len(train)<24:continue
  assert train.exit.max()<=row.signal
  for name,cols in [('base',BASE),('extended',BASE+EXTRA)]:
   x=train[cols].to_numpy();mean=x.mean(axis=0);std=x.std(axis=0);std=np.where(std>1e-12,std,1.)
   z=(x-mean)/std;y=train.forward_lowvol.to_numpy();intercept=y.mean()
   beta=np.linalg.solve(z.T@z+len(z)*np.eye(len(cols)),z.T@(y-intercept))
   pred=float(intercept+((row[cols].to_numpy(dtype=float)-mean)/std)@beta)
   outputs.append(dict(entry=row.entry,signal=row.signal,exit=row.exit,j=j,model=name,n_train=len(train),last_train_exit=train.exit.max(),forecast=pred,training_mean=intercept,realized=row.forward_lowvol))
 result=pd.DataFrame(outputs)
 if save:result.to_csv(OUT/'chronological_forecasts.csv',index=False,encoding='utf-8-sig')
 return result

def accounts(base,recent,codes,predictions):
 _,simulate=passive_setup();specs=json.loads((MODULES/'specifications.json').read_text());k=next(k for k,s in enumerate(specs) if s['name']=='A_dual_tilt')
 plan=np.load(MODULES/'plans.npz');ids=np.repeat(plan['ids'][k:k+1],len(RULES),axis=0);weights=np.repeat(plan['weights'][k:k+1],len(RULES),axis=0)
 pred=predictions.pivot(index='j',columns='model',values='forecast');exposure=[]
 for j,row in recent.iterrows():
  for s,name in enumerate(RULES):
   cut=False
   if name.startswith('contract5'):cut=bool(row.contract5)
   elif name.startswith('leader_contract5'):cut=bool(row.leader_contract5)
   elif name.startswith('sync_contract5'):cut=bool(row.sync_contract5)
   elif name.startswith('no_repair5'):cut=not bool(row.repair5)
   elif name.startswith('contract10'):cut=bool(row.contract10)
   elif name.startswith('rollover_'):cut=row.market20<0 and row.market60>=0
   elif name.startswith('ridge_'):
    model='extended' if 'extended' in name else 'base';cut=j in pred.index and pred.at[j,model]<0
   q=(0. if name.endswith('cash') else .5) if row.low and cut else 1.
   weights[s,j]*=q;exposure.append(dict(entry=row.entry,rule=name,equity_weight=q))
 pd.DataFrame(exposure).to_csv(OUT/'exposure.csv',index=False,encoding='utf-8-sig')
 high=~recent.low.to_numpy();assert np.allclose(weights[:,high],np.repeat(weights[:1,high],len(RULES),axis=0))
 dates,mark,opening,closing,split,rounding,div,pay,rf,market=market_arrays(codes)
 tests=[('full',0,None)]
 for j,r in enumerate(base.itertuples()):
  if r.entry.month==1:tests.append((str(r.entry.year),j,j+12 if j+12<len(base) else None))
 for years in [5,3,1]:
  j=int(np.flatnonzero(base.entry.ge(pd.Timestamp('2026-11-02')-pd.DateOffset(years=years)).to_numpy())[0]);tests.append((f'recent_{years}y',j,None))
 for j in range(len(base)-12):tests.append((f'rolling_{base.entry.iloc[j]:%Y-%m}',j,j+12))
 rows=[];navs={}
 for cost in ['standard','combined']:
  en0,end0,modes,fees,minimum=arrays_for([{'name':'original' if cost=='standard' else 'combined'}]*len(RULES),base,dates)
  for test,j,stop in tests:
   entries=en0[:,j:].copy();ends=end0.copy()
   if stop is not None:ends[:]=en0[:,stop]
   offset=int(entries[0,0]);entries-=offset;ends-=offset
   subpay=pay[offset:].copy();subpay[subpay>=0]-=offset
   result=simulate(np.ascontiguousarray(ids[:,j:]),np.ascontiguousarray(weights[:,j:]),entries,ends,modes,fees,minimum,
    mark[offset:],opening[offset:],closing[offset:],split[offset:],rounding[offset:],div[offset:],subpay,
    np.full((len(RULES),len(base)-j),500.),np.ones(len(RULES),dtype=np.int32),np.ones((len(RULES),len(base)-j,len(codes)),dtype=np.float32),np.zeros(len(RULES)))
   metrics=risk_metrics(*result[:5],dates[offset:],ends,rf[offset:],market[offset:])
   for s,name in enumerate(RULES):
    d=metrics.iloc[s].to_dict();d.update(rule=name,cost=cost,test=test);rows.append(d)
    if test=='full':navs[f'{cost}_{name}']=pd.Series(result[0][s,:ends[s]+1],index=dates[offset:offset+ends[s]+1])
  print('ACCOUNTS',cost,flush=True)
 metrics=pd.DataFrame(rows);metrics.to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig');pd.DataFrame(navs).to_parquet(OUT/'daily_nav.parquet')
 prior=pd.read_parquet(ROOT/'research/results/research_etf_weak_market_response_results/daily_nav.parquet').standard_passive500.dropna()
 assert np.allclose(navs['standard_passive500'],prior,atol=1e-7)
 return metrics

def main():
 protocol=register();base,recent,codes=panels();pred=forecasts(recent);metrics=accounts(base,recent,codes,pred)
 checks=dict(baseline_nav_parity=True,high_branch_unchanged=True,same_basket_breadth=True,
  all_forecasts_use_available_outcomes=bool(pd.to_datetime(pred.last_train_exit).le(pd.to_datetime(pred.signal)).all()),
  live_files_unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in protocol['inputs'].items()),account_rows=len(metrics))
 assert checks['live_files_unchanged'];(OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
 print(metrics.query("cost=='standard' and test=='full'")[['rule','net_return','sharpe','max_drawdown','fees']].round(5).to_string(index=False),flush=True)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
