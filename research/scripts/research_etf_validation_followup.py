"""Precommitted follow-up: persistent label permutations and independent start dates."""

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
import json, hashlib, sys
from datetime import datetime
import numpy as np
import pandas as pd
from research_etf_frozen_validation import context, select, market_arrays, arrays_for, OUT as PRIOR
from etf_validation_engine import simulate, risk_metrics

OUT=PROJECT_ROOT/'research/results/research_etf_validation_followup_results'

def register():
 OUT.mkdir(exist_ok=True)
 protocol=dict(registered_at=datetime.now().astimezone().isoformat(),
  unchanged_strategy=True, history_end='2026-11-02', draws_per_null=5000,
  seeds={'6':2026111112,'12':2026111113}, block_months=[6,12],
  null='Same category-label permutation throughout each nonoverlapping calendar block; joint current/prior A pair; permute only categories present throughout block; others unchanged; low-breadth targets unchanged.',
  statistic='cumulative net return; upper-tail p=(1+count(null>=original))/(5000+1)',
  limitations='Conditional randomization diagnostics, not familywise correction over all historical research choices or a bootstrap confidence interval. Common membership conditions on observed universe, not a tradable predictor.',
  starts='Each available monthly entry with >=12 calendar months to fixed end; separately all January entries including 2026 YTD; reset 10000 capital each start.',
  downside='Exact account holding-period net returns including fees; rolling 3/6/12 periods; no new strategy selection.',
  inputs={f:hashlib.sha256((PRIOR/f).read_bytes()).hexdigest() for f in ['deterministic_plans.npz','months.parquet','input_fingerprints.json']})
 p=OUT/'protocol.json'
 if p.exists():
  old=json.loads(p.read_text(encoding='utf-8'))
  assert old['inputs']==protocol['inputs']
 else:p.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 print('REGISTERED',p,flush=True)

def block_test(length):
 protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
 base,groups,px,codes=context();n=protocol['draws_per_null']
 dates,*data=market_arrays(codes);close,opening,closing,split,rounding,dividend,pay,rf,market=data
 plan=np.load(PRIOR/'deterministic_plans.npz')
 ids=np.repeat(plan['ids'][0:1,:,:5],n,axis=0);weights=np.repeat(plan['weights'][0:1,:,:5],n,axis=0)
 rng=np.random.default_rng(protocol['seeds'][str(length)])
 lookup={c:i for i,c in enumerate(codes)};audit=[]
 for begin in range(0,len(base),length):
  js=list(range(begin,min(begin+length,len(base))))
  common=sorted(set.intersection(*[set(groups[j].category) for j in js]))
  permutation=np.array([rng.permutation(len(common)) for _ in range(n)])
  for j in js:
   row=base.iloc[j];g=groups[j]
   audit.append(dict(entry=row.entry,block=begin//length,eligible=len(g),common=len(common),high=row.breadth>=.7))
   if row.breadth<.7:continue
   _,_,_,a,p,low=select(g,px,row.signal,fixed_breadth=row.breadth)
   cats=g.category.tolist();members=np.array([cats.index(c) for c in common],dtype=int)
   global_ids=np.array([lookup[c] for c in g.index]);vol=g.vol20.to_numpy()
   low_order=np.array([g.index.get_loc(c) for c in low]);am=np.median(a);pm=np.median(p)
   for s in range(n):
    perm=np.arange(len(g));perm[members]=members[permutation[s]]
    aa=a[perm];pp=p[perm];flag=(aa>am)&(pp>pm);leaders=np.flatnonzero(flag)
    ordered=np.r_[leaders[np.lexsort((global_ids[leaders],vol[leaders],-aa[leaders]))],low_order[~flag[low_order]]]
    ids[s,j]=global_ids[ordered[:5]]
  print('BLOCK',length,begin,len(common),flush=True)
 low=base.breadth.to_numpy()<.7
 assert np.array_equal(ids[:,low],np.repeat(plan['ids'][0:1,low,:5],n,axis=0))
 params=arrays_for([{'name':'block_random'}]*n,base,dates)
 result=simulate(ids,weights,*params,close,opening,closing,split,rounding,dividend,pay)
 metrics=risk_metrics(*result,dates,params[1],rf,market)
 metrics.insert(0,'path',np.arange(n));metrics.to_parquet(OUT/f'block_{length}_metrics.parquet',index=False)
 np.savez_compressed(OUT/f'block_{length}_plans.npz',ids=ids,weights=weights)
 pd.DataFrame(audit).to_csv(OUT/f'block_{length}_audit.csv',index=False)
 original=pd.read_csv(PRIOR/'deterministic_metrics.csv').iloc[0].net_return
 print('RESULT',length,metrics.net_return.quantile([0,.5,.95,1]).to_dict(),'p',(1+metrics.net_return.ge(original).sum())/(n+1),flush=True)

def starting_dates(fixed_year=False):
 months=pd.read_parquet(PRIOR/'months.parquet');codes=json.loads((PRIOR/'codes.json').read_text())
 dates,*data=market_arrays(codes);close,opening,closing,split,rounding,dividend,pay,rf,market=data
 plan=np.load(PRIOR/'deterministic_plans.npz');end=dates.get_loc(pd.Timestamp('2026-11-02'))
 rows=[];navs=[]
 if fixed_year:
  supplement=OUT/'fixed_year_protocol.json'
  if not supplement.exists():supplement.write_text(json.dumps(dict(registered_at=datetime.now().astimezone().isoformat(),test='Independent 10000 cash account for every 12 consecutive monthly holding periods; liquidate at next entry close; no parameter changes'),indent=2),encoding='utf-8')
 for j,row in enumerate(months.itertuples()):
  if fixed_year and j+12>=len(months):continue
  sufficient=row.entry+pd.DateOffset(years=1)<=dates[end]
  if not fixed_year and not sufficient and row.entry.month!=1:continue
  offset=dates.get_loc(row.entry);subdates=dates[offset:]
  params=arrays_for([{'name':'original'}],months.iloc[j:],dates)
  entries,ends,modes,cost,minimum=params;entries=entries-offset;ends=ends-offset
  if fixed_year:ends[:]=dates.get_loc(months.entry.iloc[j+12])-offset
  pay_sub=pay[offset:].copy();pay_sub[pay_sub>=0]-=offset
  assert not np.any((pay_sub>=0)&(pay_sub<np.arange(len(pay_sub))[:,None])&(dividend[offset:]>0))
  result=simulate(np.ascontiguousarray(plan['ids'][0:1,j:,:5]),np.ascontiguousarray(plan['weights'][0:1,j:,:5]),
   entries,ends,modes,cost,minimum,close[offset:],opening[offset:],closing[offset:],split[offset:],rounding[offset:],dividend[offset:],pay_sub)
  metric=risk_metrics(*result,subdates,ends,rf[offset:],market[offset:]).iloc[0].to_dict()
  metric.update(start_month=str(row.entry.to_period('M')),at_least_year=bool(sufficient),january=row.entry.month==1)
  rows.append(metric)
  navs.append(pd.Series(result[0][0,:ends[0]+1],index=subdates[:ends[0]+1],name=metric['start_month']))
 stem='fixed_year' if fixed_year else 'start_date'
 pd.DataFrame(rows).to_csv(OUT/f'{stem}_metrics.csv',index=False,encoding='utf-8-sig')
 pd.concat(navs,axis=1).to_parquet(OUT/f'{stem}_nav.parquet')
 print(pd.DataFrame(rows).query('january')[['start_month','net_return','cagr','sharpe','max_drawdown']].to_string(index=False),flush=True)

def downside():
 months=pd.read_parquet(PRIOR/'months.parquet')
 root=PROJECT_ROOT/'research/results/research_etf_A04_day_night_results/accounts_continuous_10000'
 nav=pd.read_parquet(root/'daily_nav.parquet').query("rule=='original'").set_index('date').value
 trades=pd.read_parquet(root/'trades.parquet').query("rule=='original'")
 print('TRADE_COLUMNS',list(trades.columns),flush=True)
 fees=trades.groupby('date').fee.sum()
 rows=[]
 for j,row in enumerate(months.itertuples()):
  first=nav.loc[row.entry]+fees.get(row.entry,0)
  last=nav.loc[row.exit]+(fees.get(row.exit,0) if j<len(months)-1 else 0)
  rows.append(dict(entry=row.entry,exit=row.exit,breadth=row.breadth,state='high' if row.breadth>=.7 else 'low',net_return=last/first-1))
 monthly=pd.DataFrame(rows)
 assert np.isclose(np.prod(1+monthly.net_return),nav.iloc[-1]/10000,atol=1e-10)
 monthly.to_csv(OUT/'monthly_net.csv',index=False,encoding='utf-8-sig')
 windows=[]
 for size in [3,6,12]:
  for j in range(size-1,len(monthly)):
   block=monthly.iloc[j-size+1:j+1]
   windows.append(dict(periods=size,entry=block.entry.iloc[0],exit=block.exit.iloc[-1],net_return=np.prod(1+block.net_return)-1,high_months=int(block.state.eq('high').sum())))
 pd.DataFrame(windows).to_csv(OUT/'rolling_net.csv',index=False,encoding='utf-8-sig')
 print(monthly.groupby('state').net_return.agg(['count','mean','min','max']),flush=True)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8')
 if sys.argv[1]=='register':register()
 elif sys.argv[1]=='block':block_test(int(sys.argv[2]))
 elif sys.argv[1]=='starts':starting_dates()
 elif sys.argv[1]=='fixed_year':starting_dates(True)
 elif sys.argv[1]=='downside':downside()
