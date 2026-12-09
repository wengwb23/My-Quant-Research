"""Verify the legacy June-reset account against the independent simulator."""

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
import json,hashlib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import etf_daily_review as daily
from etf_personal_backtest import ensure,OUT
from etf_validation_engine import simulate
from research_etf_frozen_validation import SPLITS,ROUNDING

def main():
 root=PROJECT_ROOT
 protected=[source_path('etf_strategy_weights.py'),source_path('etf_frozen_tracking.py')]
 hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
 target=json.loads((daily.OUTPUT/'latest_status.json').read_text(encoding='utf-8'));latest=pd.Timestamp(target['data_date'])
 assert target['mode']=='review_only'
 panel=pd.read_parquet(daily.DATA/'research_ready.parquet');cutoff=panel.date.max()
 extra=daily.EXPANSION/'research_ready.parquet'
 if extra.exists():panel=pd.concat([panel,pd.read_parquet(extra)],ignore_index=True)
 parts=[panel]
 for path in sorted(daily.CACHE.glob('*_prices.parquet')):
  frame=pd.read_parquet(path);frame=frame[frame.date.gt(cutoff)&frame.date.le(latest)]
  if len(frame):parts.append(frame)
 panel=pd.concat(parts,ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
 stats=ensure(panel,latest);nav=pd.read_parquet(OUT/'daily_nav.parquet');trades=pd.read_parquet(OUT/'trades.parquet');holdings=pd.read_parquet(OUT/'holdings.parquet')
 assert nav.date.min()==pd.Timestamp('2026-06-01') and nav.date.max()==latest
 first=trades[trades.date.eq(nav.date.min())];assert first.signed_shares.gt(0).all()
 assert np.isclose(nav.iloc[0].value,10000-first.fee.sum())
 old=pd.read_parquet(root/'research/results/research_etf_A04_day_night_results/holdings.parquet').query("rule=='original' and entry >= '2026-06-01'")
 for day,g in old.groupby('entry'):
  new=holdings[holdings.entry.eq(day)].set_index('code').weight;prior=g.set_index('code').weight
  assert set(new.index)==set(prior.index) and np.allclose(new.reindex(prior.index),prior)
 current=holdings[holdings.entry.eq(pd.Timestamp(target['entry_date']))].set_index('code').weight
 expected={r['code']:r['target_weight'] for r in target['targets']}
 assert set(current.index)==set(expected) and all(np.isclose(current[c],w) for c,w in expected.items())
 # A separate cash-account implementation checks all raw-price corporate actions and resets.
 dates=pd.DatetimeIndex(nav.date);codes=sorted(holdings.code.unique());price=panel[panel.ts_code.isin(codes)]
 close=price.pivot(index='date',columns='ts_code',values='close').reindex(index=dates,columns=codes)
 splits=np.ones(close.shape);rounding=np.zeros(close.shape,dtype=np.int32);div=np.zeros(close.shape);pay=np.full(close.shape,-1,dtype=np.int32)
 for (code,date),ratio in SPLITS.items():
  day=pd.Timestamp(date)
  if code in codes and day in dates:splits[dates.get_loc(day),codes.index(code)]=ratio;rounding[dates.get_loc(day),codes.index(code)]=ROUNDING.get((code,date),0)
 source=pd.read_parquet(root/'data/etf_full_history_2010/dividends.parquet')
 for col in ['ex_date','pay_date']:source[col]=pd.to_datetime(source[col].astype(str).str.replace('-','',regex=False).str[:8],format='%Y%m%d',errors='coerce')
 source=source.dropna(subset=['ex_date','pay_date','div_cash']).drop_duplicates(['ts_code','ex_date'])
 for r in source.itertuples():
  if r.ts_code in codes and r.ex_date in dates:
   t=dates.get_loc(r.ex_date);c=codes.index(r.ts_code);div[t,c]=r.div_cash;pay[t,c]=dates.searchsorted(r.pay_date)
 entries=sorted(holdings.entry.unique());ids=np.full((1,len(entries),5),-1,dtype=np.int32);weights=np.zeros(ids.shape)
 for j,day in enumerate(entries):
  g=holdings[holdings.entry.eq(day)];ids[0,j,:len(g)]=[codes.index(c) for c in g.code];weights[0,j,:len(g)]=g.weight
 result=simulate(ids,weights,np.array([[dates.get_loc(d) for d in entries]],dtype=np.int32),np.array([len(dates)-1],dtype=np.int32),np.zeros(1,dtype=np.int32),np.array([[.0005,0.]]),np.array([5.]),
   close.ffill().to_numpy(),close.to_numpy(),close.to_numpy(),splits,rounding,div,pay)
 error=float(np.max(np.abs(result[0][0]-nav.value.to_numpy())))
 assert error<1e-7 and np.isclose(result[1][0],stats['fees']) and int(result[3][0])==stats['orders']
 assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
 checks=dict(start=stats['start'],end=stats['end'],fresh_capital=10000,initially_empty=True,selection_matches_existing_history=True,current_month_matches_dashboard_target=True,independent_engine_max_nav_error=error,fees_and_orders_match=True,weights_and_accounting_unchanged=True)
 (OUT/'checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({**checks,'final':stats['final'],'net_return':stats['net_return'],'fees':stats['fees']},ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
 with threadpool_limits(limits=1):main()
