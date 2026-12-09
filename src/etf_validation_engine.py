"""Fast cash-account simulation; checked against the existing reference ledger."""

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

import numpy as np
from numba import njit,prange,set_num_threads

set_num_threads(4)


@njit(cache=True,parallel=True)
def simulate(ids,weights,entries,ends,fill_modes,commission,minimum,close,opening,closing,split,rounding,dividend,pay_index):
 count,months,kmax=ids.shape
 days,codes=close.shape
 nav=np.empty((count,days),dtype=np.float64)
 fees_out=np.zeros(count);amount_out=np.zeros(count)
 orders_out=np.zeros(count,dtype=np.int64);rebals_out=np.zeros(count,dtype=np.int64)
 for s in prange(count):
  positions=np.zeros(codes,dtype=np.int64);pending=np.zeros(days+60)
  order=np.empty(codes,dtype=np.int32);order_count=0
  cash=10000.;receivable=0.;fees=0.;amount=0.;orders=0;rebals=0;month=0;invalid=False
  targets=np.zeros(codes,dtype=np.int64)
  for t in range(days):
   if t>ends[s]:
    nav[s,t]=nav[s,t-1];continue
   for c in range(codes):
    n=positions[c]
    if n:
     if split[t,c]!=1.:
      shares=n*split[t,c]
      positions[c]=(int(np.floor(shares)) if rounding[t,c]==1 else int(np.ceil(shares)) if rounding[t,c]==2 else int(round(shares)))
     if dividend[t,c]>0:
      value=n*dividend[t,c];receivable+=value
      p=pay_index[t,c]
      if p>=0:pending[p]+=value
   if pending[t]:
    cash+=pending[t];receivable-=pending[t]
   is_entry=month<months and t==entries[s,month]
   terminal=t==ends[s]
   if is_entry or terminal:
    for c in range(codes):targets[c]=0
    stock_value=0.
    for h in range(order_count):
     c=order[h]
     price=opening[t,c] if fill_modes[s] else closing[t,c]
     if positions[c] and price<=0:invalid=True
     stock_value+=positions[c]*price
    value=cash+stock_value
    if is_entry and not terminal:
     for k in range(kmax):
      c=ids[s,month,k]
      if c<0:continue
      price=opening[t,c] if fill_modes[s] else closing[t,c]
      if price<=0:invalid=True;continue
      targets[c]=int(value*weights[s,month,k]/price/100+1e-10)*100
    before=orders
    for c in range(codes):
     diff=targets[c]-positions[c]
     if diff<0:
      price=(opening[t,c] if fill_modes[s] else closing[t,c])*(1-commission[s,1])
      fee=max(minimum[s],-diff*price*commission[s,0])
      cash-=diff*price+fee;fees+=fee;amount+=-diff*price;orders+=1;positions[c]+=diff
    for c in range(codes):
     diff=((targets[c]-positions[c])//100)*100
     if diff>0:
      price=(opening[t,c] if fill_modes[s] else closing[t,c])*(1+commission[s,1])
      while diff>0 and diff*price+max(minimum[s],diff*price*commission[s,0])>cash+1e-8:diff-=100
      if diff>0:
       fee=max(minimum[s],diff*price*commission[s,0])
       if positions[c]==0:
        order[order_count]=c;order_count+=1
       cash-=diff*price+fee;fees+=fee;amount+=diff*price;orders+=1;positions[c]+=diff
    kept=0
    for h in range(order_count):
     c=order[h]
     if positions[c]>0:order[kept]=c;kept+=1
    order_count=kept
    if is_entry:
     if month>0 and orders>before and not terminal:rebals+=1
     month+=1
   stock_value=0.
   for h in range(order_count):
    c=order[h]
    if positions[c] and close[t,c]<=0:invalid=True
    stock_value+=positions[c]*close[t,c]
   value=cash+stock_value+receivable
   nav[s,t]=np.nan if invalid or cash<-.00001 else value
  fees_out[s]=fees;amount_out[s]=amount;orders_out[s]=orders;rebals_out[s]=rebals
 return nav,fees_out,amount_out,orders_out,rebals_out


def risk_metrics(nav,fees,amount,orders,rebals,dates,ends,rf,market,*,initial=10000.):
 """Every path: return, CAGR, volatility, Sharpe, alpha/beta, drawdown/repair, turnover."""
 import pandas as pd
 rows=[]
 for j,values in enumerate(nav):
  end=int(ends[j]);v=values[:end+1]
  if not np.isfinite(v).all():raise ValueError(f'Unfillable execution or invalid cash in path {j}')
  r=v[1:]/v[:-1]-1
  excess=r-rf[1:end+1];x=market[1:end+1]-rf[1:end+1]
  volatility=np.std(r,ddof=1)*np.sqrt(252)
  excess_std=np.std(excess,ddof=1)
  sharpe=excess.mean()/excess_std*np.sqrt(252) if volatility>0 and excess_std>0 else np.nan
  variance=np.var(x)
  beta=np.mean((x-x.mean())*(excess-excess.mean()))/variance
  alpha=excess.mean()-beta*x.mean()
  curve=np.r_[initial,v];dd=curve/np.maximum.accumulate(curve)-1
  trough=int(dd.argmin());peak=int(np.flatnonzero(curve[:trough+1]==curve[:trough+1].max())[-1])
  hits=np.flatnonzero(curve[trough+1:]>=curve[peak])
  repair=int(hits[0]+1) if len(hits) else None
  elapsed=max(1,(dates[end]-dates[0]).days)
  rows.append(dict(final=v[-1],net_return=v[-1]/initial-1,cagr=(v[-1]/initial)**(365.25/elapsed)-1,
   volatility=volatility,sharpe=sharpe,
   alpha=252*alpha,beta=beta,max_drawdown=float(dd[trough]),
   recovery_trading_days=repair,peak_to_recovery_trading_days=(trough-peak+repair if repair is not None else None),
   unrecovered_observation_days=(len(curve)-1-trough if repair is None else None),
   turnover=amount[j]/(2*np.mean(v)),rebalance_days=int(rebals[j]),orders=int(orders[j]),fees=fees[j],
   start=str(dates[0].date()),end=str(dates[end].date())))
 return pd.DataFrame(rows)
