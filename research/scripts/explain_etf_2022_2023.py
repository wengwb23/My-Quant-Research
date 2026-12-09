"""Audit weak years using independent annual accounts and historical context."""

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
import sys,json
import numpy as np
import pandas as pd
from research_etf_frozen_validation import context,market_arrays,OUT as PRIOR

ROOT=PROJECT_ROOT;OUT=ROOT/'research/results/research_etf_weak_years_results'

def main():
 sys.stdout.reconfigure(encoding='utf-8');OUT.mkdir(exist_ok=True)
 base,groups,px,codes=context();dates,close,opening,closing,split,rounding,dv,pay,rf,market=market_arrays(codes)
 catalog=pd.concat(groups).reset_index().drop_duplicates('code').set_index('code').category
 source=ROOT/'research/results/research_etf_return_sources_results/ablation/accounts_annual_10000'
 navall=pd.read_parquet(source/'daily_nav.parquet');tradeall=pd.read_parquet(source/'trades.parquet')
 summaries=pd.read_parquet(source/'summary.parquet');holds=pd.read_parquet(ROOT/'research/results/research_etf_module_mechanisms_results/holdings.parquet').query("rule=='A_dual_tilt'")
 rows=[];details=[];monthly=[]
 for year in [2022,2023]:
  nav=navall[navall.rule.eq('original')&navall.years.astype(str).eq(str(year))].set_index('date').value
  trades=tradeall[tradeall.rule.eq('original')&tradeall.years.astype(str).eq(str(year))]
  position={};pending={};previous={};pnl=[]
  for date,value in nav.items():
   t=dates.get_loc(date)
   for c,n in position.items():
    col=codes.index(c)
    if dv[t,col]>0:pending[c]=pending.get(c,0)+n*dv[t,col]
   flow={}
   for event in trades[trades.date.eq(date)].itertuples():
    c=event.code;flow.setdefault(c,0.)
    if event.event=='trade':
     position[c]=position.get(c,0)+event.signed_shares
     flow[c]-=event.signed_shares*event.price_or_action_cash+event.fee+event.stamp_duty
    elif event.event=='split_ratio':position[c]=position.get(c,0)*event.price_or_action_cash
    elif event.event=='dividend_cash':
     pending[c]=pending.get(c,0)-event.price_or_action_cash;flow[c]+=event.price_or_action_cash
   values={c:position.get(c,0)*close[t,codes.index(c)]+pending.get(c,0) for c in set(position)|set(previous)|set(pending)|set(flow)}
   for c in values:
    gain=values[c]-previous.get(c,0)+flow.get(c,0)
    if abs(gain)>1e-10:pnl.append(dict(year=year,date=date,code=c,category=catalog.get(c,'unknown'),pnl=gain))
   previous=values
  p=pd.DataFrame(pnl)
  assert np.allclose(p.groupby('date').pnl.sum().reindex(nav.index,fill_value=0),nav-nav.shift().fillna(10000),atol=1e-7)
  details.extend(p.to_dict('records'));s=summaries[summaries.rule.eq('original')&summaries.years.astype(str).eq(str(year))].iloc[0]
  g=base[base.entry.dt.year.eq(year)]
  fees=trades.groupby('date').fee.sum()
  for r in g.itertuples():
   first=nav.at[r.entry]+fees.get(r.entry,0);last=nav.at[r.exit]+(fees.get(r.exit,0) if r.exit!=nav.index[-1] else 0)
   names=holds[holds.entry.eq(r.entry)].code.tolist()
   forward=(px.loc[r.exit,groups[base.index.get_loc(r.Index)].index]/px.loc[r.entry,groups[base.index.get_loc(r.Index)].index]-1).sort_values(ascending=False)
   monthly.append(dict(year=year,entry=r.entry,exit=r.exit,breadth=r.breadth,branch='high' if r.breadth>=.7 else 'low',net_return=last/first-1,
    holdings=','.join(f'{catalog.get(c,c)}({c})' for c in names),
    hindsight_top3=','.join(f'{catalog.get(c,c)}:{v:.2%}' for c,v in forward.head(3).items())))
  rows.append(dict(year=year,net_return=s['return'],fees=s.fees,price_and_dividend_pnl=s.final-10000+s.fees,net_pnl=s.final-10000,
   high_months=int(g.breadth.ge(.7).sum()),low_months=int(g.breadth.lt(.7).sum()),max_drawdown=s.drawdown))
 pd.DataFrame(rows).to_csv(OUT/'annual_diagnosis.csv',index=False,encoding='utf-8-sig')
 pd.DataFrame(details).to_parquet(OUT/'annual_industry_pnl.parquet',index=False)
 pd.DataFrame(details).groupby(['year','category']).pnl.sum().to_csv(OUT/'sector_pnl.csv',encoding='utf-8-sig')
 pd.DataFrame(monthly).to_csv(OUT/'monthly_diagnosis.csv',index=False,encoding='utf-8-sig')
 print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(details).groupby(['year','category']).pnl.sum().to_string())
 print(pd.DataFrame(monthly)[['year','entry','breadth','net_return','holdings','hindsight_top3']].to_string(index=False))

if __name__=='__main__':main()
