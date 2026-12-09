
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
import json
import numpy as np,pandas as pd
policy=json.loads(Path('etf_fee_policy.json').read_text(encoding='utf-8-sig'))
q=Path('research/results/research_etf_10k_june_results');q.mkdir(exist_ok=True)
m=pd.read_json('research/results/research_etf_last_year_domestic_results/monthly.json',convert_dates=['entry','exit','signal'])
m=m[m.entry.ge('2026-06-01')]
h=pd.read_parquet('research/results/research_etf_domestic_check_results/holdings.parquet')
p=pd.read_parquet('data/etf_broad_validation/daily.parquet',columns=['date','ts_code','close','adj_factor'])
px=p.pivot(index='date',columns='ts_code',values='close').sort_index()
f=p.pivot(index='date',columns='ts_code',values='adj_factor').reindex_like(px)
rows=[];trades=[]
for minimum in [0,policy['minimum_commission_cny_per_order']]:
 cash=10000.;pos={};total=0
 def transact(date,c,n):
  global cash,total
  price=px.at[date,c];amount=abs(n)*price;fee=max(minimum,amount*policy['commission_rate_each_side'])
  cash-=n*price+fee;total+=fee;pos[c]=pos.get(c,0)+n
  trades.append([minimum,date,c,n,price,fee])
 for r in m.itertuples():
  codes=sorted(h[h.signal.eq(r.signal)&h.rule.eq('adjusted_switch')].code)
  before=cash+sum(n*px.at[r.entry,c] for c,n in pos.items())
  tgt={c:int(before/5/px.at[r.entry,c]/100)*100 for c in codes}
  for c,n in list(pos.items()):
   d=tgt.get(c,0)-n
   if d<0:transact(r.entry,c,d)
  for c in codes:
   price=px.at[r.entry,c];n=tgt[c]-pos.get(c,0)
   while n>0 and n*price+max(minimum,n*price*policy['commission_rate_each_side'])>cash:n-=100
   if n>0:transact(r.entry,c,n)
  pos={c:n for c,n in pos.items() if n}
  assert cash>=-1e-8
  for c in pos:
   fac=f.loc[r.entry:r.exit,c].dropna()
   assert fac.nunique()==1,(c,r.entry,'corporate action requires cash-flow reconstruction')
  value=cash+sum(n*px.at[r.exit,c] for c,n in pos.items())
  rows.append([minimum,r.entry,r.exit,before,cash,value,total,str(pos)])
 # Show a liquidation scenario, then restore the account to simulate uninterrupted trading.
 saved=(cash,pos.copy(),total,len(trades))
 for c,n in list(pos.items()):transact(r.exit,c,-n)
 print('minimum',minimum,'final',cash,'fees',total)
 cash,pos,total,cut=saved
 del trades[cut:]
 import json
 t=json.loads(Path('etf_daily_output/signal_20261030.json').read_text(encoding='utf8'))
 date=pd.Timestamp(t['entry_date']);codes=sorted(x['code'] for x in t['targets'])
 assert date==r.exit
 before=cash+sum(n*px.at[date,c] for c,n in pos.items())
 tgt={c:int(before/5/px.at[date,c]/100)*100 for c in codes}
 for c,n in list(pos.items()):
  d=tgt.get(c,0)-n
  if d<0:transact(date,c,d)
 for c in codes:
  price=px.at[date,c];n=tgt[c]-pos.get(c,0)
  while n>0 and n*price+max(minimum,n*price*policy['commission_rate_each_side'])>cash:n-=100
  if n>0:transact(date,c,n)
 pos={c:n for c,n in pos.items() if n}
 new=pd.read_parquet('data/etf_daily_updates/20261106_prices.parquet').set_index('ts_code')
 for c in pos:assert f.at[date,c]==new.at[c,'adj_factor'], (c,'possible corporate action')
 mark=cash+sum(n*new.at[c,'close'] for c,n in pos.items())
 print('continue to Nov06',minimum,'mark',round(mark,2),'fees',round(total,2),'cash',round(cash,2),pos)
 rows.append([minimum,date,pd.Timestamp('2026-11-06'),before,cash,mark,total,str(pos)])
a=pd.DataFrame(rows,columns=['minimum_fee','entry','exit','pretrade_nav','cash','end_mark','fees_to_date','positions'])
a.to_parquet(q/'monthly.parquet',index=False)
pd.DataFrame(trades,columns=['minimum_fee','date','code','signed_shares','price','fee']).to_parquet(q/'trades.parquet',index=False)
print(a.round(2).to_string(index=False))
