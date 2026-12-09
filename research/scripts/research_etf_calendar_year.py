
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
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager
if 'Microsoft YaHei' in {f.name for f in font_manager.fontManager.ttflist}:plt.rcParams['font.family']='Microsoft YaHei'
plt.rcParams['axes.unicode_minus']=False
Q=Path('research/results/research_etf_calendar_year_results');Q.mkdir(exist_ok=True)
D=Path('data/etf_broad_validation')
B=Path('research/results/research_etf_calendar_year_results')
policy=json.loads(Path('etf_fee_policy.json').read_text(encoding='utf-8-sig'))
rate=policy['commission_rate_each_side'];minimum=policy['minimum_commission_cny_per_order']
a=pd.read_parquet(B/'monthly.parquet')
h=pd.read_parquet(B/'holdings.parquet')
p=pd.read_parquet(D/'daily.parquet',columns=['date','ts_code','close','adj_factor'])
px=p.pivot(index='date',columns='ts_code',values='close').sort_index()
f=p.pivot(index='date',columns='ts_code',values='adj_factor').reindex_like(px)
divpath=Path('research/results/research_etf_1_3_5_year_results/dividends.parquet')
div=pd.read_parquet(divpath).dropna(subset=['ex_date','record_date','pay_date','div_cash'])
div=div[['ts_code','ex_date','record_date','pay_date','div_cash']].drop_duplicates()
assert not div.duplicated(['ts_code','ex_date']).any()
div=div.set_index(['ts_code','ex_date'])
splits={('512800.SH','20250707'):2,('159851.SZ','20250714'):2}
names={'adjusted_switch':'普涨追强／其余低波','lowvol':'低波五行业','market':'沪深300ETF'}
summary=[];ledger=[];actions=[]

for years in range(2016,2027):
 end=a.loc[a.entry.dt.year.gt(years),'entry'].min() if years<2026 else pd.Timestamp('2026-11-02')
 for rule,label in names.items():
  g=a[a.rule.eq(rule)&a.entry.lt(end)&a.entry.dt.year.eq(years)].sort_values('entry')
  if len(g)!=(12 if years<2026 else 10) or not g.missing.eq(0).all():
   print('incomplete',years,rule,len(g));continue
  entries=list(g.entry);start=entries[0]
  holdings={r.entry:sorted(h[h.signal.eq(r.signal)&h.rule.eq(rule)].code) if rule!='market' else ['510300.SH'] for r in g.itertuples()}
  pos={};cash=10000.;fees=0;orders=0;last=None;nav=[];receivables=[];receivables=[]
  def trade(date,code,n,price):
   fee=max(minimum,abs(n)*price*rate)
   actions.append((years,rule,date,code,n,price,fee,'trade'))
   return n*price+fee,fee
  for d in px.loc[start:end].index:
   if last is not None:
    for c,n in pos.items():
     old=f.at[last,c];new=f.at[d,c]
     if pd.notna(old) and pd.notna(new) and not np.isclose(old,new,rtol=0,atol=1e-10):
      key=(c,d.strftime('%Y%m%d'))
      if key in splits:
       pos[c]*=splits[key]
       actions.append((years,rule,d,c,0,float(splits[key]),0,'split_ratio'))
      else:
       event=div.loc[key]
       assert pd.Timestamp(event.record_date)==last, (c,d,'verify entitlement timing')
       pay=pd.Timestamp(event.pay_date);assert pay>=d
       receivables.append((pay,n*float(event.div_cash),c))
   for pay,amount,code in receivables:
    if pay<=d:
     cash+=amount
     actions.append((years,rule,d,code,0,amount,0,'dividend_cash'))
   receivables=[x for x in receivables if x[0]>d]
   mark=px.loc[:d,list(pos)].ffill().iloc[-1] if pos else pd.Series(dtype=float)
   if d in holdings or d==end:
    codes=holdings.get(d,[])
    assert px.loc[d,list(set(codes)|set(pos))].notna().all()
    value=cash+sum(n*mark[c] for c,n in pos.items())
    tgt={c:int(value/len(codes)/px.at[d,c]/100)*100 for c in codes}
    for c,n in list(pos.items()):
     diff=tgt.get(c,0)-n
     if diff<0:
      cost,fee=trade(d,c,diff,px.at[d,c]);cash-=cost;fees+=fee;orders+=1;pos[c]+=diff
    for c in codes:
     price=px.at[d,c];n=tgt[c]-pos.get(c,0)
     while n>0 and n*price+max(minimum,n*price*rate)>cash:n-=100
     if n>0:
      cost,fee=trade(d,c,n,price);cash-=cost;fees+=fee;orders+=1;pos[c]=pos.get(c,0)+n
    pos={c:n for c,n in pos.items() if n}
    mark=px.loc[d,list(pos)]
    assert cash>=-1e-7
   val=cash+sum(n*mark[c] for c,n in pos.items())+sum(x[1] for x in receivables)+sum(x[1] for x in receivables)
   nav.append(val);ledger.append((years,rule,d,val,cash));last=d
  dates=px.loc[start:end].index;y=np.array(nav);dd=y/np.maximum.accumulate(np.r_[10000,y])[1:]-1
  assert not pos and not receivables and not receivables
  summary.append([years,start,end,rule,y[-1],y[-1]/10000-1,(y[-1]/10000)**(365.25/(end-start).days)-1,dd.min(),fees,orders])
s=pd.DataFrame(summary,columns=['years','start','end','rule','final','return','cagr','drawdown','fees','orders'])
s.to_parquet(Q/'summary.parquet',index=False)
pd.DataFrame(ledger,columns=['years','rule','date','value','cash']).to_parquet(Q/'daily_nav.parquet',index=False)
t=pd.DataFrame(actions,columns=['years','rule','date','code','signed_shares','price_or_action_cash','fee','event'])
t.to_parquet(Q/'trades.parquet',index=False)
print(s.round(4).to_string(index=False))
print('action counts',t[t.signed_shares.eq(0)].groupby(['years','rule']).size().to_dict())




w=s[s.years.lt(2026)].pivot(index='years',columns='rule',values='return')
d=w.adjusted_switch-w.lowvol
for label,x in [('recent5',w.tail(5)),('all_complete',w)]:
 y=x.adjusted_switch-x.lowvol
 print(label,'mean',x.mean().to_dict(),'omit best strategy year',x.drop(x.adjusted_switch.idxmax()).mean().to_dict(),'omit best active year',y.drop(y.idxmax()).mean())
rng=np.random.default_rng(42)
draws=[]
for j in range(3):
 ids=sorted(rng.choice(w.index,3,replace=False));print('draw',ids,w.loc[ids].mean().to_dict());draws.append([j,ids,*w.loc[ids].mean().tolist()])
pd.DataFrame(draws,columns=['draw','years',*w.columns]).to_parquet(Q/'random_years.parquet',index=False)
