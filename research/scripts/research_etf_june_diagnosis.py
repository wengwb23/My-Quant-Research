"""Exact June-start P&L attribution and fixed candidate controls, no live changes."""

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
from unittest.mock import patch
import json,inspect,hashlib,sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import etf_daily_review as daily
from etf_validation_engine import simulate,risk_metrics
from research_etf_passive_filter import setup as passive_setup
from research_etf_frozen_validation import SPLITS,ROUNDING
from research_etf_weak_transitions import features

ROOT=PROJECT_ROOT;OUT=ROOT/'research/results/research_etf_june_diagnosis_results'
PERSONAL=ROOT/'etf_personal_backtest_results'

def load():
 status=json.loads((daily.OUTPUT/'latest_status.json').read_text(encoding='utf-8'));latest=pd.Timestamp(status['data_date'])
 if status['mode']!='review_only':raise ValueError('Need a valid completed daily review')
 meta=pd.read_parquet(daily.DATA/'selected_metadata.parquet').set_index('ts_code');expanded=meta
 panel=pd.read_parquet(daily.DATA/'research_ready.parquet');last=panel.date.max()
 if (daily.EXPANSION/'manifest.json').exists():
  expanded=pd.concat([meta,pd.read_parquet(daily.EXPANSION/'metadata.parquet').set_index('ts_code')]);panel=pd.concat([panel,pd.read_parquet(daily.EXPANSION/'research_ready.parquet')],ignore_index=True)
 days=[]
 for file in sorted(daily.CACHE.glob('*_prices.parquet')):
  date=pd.Timestamp(file.stem.split('_')[0])
  if last<date<=latest:days.append(date)
 def cached(_api,date,_meta):
  return pd.read_parquet(daily.CACHE/f'{date:%Y%m%d}_prices.parquet'),pd.read_parquet(daily.CACHE/f'{date:%Y%m%d}_shares.parquet')
 with patch.object(daily,'download',cached):panel=daily.update(None,panel,expanded,pd.DatetimeIndex(days))
 panel=panel[panel.date.le(latest)]
 manifest=json.loads((daily.EXPANSION/'manifest.json').read_text(encoding='utf-8'))
 return panel,latest,meta,expanded,pd.Timestamp(manifest['history_through'])

def corporate(panel,dates,codes):
 raw=panel[panel.ts_code.isin(codes)]
 close=raw.pivot(index='date',columns='ts_code',values='close').reindex(index=dates,columns=codes)
 split=np.ones(close.shape);rounding=np.zeros(close.shape,dtype=np.int32);div=np.zeros(close.shape);pay=np.full(close.shape,-1,dtype=np.int32)
 source=pd.read_parquet(ROOT/'data/etf_full_history_2010/dividends.parquet')
 source=source[source.ts_code.isin(codes)].copy()
 for col in ['ex_date','pay_date']:source[col]=pd.to_datetime(source[col].astype(str).str.replace('-','',regex=False).str[:8],format='%Y%m%d',errors='coerce')
 source=source.dropna(subset=['ex_date','pay_date','div_cash'])[['ts_code','ex_date','pay_date','div_cash']].drop_duplicates()
 assert not source.duplicated(['ts_code','ex_date']).any()
 for row in source.itertuples():
  if row.ts_code in codes and row.ex_date in dates:
   t=dates.get_loc(row.ex_date);c=codes.index(row.ts_code);div[t,c]=row.div_cash;pay[t,c]=dates.searchsorted(row.pay_date)
 for (code,date),ratio in SPLITS.items():
  d=pd.Timestamp(date)
  if code in codes and d in dates:split[dates.get_loc(d),codes.index(code)]=ratio;rounding[dates.get_loc(d),codes.index(code)]=ROUNDING.get((code,date),0)
 return close,split,rounding,div,pay,source

def attribution(panel,latest,meta):
 nav=pd.read_parquet(PERSONAL/'daily_nav.parquet').set_index('date').value
 trades=pd.read_parquet(PERSONAL/'trades.parquet');holdings=pd.read_parquet(PERSONAL/'holdings.parquet')
 assert nav.index[-1]==latest
 codes=sorted(trades.code.unique());close,split,rounding,div,pay,source=corporate(panel,nav.index,codes)
 previous={};positions={};receivable={};due={};rows=[];exposure=[]
 for t,day in enumerate(nav.index):
  flow={}
  for c,n in list(positions.items()):
   i=codes.index(c)
   if split[t,i]!=1:
    value=n*split[t,i];positions[c]=int(np.floor(value) if rounding[t,i]==1 else np.ceil(value) if rounding[t,i]==2 else round(value))
   if div[t,i]>0:
    value=n*div[t,i];receivable[c]=receivable.get(c,0)+value
    due.setdefault(int(pay[t,i]),[]).append((c,value))
  for c,value in due.pop(t,[]):receivable[c]-=value;flow[c]=flow.get(c,0)+value
  fills=trades[trades.date.eq(day)]
  for r in fills.itertuples():
   positions[r.code]=positions.get(r.code,0)+r.signed_shares
   flow[r.code]=flow.get(r.code,0)-r.signed_shares*r.price_or_action_cash-r.fee-r.stamp_duty
  values={}
  for c in set(positions)|set(previous)|set(flow)|set(receivable):
   values[c]=positions.get(c,0)*close.at[day,c]+receivable.get(c,0)
   pnl=values[c]-previous.get(c,0)+flow.get(c,0)
   fee=float(fills.loc[fills.code.eq(c),'fee'].sum())
   if abs(pnl)>1e-10 or fee>0:rows.append(dict(date=day,code=c,pnl=pnl,fees=fee,price_dividend_pnl=pnl+fee,category=meta.at[c,'category_proxy'],name=meta.at[c,'name']))
   if positions.get(c,0):exposure.append(dict(date=day,code=c,weight=values[c]/nav.at[day],category=meta.at[c,'category_proxy']))
  previous=values;positions={c:n for c,n in positions.items() if n}
 detail=pd.DataFrame(rows);expected=nav-nav.shift().fillna(10000.)
 assert np.allclose(detail.groupby('date').pnl.sum().reindex(nav.index,fill_value=0),expected,atol=1e-7)
 assert np.isclose(detail.fees.sum(),trades.fee.sum())
 detail.to_parquet(OUT/'daily_etf_pnl.parquet',index=False);pd.DataFrame(exposure).to_parquet(OUT/'daily_exposure.parquet',index=False)
 sector=detail.groupby(['code','category','name'])[['pnl','fees','price_dividend_pnl']].sum().sort_values('pnl');sector.to_csv(OUT/'sector_attribution.csv',encoding='utf-8-sig')
 monthly=detail.assign(month=detail.date.dt.to_period('M').astype(str)).groupby('month')[['pnl','fees','price_dividend_pnl']].sum()
 marks=nav.groupby(nav.index.to_period('M')).last();monthly['net_return']=marks.to_numpy()/np.r_[10000.,marks.to_numpy()[:-1]]-1;monthly['end_value']=marks.to_numpy()
 monthly.to_csv(OUT/'calendar_month_attribution.csv',encoding='utf-8-sig')
 return nav,holdings

def main():
 OUT.mkdir(exist_ok=True)
 files=[source_path('etf_daily_review.py'),source_path('etf_review_dashboard.py'),source_path('etf_strategy_weights.py'),source_path('etf_frozen_tracking.py'),PERSONAL/'summary.json',PERSONAL/'trades.parquet',PERSONAL/'holdings.parquet']
 hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
 protocol=dict(registered_at=datetime.now().astimezone().isoformat(),live_changes=False,inputs=hashes,
  primary='Explain the personal June-start actual dashboard account, not annual January return or live brokerage holdings.',
  attribution='Exact per-ETF daily mark/dividend/fee P&L reconciled to every dashboard NAV change. Fixed-trade gross mark = terminal NAV + paid commissions; distinct from fee-free re-simulation.',
  candidates='Current dashboard; retained passive500; no-minimum and zero-fee counterfactuals; low-half, low-cash, previous rollover cash, previous participation-repair half; low3 equal; raw20-momentum5 in low branch; gold/lowvol half; CSI300/gold buyhold. All signals computed as of original month end. New controls not promoted by recent return.',
  costs='10000 cash, commission .0005 min5, ETF tax0,100-share buys. Capital100000 same plans control. End latest cached complete quote; terminal liquidation included; cash earns0.',
  limitations='Short recent period already examined. Hindsight sector ranking is diagnostic only. No-minimum/zero-cost accounts are hypothetical and do not establish available broker fees. Historical checks for pre-existing candidates use prior frozen studies through Nov02, not fake latest data.',
  candidate_extraction='Copy trusted current select function up to its final selection and return all historical representatives; no live-source mutation. Assert baseline targets match dashboard history.')
 path=OUT/'protocol.json'
 if path.exists():
  if json.loads(path.read_text(encoding='utf-8'))['inputs']!=hashes:raise ValueError('研究输入已变化，请为新的截止日建立独立研究快照')
 else:path.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 panel,latest,meta,expanded,through=load();nav,actual_holdings=attribution(panel,latest,expanded)
 source=inspect.getsource(daily.select).replace('def select(','def representatives(',1).split('    low=b.sort_values',1)[0]+'    return b,px,breadth\n'
 (OUT/'candidate_definition.py').write_text(source,encoding='utf-8');namespace=daily.__dict__.copy();exec(compile(source,str(OUT/'candidate_definition.py'),'exec'),namespace)
 groups=[];states=[];opportunities=[]
 pxall=panel.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
 entries=sorted(actual_holdings.entry.unique())
 for entry in entries:
  signal=actual_holdings.loc[actual_holdings.entry.eq(entry),'signal'].iloc[0]
  g,px,b=namespace['representatives'](panel,expanded if signal>through else meta,signal)
  low=g.sort_values(['vol20','code']).head(5)
  actual=actual_holdings[actual_holdings.entry.eq(entry)].set_index('code').weight
  original=daily.select(panel,expanded if signal>through else meta,signal);daily.apply_target_weights(original)
  selected={r['code']:r['target_weight'] for r in original['targets']}
  assert set(actual.index)==set(selected) and all(np.isclose(actual[c],w) for c,w in selected.items())
  f=features(pxall,g.code.tolist(),'510300.SH',signal)
  stop=next((pd.Timestamp(d) for d in entries if pd.Timestamp(d)>entry),latest)
  forward=pxall.loc[stop,g.code].to_numpy()/pxall.loc[entry,g.code].to_numpy()-1
  states.append(dict(signal=signal,entry=entry,exit=stop,breadth=b,branch=original['branch'],market20=f['market20'],market60=f['market60'],repair5=f['repair5'],industry_median_next=float(np.median(forward)),industry_width_next=float(np.mean(forward>0)),lowvol_target_next=float(np.mean(pxall.loc[stop,low.code].to_numpy()/pxall.loc[entry,low.code].to_numpy()-1))))
  for (_,r),ret in zip(g.iterrows(),forward):opportunities.append(dict(entry=entry,exit=stop,code=r.code,category=r.category,name=r['name'],future_return=ret,chosen=r.code in selected))
  groups.append(g)
 states=pd.DataFrame(states);states.to_csv(OUT/'monthly_states.csv',index=False,encoding='utf-8-sig');pd.DataFrame(opportunities).to_csv(OUT/'industry_month_opportunities.csv',index=False,encoding='utf-8-sig')
 first=groups[0];rank=first[['code','category','name']].copy();rank['buyhold_price_return']=pxall.loc[latest,rank.code].to_numpy()/pxall.loc[nav.index[0],rank.code].to_numpy()-1
 rank.sort_values('buyhold_price_return',ascending=False).to_csv(OUT/'initial_pool_hindsight_ranking.csv',index=False,encoding='utf-8-sig')
 variants=['dashboard','passive500','no_minimum','zero_cost','half_low','cash_low','rollover_cash','repair_half','low3','momentum5','gold_half','market_buyhold','gold_buyhold']
 codes=sorted(set(pd.concat(groups).code)|{'510300.SH','518880.SH'})
 ids=np.full((len(variants),len(entries),6),-1,dtype=np.int32);weights=np.zeros(ids.shape)
 for j,(entry,g) in enumerate(zip(entries,groups)):
  state=states.iloc[j];actual=actual_holdings[actual_holdings.entry.eq(entry)]
  for s,name in enumerate(variants):
   selected=actual.code.tolist();w=actual.weight.to_numpy().copy();weak=state.breadth<.7
   if weak:
    if name=='half_low':w*=.5
    if name=='cash_low':selected=[];w=[]
    if name=='rollover_cash' and state.market20<0 and state.market60>=0:selected=[];w=[]
    if name=='repair_half' and not state.repair5:w*=.5
    if name=='low3':selected=g.sort_values(['vol20','code']).head(3).code.tolist();w=np.repeat(1/3,3)
    if name=='momentum5':selected=g.sort_values(['return20','vol20','code'],ascending=[False,True,True]).head(5).code.tolist();w=np.repeat(.2,5)
    if name=='gold_half':selected=selected+['518880.SH'];w=np.r_[w*.5,.5]
   if name in ['market_buyhold','gold_buyhold']:
    selected=['510300.SH' if name=='market_buyhold' else '518880.SH'];w=[1.]
   ids[s,j,:len(selected)]=[codes.index(c) for c in selected];weights[s,j,:len(selected)]=w
 dates=nav.index;close,split,rounding,div,pay,divsource=corporate(panel,dates,codes)
 # Validate corporate-action changes on any candidate's possible holding interval.
 af=panel[panel.ts_code.isin(codes)].pivot(index='date',columns='ts_code',values='adj_factor').reindex(index=dates,columns=codes)
 for s in range(len(variants)):
  for j,entry in enumerate(entries):
   stop=entries[j+1] if j+1<len(entries) else latest
   for code in [codes[c] for c in ids[s,j] if c>=0]:
    changes=af.loc[entry:stop,code].diff().abs().gt(1e-9)
    for day in changes.index[changes]:
     assert (code,day.strftime('%Y%m%d')) in SPLITS or len(divsource[divsource.ts_code.eq(code)&divsource.ex_date.eq(day)]),f'Unverified candidate action {code} {day}'
 rates=pd.read_parquet(ROOT/'data/china_cgb_1y.parquet');rates=pd.concat([rates,pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date')
 known=pd.merge_asof(pd.DataFrame({'date':dates}),rates,on='date',direction='backward',allow_exact_matches=False,tolerance=pd.Timedelta(days=14)).set_index('date').yield_pct
 rf=((1+known.shift()/100)**(1/252)-1).to_numpy();market=pxall['510300.SH'].pct_change(fill_method=None).reindex(dates).to_numpy()
 _,sim=passive_setup();rows=[];navs={}
 for capital in [10000,100000]:
  scale=capital/10000;n=len(variants);en=np.repeat(np.array([[dates.get_loc(d) for d in entries]],dtype=np.int32),n,axis=0)
  for s,name in enumerate(variants):
   if name.endswith('buyhold'):en[s,1:]=len(dates)+1+np.arange(len(entries)-1)
  ends=np.repeat(len(dates)-1,n).astype(np.int32);commission=np.tile([.0005,0.],(n,1));minimum=np.repeat(5./scale,n)
  commission[variants.index('zero_cost'),0]=0;minimum[[variants.index('zero_cost'),variants.index('no_minimum')]]=0
  bands=np.full((n,len(entries)),500./scale);bands[[variants.index(x) for x in ['dashboard','no_minimum','zero_cost','market_buyhold','gold_buyhold']]]=0
  result=sim(ids,weights,en,ends,np.zeros(n,dtype=np.int32),commission,minimum,close.ffill().fillna(0).to_numpy()/scale,close.fillna(0).to_numpy()/scale,close.fillna(0).to_numpy()/scale,
   split,rounding,div/scale,pay,bands,np.ones(n,dtype=np.int32),np.ones((n,len(entries),len(codes)),dtype=np.float32),np.zeros(n))
  stats=risk_metrics(*result[:5],dates,ends,rf,market)
  for s,name in enumerate(variants):
   row=stats.iloc[s].to_dict();row.update(variant=name,capital=capital);row['final']*=scale;row['fees']*=scale;rows.append(row)
   navs[f'{capital}_{name}']=pd.Series(result[0][s,:len(dates)]*scale,index=dates)
  if capital==10000:assert np.allclose(result[0][0,:len(dates)],nav,atol=1e-7)
  print('SIMULATED',capital,flush=True)
 metrics=pd.DataFrame(rows);metrics.to_csv(OUT/'candidate_metrics.csv',index=False,encoding='utf-8-sig');pd.DataFrame(navs).to_parquet(OUT/'candidate_nav.parquet')
 checks=dict(attribution_daily_exact=True,dashboard_daily_nav_parity=True,original_monthly_selection_parity=True,candidate_actions_verified=True,
  live_dashboard_and_strategy_files_unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items()),start=str(dates[0].date()),end=str(latest.date()))
 assert checks['live_dashboard_and_strategy_files_unchanged'];(OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
 print(metrics[metrics.capital.eq(10000)][['variant','net_return','sharpe','max_drawdown','fees','orders']].round(5).to_string(index=False),flush=True)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8')
 with threadpool_limits(limits=1):main()
