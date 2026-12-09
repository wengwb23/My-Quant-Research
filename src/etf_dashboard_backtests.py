"""Four independent dashboard windows, isolated from frozen forward accounting."""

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
import sys,json,importlib.util
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from etf_validation_engine import simulate
from research_etf_frozen_validation import SPLITS,ROUNDING

ROOT=PROJECT_ROOT;OUT=ROOT/'etf_dashboard_backtest_results';STORE=ROOT/'data/etf_full_history_2010'

def prepare(live=None,opens=None,latest=None):
 from etf_daily_review import select,apply_target_weights
 OUT.mkdir(exist_ok=True)
 meta=pd.read_parquet(ROOT/'data/etf_broad_validation/selected_metadata.parquet').set_index('ts_code')
 original_meta=meta.copy()
 expansion=ROOT/'data/etf_broad_validation/coverage_expansion'
 if live is not None and (expansion/'metadata.parquet').exists():meta=pd.concat([meta,pd.read_parquet(expansion/'metadata.parquet').set_index('ts_code')])
 dates=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(STORE/'trade_calendar.parquet').query('is_open==1').cal_date)).sort_values()
 stored_end=pd.Timestamp(json.loads((STORE/'manifest.json').read_text())['last_quote']);end=pd.Timestamp(latest) if latest is not None else stored_end
 if opens is not None:dates=dates.union(pd.DatetimeIndex(opens)).sort_values()
 dates=dates[dates<=end];pd.DataFrame({'cal_date':dates.strftime('%Y%m%d'),'is_open':1}).to_parquet(OUT/'calendar.parquet',index=False)
 parts=[]
 for code in meta.index:
  path=STORE/'daily'/f'{code}.parquet'
  if path.exists():parts.append(pd.read_parquet(path))
 panel=pd.concat(parts,ignore_index=True);panel['date']=pd.to_datetime(panel.date)
 if live is not None:panel=pd.concat([panel,live[live.date.gt(stored_end)&live.date.le(end)&live.ts_code.isin(meta.index)]],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
 shares=panel.pivot(index='date',columns='ts_code',values='fd_share').reindex(dates)
 prior=shares.ffill().shift();positions=pd.DataFrame(np.where(shares.notna(),np.arange(len(dates))[:,None],np.nan),index=dates,columns=shares.columns).ffill().shift()
 prior=prior.where(np.arange(len(dates))[:,None]-positions.to_numpy()<=5)
 vol=panel.pivot(index='date',columns='ts_code',values='vol').reindex_like(shares)
 turn=(vol/prior).stack().rename('turnover_quality_proxy_pct').rename_axis(['date','ts_code']).reset_index()
 panel=panel.drop(columns=['turnover_quality_proxy_pct'],errors='ignore').merge(turn,on=['date','ts_code'],how='left')
 if live is not None and 'turnover_quality_proxy_pct' in live:
  observed=live[['date','ts_code','turnover_quality_proxy_pct']].rename(columns={'turnover_quality_proxy_pct':'observed_turn'})
  panel=panel.merge(observed,on=['date','ts_code'],how='left');mask=panel.date.gt(stored_end)
  panel.loc[mask,'turnover_quality_proxy_pct']=panel.loc[mask,'observed_turn'].combine_first(panel.loc[mask,'turnover_quality_proxy_pct'])
 monthends=dates.to_series().groupby(dates.to_period('M')).last();rows=[];holds=[]
 with threadpool_limits(limits=1):
  for j,signal in enumerate(monthends):
   following=dates[dates>signal]
   if not len(following):continue
   entry=following[0]
   # Do not treat the final incomplete month as a completed signal.
   if signal.to_period('M')==end.to_period('M'):continue
   sample=panel[panel.date.le(signal)&panel.date.ge(dates[max(0,dates.get_loc(signal)-252)])]
   try:
    if not {'510300.SH','510500.SH'}.issubset(set(sample.ts_code)):raise ValueError('Two benchmark ETFs not yet available')
    active_meta=meta if signal>stored_end else original_meta
    target=select(sample,active_meta,signal);apply_target_weights(target);reason='ok'
    holds.extend(dict(entry=entry,signal=signal,code=x['code'],weight=x['target_weight']) for x in target['targets'])
    breadth=target['breadth']
   except ValueError as exc:reason=str(exc);breadth=np.nan
   rows.append(dict(signal=signal,entry=entry,status=reason,breadth=breadth))
   if j%24==0:print('SIGNALS',j,str(signal.date()),reason,flush=True)
 pd.DataFrame(rows).to_parquet(OUT/'months.parquet',index=False);pd.DataFrame(holds).to_parquet(OUT/'holdings.parquet',index=False)
 chosen=sorted(set(x['code'] for x in holds)|{'510300.SH'})
 panel[panel.ts_code.isin(chosen)].to_parquet(OUT/'prices.parquet',index=False)
 (OUT/'codes.json').write_text(json.dumps(chosen),encoding='utf-8')
 print('PREPARED',len(holds),len(chosen),flush=True)

def run():
 OUT.mkdir(exist_ok=True)
 months=pd.read_parquet(OUT/'months.parquet');h=pd.read_parquet(OUT/'holdings.parquet');p=pd.read_parquet(OUT/'prices.parquet');codes=json.loads((OUT/'codes.json').read_text())
 calendar_path=OUT/'calendar.parquet' if (OUT/'calendar.parquet').exists() else STORE/'trade_calendar.parquet'
 calendar=pd.read_parquet(calendar_path);dates=pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.is_open.astype(int).eq(1),'cal_date'])).sort_values()
 end=pd.Timestamp(p.date.max());dates=dates[dates<=end]
 close=p.pivot(index='date',columns='ts_code',values='close').reindex(index=dates,columns=codes);opening=p.pivot(index='date',columns='ts_code',values='open').reindex_like(close)
 af=p.pivot(index='date',columns='ts_code',values='adj_factor').reindex_like(close)
 split=np.ones(close.shape);rounding=np.zeros(close.shape,dtype=np.int32);dv=np.zeros(close.shape);pay=np.full(close.shape,-1,dtype=np.int32)
 dividends=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash'])
 dividends=dividends[dividends.ts_code.isin(codes)]
 dividends=dividends[['ts_code','ex_date','pay_date','div_cash']].drop_duplicates()
 assert not dividends.duplicated(['ts_code','ex_date']).any()
 known=set()
 for r in dividends.itertuples():
  d=pd.Timestamp(r.ex_date)
  if r.ts_code in codes and d in dates:
   i=dates.get_loc(d);c=codes.index(r.ts_code);dv[i,c]=r.div_cash;pay[i,c]=dates.searchsorted(pd.Timestamp(r.pay_date));known.add((r.ts_code,d.strftime('%Y%m%d')))
 for (c,day),ratio in SPLITS.items():
  d=pd.Timestamp(day)
  if c in codes and d in dates:split[dates.get_loc(d),codes.index(c)]=ratio;rounding[dates.get_loc(d),codes.index(c)]=ROUNDING.get((c,day),0)
 # Only corporate actions on an actually held interval need execution reconciliation.
 unresolved=[]
 for row in h.itertuples():
  nexts=months.entry[months.entry>row.entry];stop=nexts.iloc[0] if len(nexts) else end
  series=af[row.code].loc[row.entry:stop];changes=series.diff().abs().gt(1e-9)
  for d in series.index[changes]:
   key=(row.code,d.strftime('%Y%m%d'))
   if key not in known and key not in SPLITS:unresolved.append(dict(code=row.code,date=str(d.date()),ratio=float(series.at[d]/series.shift().at[d])))
 pd.DataFrame(unresolved).to_csv(OUT/'unverified_actions.csv',index=False)
 if unresolved:raise ValueError(f'{len(unresolved)} held corporate actions need verification; see unverified_actions.csv')
 rates=pd.read_parquet(ROOT/'data/china_cgb_1y.parquet').sort_values('date')
 extra=OUT/'rates.parquet'
 if extra.exists():rates=pd.concat([rates,pd.read_parquet(extra)]).drop_duplicates('date',keep='last').sort_values('date')
 benchmark=p.pivot(index='date',columns='ts_code',values='adj_close')['510300.SH'].reindex(dates).pct_change(fill_method=None)
 summary=[];navs=[]
 for label,years in [('2010年以来',None),('近五年',5),('近三年',3),('近一年',1),('今年以来',0)]:
  request=pd.Timestamp('2010-01-01') if years is None else pd.Timestamp(end.year,1,1) if years==0 else end-pd.DateOffset(years=years)
  offset=int(dates.searchsorted(request));dd=dates[offset:];mm=months[months.entry.ge(dd[0])].copy()
  ids=np.full((1,len(mm),5),-1,dtype=np.int32);weights=np.zeros(ids.shape)
  for j,r in enumerate(mm.itertuples()):
   selected=h[h.entry.eq(r.entry)]
   ids[0,j,:len(selected)]=[codes.index(c) for c in selected.code];weights[0,j,:len(selected)]=selected.weight
  entries=np.array([[dd.get_loc(x) for x in mm.entry]],dtype=np.int32);ends=np.array([len(dd)-1],dtype=np.int32)
  sp=pay[offset:].copy();sp[sp>=0]-=offset
  result=simulate(ids,weights,entries,ends,np.array([0],dtype=np.int32),np.array([[.0005,0.]]),np.array([5.]),
   close.ffill().fillna(0).to_numpy()[offset:],opening.fillna(0).to_numpy()[offset:],close.fillna(0).to_numpy()[offset:],split[offset:],rounding[offset:],dv[offset:],sp)
  values=result[0][0];assert np.isfinite(values).all()
  returns=pd.Series(values,index=dd).pct_change();knownrf=pd.merge_asof(pd.DataFrame({'date':dd}),rates,on='date',direction='backward',allow_exact_matches=False,tolerance=pd.Timedelta(days=14)).set_index('date').yield_pct
  rf=(1+knownrf.shift()/100)**(1/252)-1;excess=returns-rf;valid=pd.concat([excess.rename('y'),(benchmark.reindex(dd)-rf).rename('x')],axis=1).dropna()
  beta,alpha=np.polyfit(valid.x,valid.y,1) if len(valid)>2 else (np.nan,np.nan)
  curve=np.r_[10000.,values];draw=curve/np.maximum.accumulate(curve)-1;trough=int(draw.argmin());peak=int(np.flatnonzero(curve[:trough+1]==curve[:trough+1].max())[-1]);hits=np.flatnonzero(curve[trough+1:]>=curve[peak])
  active=h[h.entry.ge(dd[0])];first=active.entry.min()
  uncovered=mm[mm.status.ne('ok')&mm.entry.ge(first)] if pd.notna(first) else mm
  summary.append(dict(window=label,requested_start=str(request.date()),start=str(dd[0].date()),end=str(end.date()),first_trade=str(first.date()) if pd.notna(first) else None,
   coverage_status='limited' if len(uncovered) else 'available',unavailable_signal_months_after_first_trade=len(uncovered),
   final=values[-1],net_return=values[-1]/10000-1,cagr=(values[-1]/10000)**(365.25/(end-dd[0]).days)-1,volatility=returns.std()*np.sqrt(252),
   sharpe=excess.mean()/excess.std()*np.sqrt(252) if excess.notna().sum()==len(dd)-1 else np.nan,rf_observations=int(excess.notna().sum()),expected_days=len(dd)-1,
   alpha=alpha*252,beta=beta,alpha_beta_observations=len(valid),alpha_beta_start=str(valid.index.min().date()) if len(valid) else None,
   max_drawdown=draw[trough],drawdown_peak_date=str(dd[max(0,peak-1)].date()),drawdown_trough_date=str(dd[max(0,trough-1)].date()),
   recovery_date=str(dd[trough+hits[0]].date()) if len(hits) else None,
   peak_to_trough_trading_days=trough-peak,recovery_trading_days=int(hits[0]+1) if len(hits) else None,
   peak_to_recovery_trading_days=int(trough-peak+hits[0]+1) if len(hits) else None,
   unrecovered_observation_days=int(len(curve)-1-trough) if not len(hits) else None,
   turnover=result[2][0]/(2*values.mean()),rebalance_days=int(result[4][0]),fees=result[1][0],orders=int(result[3][0])))
  navs.extend(dict(window=label,date=d,value=v) for d,v in zip(dd,values))
 frame=pd.DataFrame(summary);frame[frame.window.eq('今年以来')].to_json(OUT/'year_to_date.json',orient='records',force_ascii=False,indent=2)
 frame[frame.window.ne('今年以来')].to_json(OUT/'summary.json',orient='records',force_ascii=False,indent=2)
 frame.to_csv(OUT/'summary.csv',index=False,encoding='utf-8-sig');pd.DataFrame(navs).to_parquet(OUT/'daily_nav.parquet',index=False)
 print(pd.DataFrame(summary).to_string(index=False),flush=True)

def ensure(live,opens,latest):
 """Refresh research cache; failure leaves a dated cache and an explicit UI notice."""
 import traceback
 OUT.mkdir(exist_ok=True)
 try:
  summary=OUT/'summary.json';latest=pd.Timestamp(latest)
  if summary.exists():
   records=json.loads(summary.read_text(encoding='utf-8'))
   if len(records)==4 and all(pd.Timestamp(x['end'])==latest for x in records) and (OUT/'year_to_date.json').exists():return
  if not (OUT/'months.parquet').exists() or latest.to_period('M')>pd.read_parquet(OUT/'months.parquet').entry.max().to_period('M'):
   prepare(live,opens,latest)
  else:
   p=pd.read_parquet(OUT/'prices.parquet');codes=json.loads((OUT/'codes.json').read_text())
   extra=live[live.ts_code.isin(codes)&live.date.gt(p.date.max())&live.date.le(latest)]
   pd.concat([p,extra],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last').to_parquet(OUT/'prices.parquet',index=False)
   days=pd.DatetimeIndex(opens);days=days[days<=latest].union(pd.DatetimeIndex(p.date.unique())).sort_values()
   pd.DataFrame({'cal_date':days.strftime('%Y%m%d'),'is_open':1}).to_parquet(OUT/'calendar.parquet',index=False)
  from download_dashboard_rates import main as rates
  rates(latest)
  run()
  if (OUT/'refresh_error.json').exists():(OUT/'refresh_error.json').unlink()
 except Exception as exc:
  (OUT/'refresh_error.json').write_text(json.dumps({'requested_end':str(latest.date()),'message':str(exc)},ensure_ascii=False,indent=2),encoding='utf-8')
  print('Dashboard backtest cache not refreshed:',str(exc),flush=True)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8')
 if sys.argv[1]=='prepare':prepare()
 else:run()
