"""Independent cash-account backtests for the dashboard."""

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
import hashlib,json
from functools import partial
import numpy as np
import pandas as pd
from etf_frozen_tracking import rebalance
from research_etf_frozen_validation import SPLITS,ROUNDING
from etf_validation_engine import risk_metrics
from etf_review_candidate import candidate_target, gold_signal, weekly_exits
from etf_research_execution import rebalance_with_slippage

ROOT=PROJECT_ROOT
OUT=ROOT/'etf_personal_backtest_results'
START=pd.Timestamp('2026-06-01')
HISTORY_START=pd.Timestamp('2020-01-01')
# Verified older actions used by the gold-defense research ledger.
HISTORICAL_SPLITS={
 ('512040.SH','20231011'):2., ('512690.SH','20210517'):2.,
 ('512070.SH','20210913'):3., ('512760.SH','20200910'):2.,
 ('510230.SH','20200817'):5.,
 # Split registered on October 22 while halted. Match doubled shares to October 25's first post-split close.
 ('512890.SH','20211025'):2.,
}

def account_output(start, candidate, capital):
 label='candidate' if candidate else 'original'
 return OUT/(f'{label}_{capital}' if start==START else f'{start:%Y%m%d}_{label}_{capital}')

def ensure(panel,latest, *, gold=None, calendar=None, capital=10000, start=START, signals=None,
           research_output=None, target_transform=None, commission_multiplier=1,
           exclude_recent_research_targets=False, additional_plans=None, reinvest_exits_in_gold=False,
           slippage_bps=0, research_monthly_execution=None, research_weekly_exit_filter=None):
 """Run an independent account from the given start under either strategy."""
 from etf_daily_review import select,apply_target_weights
 latest=pd.Timestamp(latest)
 if latest<start:return None
 candidate=gold is not None
 if (research_monthly_execution is not None or research_weekly_exit_filter is not None) and research_output is None:
  raise ValueError('自定义月度执行或周度退出过滤仅用于独立研究账户')
 if reinvest_exits_in_gold and (not candidate or research_output is None):
  raise ValueError('黄金承接仅用于独立 S002 研究账户')
 if not 0<=slippage_bps<10000 or (slippage_bps and research_output is None):
  raise ValueError('滑点仅用于研究账户且须小于10000个基点')
 out=research_output if research_output is not None else account_output(start,candidate,capital)
 out.mkdir(parents=True,exist_ok=True)
 p=panel[panel.date.between(start-pd.Timedelta(days=460 if exclude_recent_research_targets else 400),latest)].copy()
 files=[Path(__file__),source_path('etf_daily_review.py'),source_path('etf_strategy_weights.py'),ROOT/'data/etf_broad_validation/selected_metadata.parquet',ROOT/'data/etf_full_history_2010/dividends.parquet',ROOT/'data/china_cgb_1y.parquet',source_path('etf_review_candidate.py')]
 for extra in [ROOT/'data/etf_broad_validation/coverage_expansion/metadata.parquet',ROOT/'etf_dashboard_backtest_results/rates.parquet']:
  if extra.exists():files.append(extra)
 digest=hashlib.sha256()
 for path in [*files,source_path('etf_validation_engine.py')]:digest.update(path.read_bytes())
 cols=['date','ts_code','close','adj_factor','adj_close','vol','amount','turnover_quality_proxy_pct']
 digest.update(pd.util.hash_pandas_object(p[cols],index=False).to_numpy().tobytes());digest.update(str(latest).encode())
 if calendar is not None:
  digest.update(pd.DatetimeIndex(calendar).asi8.tobytes())
 if research_output is not None:
  if slippage_bps:
   digest.update(str(slippage_bps).encode())
   digest.update(source_path('etf_research_execution.py').read_bytes())
  digest.update(str(reinvest_exits_in_gold).encode())
  digest.update(str(commission_multiplier).encode())
  digest.update(str(exclude_recent_research_targets).encode())
  for callback in (target_transform, additional_plans, research_monthly_execution, research_weekly_exit_filter):
   if callback is not None:
    fn=callback.func if isinstance(callback,partial) else callback
    digest.update(Path(fn.__code__.co_filename).read_bytes())
 fingerprint=digest.hexdigest();cache=out/'summary.json'
 if cache.exists():
  old=json.loads(cache.read_text(encoding='utf-8'))
  if old.get('fingerprint')==fingerprint:return old
 dates=pd.DatetimeIndex(sorted(p.date.unique()));monthends=dates.to_series().groupby(dates.to_period('M')).last()
 meta=pd.read_parquet(files[3]).set_index('ts_code');expanded=meta
 expansion=ROOT/'data/etf_broad_validation/coverage_expansion';through=None
 if (expansion/'manifest.json').exists():
  through=pd.Timestamp(json.loads((expansion/'manifest.json').read_text(encoding='utf-8'))['history_through'])
  expanded=pd.concat([meta,pd.read_parquet(expansion/'metadata.parquet').set_index('ts_code')])
 plans={};models={};holdings=[]
 signals={} if signals is None else signals
 previous_raw=set()
 for signal in monthends:
  later=dates[dates>signal]
  if not len(later):continue
  entry=later[0]
  needs_warmup=exclude_recent_research_targets and entry.to_period('M')>=start.to_period('M')-1
  active_month=additional_plans is not None and entry.to_period('M')==start.to_period('M')
  if entry<start and not needs_warmup and not active_month:continue
  if entry.to_period('M')!=signal.to_period('M')+1:raise ValueError('个人区间回测缺少月初行情')
  if signal not in signals:
   target=select(p,expanded if through is not None and signal>through else meta,signal,include_betas=True,
                 include_representatives=research_output is not None)
   apply_target_weights(target)
   signals[signal]=target
  target=signals[signal]
  if candidate:
   target=(target_transform or candidate_target)(target,p,gold)
  if exclude_recent_research_targets:
   if target['branch']=='weak_market_industry':
    raw={row['category'] for row in target['targets']}
    target={**target,'targets':[row for row in target['targets'] if row['category'] not in previous_raw]}
    previous_raw=raw
   else:
    previous_raw=set()
  if target.get('research_skip_entry'):
   target={**target,'branch':'cash','targets':[],'research_weekly_exit':False}
  if additional_plans is not None:
   for check,due,rows in additional_plans(target,p,calendar,entry,latest):
    if due>=start:
     plans[due]={r['code']:r['target_weight'] for r in rows}
     holdings.extend(dict(entry=due,signal=check,code=r['code'],weight=r['target_weight']) for r in rows)
  if entry<start:continue
  if target.get('research_delay_entry'):
   if research_output is None or additional_plans is not None or target['branch']!='dividend_research':
    raise ValueError('延后建仓仅用于红利研究账户')
   plans[entry]={}
   if len(later)<2 or later[1].to_period('M')!=entry.to_period('M'):
    continue
   entry=later[1]
  models[entry]=target
  plans[entry]={r['code']:r['target_weight'] for r in target['targets']}
  holdings.extend(dict(entry=entry,signal=signal,code=r['code'],weight=r['target_weight']) for r in target['targets'])
 run_dates=dates[dates>=start]
 if not len(run_dates) or (research_output is None and run_dates[0] not in plans):
  raise ValueError(f'回测缺少 {start.date()} 起的首次月初调仓信号')
 codes=sorted(set(c for target in plans.values() for c in target))
 exits={}
 if candidate:
  full_calendar=dates.union(pd.DatetimeIndex(calendar)).sort_values()
  adjusted=p[p.ts_code.isin(codes+['510300.SH','510500.SH'])].pivot(index='date',columns='ts_code',values='adj_close')
  for entry,model in models.items():
   stop=next((d for d in full_calendar if d.to_period('M')>entry.to_period('M')),pd.Timestamp.max)
   weekly=weekly_exits(model,adjusted,full_calendar,entry,stop,latest)
   if research_weekly_exit_filter is not None:
    weekly=research_weekly_exit_filter(model,weekly)
   if model.get('research_first_week_exit'):
    if research_output is None or model['branch']!='dividend_research':
     raise ValueError('固定首周退出仅用于红利研究账户')
    due=next((day for day in full_calendar[full_calendar>entry]
              if day.to_period('W')!=entry.to_period('W')),stop)
    weekly={due:[row['code'] for row in model['targets']]} if due<stop else {}
   if model.get('research_delay_exit'):
    if research_output is None or reinvest_exits_in_gold or model['branch']!='dividend_research':
     raise ValueError('延后退出仅用于独立红利研究账户')
    weekly={
     full_calendar[full_calendar.get_loc(due)+1]: codes_on_exit
     for due,codes_on_exit in weekly.items()
     if full_calendar.get_loc(due)+1<len(full_calendar)
     and full_calendar[full_calendar.get_loc(due)+1]<stop
    }
   for due,codes_on_exit in weekly.items():
    exits.setdefault(due,[]).extend(codes_on_exit)
 gold_after_exit={}
 if reinvest_exits_in_gold:
  gold_prices=p[p.ts_code.isin(gold.index)]
  for due in sorted(set(exits).intersection(run_dates)-set(plans)):
   check=full_calendar[full_calendar.get_loc(due)-1]
   code,r20,r60=gold_signal(gold_prices,gold,check)
   if r20>0 and r60>0:
    gold_after_exit[due]=code
  codes=sorted(set(codes).union(gold_after_exit.values()))
 raw=p[p.ts_code.isin(codes+['510300.SH'])]
 close=raw.pivot(index='date',columns='ts_code',values='close').sort_index()
 af=raw.pivot(index='date',columns='ts_code',values='adj_factor').sort_index()
 mark=close.ffill()
 red_research_codes={row['code'] for model in models.values() if model['branch']=='dividend_research'
                     for row in model['targets']} if research_output is not None else set()
 dividends=pd.read_parquet(ROOT/'data/etf_full_history_2010/dividends.parquet')
 dividends=dividends[dividends.ts_code.isin(codes)].copy()
 for c in ['ex_date','pay_date']:dividends[c]=pd.to_datetime(dividends[c].astype(str).str.replace('-','',regex=False).str[:8],format='%Y%m%d',errors='coerce')
 dividends=dividends.dropna(subset=['ex_date','pay_date','div_cash'])[['ts_code','ex_date','pay_date','div_cash']].drop_duplicates()
 dividends=dividends[~(dividends.ts_code.eq('512390.SH') & dividends.ex_date.eq(pd.Timestamp('2024-06-24')) & np.isclose(dividends.div_cash,.1))]
 if dividends.duplicated(['ts_code','ex_date']).any():raise ValueError('个人回测分红记录重复')
 divmap={(r.ts_code,r.ex_date):r for r in dividends.itertuples()}
 cash=float(capital);positions={};pending={};receivable=0.;fee_total=0.;amount=0.;orders=0;rebals=0;ledger=[];trades=[]
 def execute(cash,positions,prices,targets,fees):
  if slippage_bps:
   return rebalance_with_slippage(cash,positions,prices,targets,fees,slippage_bps)
  return rebalance(cash,positions,prices,targets,fees)
 for day in run_dates:
  for code,n in list(positions.items()):
   action=(code,day.strftime('%Y%m%d'));ratio=SPLITS.get(action,HISTORICAL_SPLITS.get(action,1.));div=divmap.get((code,day))
   index=af.index.get_loc(day);previous=af.iloc[index-1][code] if index else np.nan
   if np.isfinite(previous) and abs(af.at[day,code]-previous)>1e-9 and ratio==1 and div is None:raise ValueError(f'个人回测需核对公司行动：{code} {day.date()}')
   if ratio!=1:
    exact=n*ratio;rule=ROUNDING.get(action,0);positions[code]=int(np.floor(exact) if rule==1 else np.ceil(exact) if rule==2 else round(exact))
   if div is not None:
    value=n*float(div.div_cash);receivable+=value;pending[div.pay_date]=pending.get(div.pay_date,0.)+value
  paid=sum(value for date,value in pending.items() if date<=day);cash+=paid;receivable-=paid;pending={date:v for date,v in pending.items() if date>day}
  if day in plans or day in exits:
   fees={'commission':.0005*commission_multiplier,'minimum_commission':5.*commission_multiplier}
   prices=close.loc[day].to_dict()
   if day in plans:
    if research_monthly_execution is None:
     cash,positions,fills=execute(cash,positions,prices,plans[day],fees)
    else:
     cash,positions,fills=research_monthly_execution(day,cash,positions,prices,plans[day],fees,slippage_bps)
   else:
    exiting={code:positions[code] for code in exits[day] if code in positions}
    cash_before_exit=cash
    cash,_,fills=execute(cash,exiting,prices,{},fees)
    for code in exiting:
     del positions[code]
    gold_code=gold_after_exit.get(day)
    proceeds=cash-cash_before_exit
    if gold_code and proceeds>0:
     if not prices.get(gold_code,np.nan)>0:
      raise ValueError(f'黄金承接缺少成交报价：{gold_code} {day.date()}')
     residual,bought,gold_fills=execute(proceeds,{},prices,{gold_code:1.},fees)
     cash=cash_before_exit+residual
     if gold_code in bought:
      positions[gold_code]=positions.get(gold_code,0)+bought[gold_code]
     fills.extend({**fill,'event':'gold_after_exit'} for fill in gold_fills)
   if day!=run_dates[0] and fills:rebals+=1
   for fill in fills:
    fee_total+=fill['commission'];amount+=abs(fill['shares'])*fill['price'];orders+=1
    trades.append(dict(date=day,rule='tilt_500',code=fill['code'],event=fill.get('event','trade'),signed_shares=fill['shares'],price_or_action_cash=fill['price'],fee=fill['commission'],stamp_duty=0.))
  value=cash+receivable+sum(n*mark.at[day,c] for c,n in positions.items())
  if day==latest and candidate and any(c in gold.index and not close.at[day,c]>0 for c in positions):
   raise ValueError('期末黄金持仓缺少当日原始收盘价')
  if day==latest and any(c in red_research_codes and not close.at[day,c]>0 for c in positions):
   raise ValueError('期末研究红利持仓缺少当日原始收盘价')
  if not np.isfinite(value):raise ValueError('个人回测净值不完整')
  ledger.append(dict(date=day,rule='tilt_500',value=value,cash=cash,receivable=receivable))
 nav=pd.DataFrame(ledger)
 rates=pd.read_parquet(ROOT/'data/china_cgb_1y.parquet');extra=ROOT/'etf_dashboard_backtest_results/rates.parquet'
 if extra.exists():rates=pd.concat([rates,pd.read_parquet(extra)]).drop_duplicates('date',keep='last')
 known=pd.merge_asof(pd.DataFrame({'date':run_dates}),rates.sort_values('date'),on='date',direction='backward',tolerance=pd.Timedelta(days=14)).set_index('date').yield_pct
 rf=((1+known.shift()/100)**(1/252)-1).to_numpy()
 market=p[p.ts_code.eq('510300.SH')].set_index('date').adj_close.sort_index().pct_change(fill_method=None).reindex(run_dates).to_numpy()
 with np.errstate(divide='ignore',invalid='ignore'):
  stats=risk_metrics(nav.value.to_numpy()[None,:],np.array([fee_total]),np.array([amount]),np.array([orders]),np.array([rebals]),run_dates,np.array([len(run_dates)-1]),rf,market,initial=capital).iloc[0].to_dict()
 stats['rf_complete']=bool(np.isfinite(rf[1:]).all())
 stats={k:None if pd.isna(v) else v.item() if isinstance(v,np.generic) else v for k,v in stats.items()}
 stats.update(fingerprint=fingerprint,initial=capital,requested_start=str(start.date()),stamp_duty=0.,observations=max(0,len(nav)-1),expected=max(0,len(nav)-1),terminal_liquidation=False)
 for name,frame in [('daily_nav',nav),('trades',pd.DataFrame(trades)),('holdings',pd.DataFrame(holdings))]:
  temporary=out/f'{name}.tmp';frame.to_parquet(temporary,index=False);temporary.replace(out/f'{name}.parquet')
 temporary=out/'summary.tmp';temporary.write_text(json.dumps(stats,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');temporary.replace(cache)
 return stats
