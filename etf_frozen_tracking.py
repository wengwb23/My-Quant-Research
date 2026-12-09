"""Append-only, precommitted paper tracking; never sends brokerage orders."""
import hashlib,importlib.util,json
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
FOLDER=ROOT/'etf_frozen_forward'


def canonical(value):
 return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


def sha(path):
 return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path,value):
 path.parent.mkdir(parents=True,exist_ok=True)
 temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)


def append_record(path,payload):
 """Existing records are immutable; hashes detect edits, not independent timestamp certification."""
 if path.exists():return json.loads(path.read_text(encoding='utf-8'))
 value={**payload,'sha256':hashlib.sha256(canonical(payload).encode('utf-8')).hexdigest()}
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
 return value


def verified_records(folder):
 records=[]
 for path in sorted(folder.glob('*.json')):
  r=json.loads(path.read_text(encoding='utf-8'));body={k:v for k,v in r.items() if k!='sha256'}
  if r['sha256']!=hashlib.sha256(canonical(body).encode('utf-8')).hexdigest():raise ValueError(f'Frozen record was edited: {path.name}')
  records.append(r)
 return records


def admissible(signal,entry,observed_at,first_month):
 observed=pd.Timestamp(observed_at)
 if observed.tzinfo is not None:observed=observed.tz_convert('Asia/Shanghai').tz_localize(None)
 return (pd.Timestamp(entry).to_period('M')>=pd.Period(first_month,'M')
         and pd.Timestamp(signal)<pd.Timestamp(entry)
         and observed<pd.Timestamp(entry)+pd.Timedelta(hours=15))


def rebalance(cash,positions,prices,targets,manifest):
 """Same 100-share lots, buy priority, minimum fee and sell-before-buy as frozen backtest."""
 positions=positions.copy();fills=[]
 codes=sorted(set(positions)|set(targets))
 if any(c not in prices or not prices[c]>0 for c in codes):raise ValueError('Missing genuine execution close; paper execution blocked')
 equity=cash+sum(n*prices[c] for c,n in positions.items())
 desired={c:int(equity*w/prices[c]/100+1e-10)*100 for c,w in targets.items()}
 def fill(code,n):
  nonlocal cash
  price=float(prices[code]);fee=max(manifest['minimum_commission'],abs(n)*price*manifest['commission'])
  cash-=n*price+fee
  positions[code]=positions.get(code,0)+n
  fills.append(dict(code=code,shares=int(n),price=price,commission=fee,stamp_duty=0.))
 for c in sorted(positions):
  n=desired.get(c,0)-positions[c]
  if n<0:fill(c,n)
 for c in sorted(targets):
  n=((desired[c]-positions.get(c,0))//100)*100
  while n>0 and n*prices[c]+max(manifest['minimum_commission'],n*prices[c]*manifest['commission'])>cash+1e-8:n-=100
  if n>0:fill(c,n)
 if cash<-.000001:raise ValueError('Invalid negative paper cash')
 return cash,{c:int(n) for c,n in positions.items() if n},fills


def risk_status(records,panel):
 values=pd.Series({pd.Timestamp(r['date']):r['nav'] for r in records}).sort_index()
 status=dict(net_return=float(values.iloc[-1]/10000-1))
 curve=np.r_[10000.,values.to_numpy()];dd=curve/np.maximum.accumulate(curve)-1
 trough=int(dd.argmin());peak=int(np.flatnonzero(curve[:trough+1]==curve[:trough+1].max())[-1])
 hits=np.flatnonzero(curve[trough+1:]>=curve[peak])
 status.update(max_drawdown=float(dd[trough]),recovery_trading_days=int(hits[0]+1) if len(hits) else None,
               turnover=sum(abs(f['shares'])*f['price'] for r in records for f in r['fills'])/(2*values.mean()),
               rebalance_days=sum(bool(r['fills']) for r in records[1:]))
 if len(values)<2:return {**status,'risk_metrics_status':'insufficient_observations'}
 status['cagr']=float((values.iloc[-1]/10000)**(365.25/max(1,(values.index[-1]-values.index[0]).days))-1)
 returns=values.pct_change(fill_method=None)
 status['volatility']=float(returns.std()*np.sqrt(252))
 path=FOLDER/'china_cgb_1y.parquet'
 if not path.exists():
  pd.read_parquet(ROOT/'data/china_cgb_1y.parquet').to_parquet(path,index=False)
 rates=pd.read_parquet(path).sort_values('date')
 if rates.date.max()<values.index[-1]-pd.Timedelta(days=7):
  # Retrieve actual ChinaBond observations; never substitute a zero risk-free rate.
  import research_etf_annual_risk_cgb as source
  prior_target=source.YIELDS;extra=FOLDER/'rates_new.parquet'
  try:
   source.YIELDS=extra
   source.download(rates.date.max()+pd.Timedelta(days=1),values.index[-1])
   rates=pd.concat([rates,pd.read_parquet(extra)],ignore_index=True).drop_duplicates('date',keep='last').sort_values('date')
   rates.to_parquet(path,index=False)
  except Exception:
   return {**status,'risk_metrics_status':'risk_free_update_unavailable'}
  finally:source.YIELDS=prior_target
 known=pd.merge_asof(pd.DataFrame({'date':values.index}),rates,on='date',direction='backward',allow_exact_matches=False,
                     tolerance=pd.Timedelta(days=14)).set_index('date').yield_pct
 rf=(1+known.shift()/100)**(1/252)-1
 market=panel[panel.ts_code.eq('510300.SH')].drop_duplicates('date',keep='last').set_index('date').adj_close.reindex(values.index).pct_change(fill_method=None)
 d=pd.DataFrame({'strategy':returns,'market':market,'rf':rf}).dropna()
 if len(d)!=len(values)-1:return {**status,'risk_metrics_status':'incomplete_risk_inputs'}
 excess=d.strategy-d.rf;x=d.market-d.rf
 if len(d)<3 or x.std()==0 or excess.std()==0:return {**status,'risk_metrics_status':'insufficient_observations'}
 beta,alpha=np.polyfit(x,excess,1)
 status.update(sharpe=float(excess.mean()/excess.std()*np.sqrt(252)),alpha=float(alpha*252),beta=float(beta),
               risk_metrics_status='available')
 return status


def _track(panel,opens,latest,observed_at,api=None):
 manifest=json.loads((FOLDER/'manifest.json').read_text(encoding='utf-8'))
 snapshot=FOLDER/'snapshot'
 if manifest.get('accounting_sha256') and sha(Path(__file__))!=manifest['accounting_sha256']:
  raise ValueError('Frozen paper-account implementation changed; restore it or register a new version')
 for name,expected in manifest['source_hashes'].items():
  if sha(snapshot/name)!=expected:raise ValueError('Frozen source snapshot hash mismatch: '+name)
 if sha(snapshot/'frozen_selection.py')!=manifest['kernel_sha256'] or sha(snapshot/'metadata.parquet')!=manifest['metadata_sha256']:
  raise ValueError('Frozen selection or catalog hash mismatch')
 policy=json.loads((snapshot/'etf_fee_policy.json').read_text(encoding='utf-8-sig'))
 if (manifest['capital']!=10000 or manifest['commission']!=policy['commission_rate_each_side']
     or manifest['minimum_commission']!=policy['minimum_commission_cny_per_order'] or manifest['etf_stamp_duty']!=0):
  raise ValueError('Frozen account assumptions were changed')
 spec=importlib.util.spec_from_file_location('frozen_selection_v1',snapshot/'frozen_selection.py')
 kernel=importlib.util.module_from_spec(spec);spec.loader.exec_module(kernel)
 meta=pd.read_parquet(snapshot/'metadata.parquet').set_index('ts_code')
 panel=panel[panel.ts_code.isin(meta.index)].drop_duplicates(['date','ts_code'],keep='last')
 plans=verified_records(FOLDER/'signals')
 for i,p in enumerate(plans):
  prior=plans[i-1]['sha256'] if i else manifest['kernel_sha256']
  input_path=FOLDER/'inputs'/(p['signal_date'].replace('-','')+'.parquet')
  if p['previous_signal_hash']!=prior or sha(input_path)!=p['input_sha256']:
   raise ValueError('Frozen signal chain or its input snapshot changed')
 ends=[d for d in opens[opens<=latest] if len(opens[opens>d]) and opens[opens>d][0].month!=d.month]
 if ends:
  signal=ends[-1];entry=opens[opens>signal][0]
  future=opens[opens.to_period('M')==entry.to_period('M')+1]
  if (entry.to_period('M')>=pd.Period(manifest['first_entry_month'],'M') and len(future)
      and not any(p['signal_date']==str(signal.date()) for p in plans)):
   if admissible(signal,entry,observed_at,manifest['first_entry_month']):
    target=kernel.select(panel,meta,signal);kernel.apply_target_weights(target)
    dates=pd.DatetimeIndex(sorted(panel.loc[panel.date.le(signal),'date'].unique()))[-253:]
    data=panel[panel.date.isin(dates)].copy()
    input_path=FOLDER/'inputs'/f'{signal:%Y%m%d}.parquet';input_path.parent.mkdir(parents=True,exist_ok=True)
    if input_path.exists():raise ValueError('Input snapshot already exists without a committed signal')
    data.to_parquet(input_path,index=False)
    plan=append_record(FOLDER/'signals'/f'{signal:%Y%m%d}.json',dict(**target,entry_date=str(entry.date()),
        exit_date=str(future[0].date()),observed_at=str(observed_at),input_sha256=sha(input_path),
        version=manifest['version'],previous_signal_hash=plans[-1]['sha256'] if plans else manifest['kernel_sha256'],
        status='precommitted_paper_signal'))
    plans.append(plan)
   else:
    append_record(FOLDER/'missed'/f'{signal:%Y%m%d}.json',dict(signal_date=str(signal.date()),entry_date=str(entry.date()),
       observed_at=str(observed_at),reason='Signal was not registered before scheduled entry close; no retrospective paper fill'))
 records=verified_records(FOLDER/'ledger')
 for i,row in enumerate(records):
  expected=records[i-1]['sha256'] if i else manifest['kernel_sha256']
  if row['previous_hash']!=expected:raise ValueError('Paper ledger hash-chain mismatch')
 ready=[p for p in plans if pd.Timestamp(p['entry_date'])<=latest]
 if ready:
  first=pd.Timestamp(ready[0]['entry_date'])
  last=pd.Timestamp(records[-1]['date']) if records else first-pd.Timedelta(days=1)
  cash=records[-1]['cash'] if records else float(manifest['capital'])
  positions=records[-1]['positions'].copy() if records else {}
  factors=records[-1]['adj_factors'].copy() if records else {}
  receivables=records[-1]['receivables'].copy() if records else []
  branch=records[-1]['branch'] if records else ''
  for day in opens[(opens>last)&(opens>=first)&(opens<=latest)]:
   quotes=panel[panel.date.eq(day)].set_index('ts_code')
   actions=[]
   for code,n in list(positions.items()):
    if code not in quotes.index:raise ValueError(f'Missing held quote on {day.date()}: {code}')
    new=float(quotes.at[code,'adj_factor']);old=factors.get(code,new)
    if not np.isclose(new,old,rtol=0,atol=1e-10):
     action_file=FOLDER/'verified_corporate_actions.json'
     verified=json.loads(action_file.read_text(encoding='utf-8')) if action_file.exists() else {}
     action=verified.get(f'{code}:{day:%Y%m%d}')
     if action is not None:
      if not action.get('source_url'):raise ValueError('Verified corporate action requires its announcement source')
      shares=n*float(action['ratio'])
      positions[code]=int(np.ceil(shares) if action.get('rounding')=='ceil' else np.floor(shares))
      actions.append(dict(event='verified_split',code=code,ratio=action['ratio'],source_url=action['source_url']))
      continue
     if api is None:raise ValueError('Corporate action requires current dividend data')
     div=api.query('fund_div',ts_code=code)
     event=div[div.ex_date.astype(str).eq(day.strftime('%Y%m%d'))].dropna(subset=['pay_date','div_cash'])
     if len(event)!=1:raise ValueError(f'Unverified split or missing dividend: {code} {day.date()}; paper accounting paused')
     row=event.iloc[0];receivables.append(dict(date=str(pd.Timestamp(row.pay_date).date()),amount=n*float(row.div_cash),code=code))
     actions.append(dict(event='dividend_receivable',code=code,amount=n*float(row.div_cash)))
   pending=[]
   for item in receivables:
    if pd.Timestamp(item['date'])<=day:cash+=item['amount']
    else:pending.append(item)
   receivables=pending
   new_plan=next((p for p in plans if p['entry_date']==str(day.date())),None)
   must_exit=any(p['exit_date']==str(day.date()) for p in plans)
   fills=[]
   if new_plan or must_exit:
    targets={t['code']:t['target_weight'] for t in new_plan['targets']} if new_plan else {}
    cash,positions,fills=rebalance(cash,positions,quotes.close.to_dict(),targets,manifest)
    branch=new_plan['branch'] if new_plan else 'cash_after_missing_signal'
   factors={code:float(quotes.at[code,'adj_factor']) for code in positions}
   value=cash+sum(n*float(quotes.at[code,'close']) for code,n in positions.items())+sum(r['amount'] for r in receivables)
   row=append_record(FOLDER/'ledger'/f'{day:%Y%m%d}.json',dict(date=str(day.date()),observed_at=str(observed_at),
       previous_hash=records[-1]['sha256'] if records else manifest['kernel_sha256'],version=manifest['version'],
       cash=cash,positions=positions,adj_factors=factors,receivables=receivables,nav=value,fills=fills,
       corporate_actions=actions,branch=branch,signal_hash=new_plan['sha256'] if new_plan else None))
   records.append(row)
 high=sum(p['branch']=='persistent_strength' and pd.Timestamp(p['entry_date'])<=latest for p in plans)
 result=dict(version=manifest['version'],status='tracking' if records else 'waiting_for_first_precommitted_signal',
             data_date=str(latest.date()),first_entry_month=manifest['first_entry_month'],registered_signals=len(plans),
             high_breadth_entries=high,minimum_high_breadth_entries=manifest['minimum_high_breadth_entries_for_initial_review'],
             report=str(FOLDER/'跟踪说明.md'))
 if records:result.update(risk_status(records,panel))
 atomic(FOLDER/'status.json',result)
 text='# 冻结策略前向模拟跟踪\n\n'
 text+=f"冻结版本：{manifest['version']}；冻结时间：{manifest['frozen_at']}。\n\n"
 text+=f"当前状态：{result['status']}。数据截至{latest.date()}；已登记{len(plans)}个信号，其中已进入{high}个普涨持有区间。\n\n"
 text+='从2026年12月开始接收提前登记的新月度信号。入场收盘前未登记的信号不补作模拟成交；至少积累5个新普涨信号后再做初步评估，届时仍不保证统计结论。\n\n'
 text+='本地哈希链用于检查文件修改，不是第三方时间戳证明。模拟使用约定的收盘成交、整手和费用，不向券商发送委托。冻结目录内的835只已登记ETF保持固定，资格和行业代表随当时数据机械更新；新增代码需另立版本，不能回改本版本。\n\n'
 if records:text+='最新模拟净值：'+f"{records[-1]['nav']:.2f}元。\n\n"
 text+='原11月目标及已经观察过的行情不计为新样本外信号。未知拆分或缺失报价会暂停模拟记账，核实公司行动后继续，不推测份额比例。\n'
 (FOLDER/'跟踪说明.md').write_text(text,encoding='utf-8')
 return result


def track(panel,opens,latest,observed_at,api=None):
 if not (FOLDER/'manifest.json').exists():return {'status':'not_registered'}
 try:return _track(panel,opens,latest,observed_at,api)
 except Exception as error:
  result=dict(status='blocked',reason=str(error),data_date=str(latest.date()))
  atomic(FOLDER/'status.json',result)
  return result
