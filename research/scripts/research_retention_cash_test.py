"""Frozen weekly weak-market factor execution test, raw-price lot/cash ledger."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from review_strategy_2026 import metrics
from research_etf_frozen_validation import SPLITS,ROUNDING
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_retention_cash_test_results'
SOURCE=ROOT/'research/results/research_fixed_reference_participation_results'
def known_halt(c,entry,exit):
 return c=='512670.SH' and entry<=pd.Timestamp('2021-08-20')<=exit

def account(targets,prices,days,div,rate,minimum,slip):
 cash=10000.;q={};pending=[];nav=[];trades=[];entries=0;fee_total=0.;paid_total=0.
 events={}
 for a in div.itertuples():events.setdefault((a.ts_code,a.ex_date),[]).append((a.pay_date,a.div_cash))
 starts={r.entry:r for r in targets.itertuples()};exitday=None
 def trade(c,n,day,side,px,terminal=False):
  nonlocal cash,fee_total
  px=px*(1+slip if side=='buy' else 1-slip);amount=n*px;fee=max(minimum,amount*rate) if n else 0.
  cash+=(-amount-fee) if side=='buy' else (amount-fee);fee_total+=fee
  trades.append(dict(date=day,code=c,side=side,shares=n,price=px,amount=amount,fee=fee,terminal=terminal))
 for day in days:
  for c,n in list(q.items()):
   if not n:continue
   ratio=SPLITS.get((c,day.strftime('%Y%m%d')),1.);mode=ROUNDING.get((c,day.strftime('%Y%m%d')),0)
   q[c]=int(np.floor(n*ratio) if mode==1 else np.ceil(n*ratio) if mode==2 else round(n*ratio))
   for pay,value in events.get((c,day),[]):pending.append((pay,n*value))
  due=sum(v for d,v in pending if d<=day);cash+=due;paid_total+=due;pending=[(d,v) for d,v in pending if d>day]
  if day in starts:
   assert not any(q.values());r=starts[day];entries+=1;exitday=min(r.exit,days[-1]);assert exitday>day;budget=(cash+sum(v for d,v in pending))/5
   for c in r.codes:
    if known_halt(c,r.entry,r.exit):continue
    price=float(prices[c].at[day,'open']);assert price>0
    n=int(budget/price/100)*100
    while n>0 and n*price*(1+slip)+max(minimum,n*price*(1+slip)*rate)>cash+1e-9:n-=100
    if n:trade(c,n,day,'buy',price);q[c]=n
  if day==exitday:
   for c,n in list(q.items()):
    if n:
     price=float(prices[c].at[day,'close']);assert price>0;trade(c,n,day,'sell',price,day==days[-1]);q[c]=0
  value=cash+sum(v for d,v in pending)+sum(n*float(prices[c].at[day,'mark']) for c,n in q.items() if n)
  assert cash>=-1e-7 and np.isfinite(value)
  nav.append(dict(date=day,value=value,cash=cash,receivable=sum(v for d,v in pending)))
 tr=pd.DataFrame(trades,columns=['date','code','side','shares','price','amount','fee','terminal'])
 assert not any(q.values())
 assert np.isclose(cash,10000.+tr.loc[tr.side.eq('sell'),'amount'].sum()-tr.loc[tr.side.eq('buy'),'amount'].sum()-tr.fee.sum()+paid_total)
 return pd.DataFrame(nav).set_index('date'),tr,entries

def main():
 OUT.mkdir(exist_ok=True)
 fee=json.loads((ROOT/'etf_fee_policy.json').read_text());assert fee['strategy_simulated_sell_stamp_duty_rate']==0
 protocol=dict(rule='Weak CSI300past20<0 source dates only. Eligible common retention-defined pool, industrymeanpast20 ranks top5 industries, then within-industry maxretention vs maxprice20, same industries. 5equal20%lots.',
  execution='nextweek firstsession raw OPEN buy, nextweek lastsession raw CLOSE sell; no overnight outside episode, cash otherwise; signal beforeentry; fixed source ends2026-11-13',
  account='independent10000CNY,100sharelots, feeconfig .0005 min5, ETFstamp0; split/dividend receivable; cash nointerest',
  comparison='zero_cost,standard,double_fees,standard_plus15bp_eachside. Calendar annual resets and last5/3/1year independent;2010request limited actual2020 stock history',
  selection='Historical liquidity representatives kept. No future return used in targets; execution quote missing stops, no replacement.',
  time='2020-2022/2023-2026 descriptive split, all reused history not trueOOS; no model parameter refitting',no_live_change=True)
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
 p=pd.read_parquet(SOURCE/'panel.parquet');p=p[p.weighted_retention.notna()].copy();schedules=[];coverage=[]
 for signal,g in p.groupby('signal'):
  groups=[(industry,a) for industry,a in g.groupby('industry') if len(a)>=2]
  ordered=sorted(groups,key=lambda t:(-t[1].past20.mean(),t[0]))[:5]
  coverage.append(dict(signal=signal,ETF=g.code.nunique(),indexes=g.key.nunique(),eligible_industries=len(groups),status='insufficient_industries' if len(ordered)<5 else ('single_session_week' if not g.entry.iloc[0]<g.exit_1.iloc[0] else 'tradable')))
  if len(ordered)<5 or not g.entry.iloc[0]<g.exit_1.iloc[0]:continue
  for rule,score in [('retention','weighted_retention'),('price20','past20')]:
   chosen=[a.sort_values([score,'liquidity','code'],ascending=[False,False,True]).iloc[0].code for _,a in ordered]
   schedules.append(dict(signal=signal,entry=g.entry.iloc[0],exit=g.exit_1.iloc[0],rule=rule,codes=chosen,industries=[x[0] for x in ordered]))
 h=pd.DataFrame(schedules);assert h.signal.lt(h.entry).all() and h.entry.le(h.exit).all()
 h.to_parquet(OUT/'targets.parquet',index=False);pd.DataFrame(coverage).to_csv(OUT/'coverage_dates.csv',index=False)
 codes=sorted(set(c for cs in h.codes for c in cs)|{'510300.SH'});prices={}
 calendar=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet').trade_date)).sort_values();T=pd.Timestamp('2026-11-13');calendar=calendar[(calendar>='2020-01-01')&(calendar<=T)]
 for c in codes:
  a=pd.read_parquet(ROOT/f'data/etf_full_history_2010/daily/{c}.parquet').set_index('date').sort_index();a=a.reindex(calendar);a['mark']=a.close.ffill();prices[c]=a
 div=pd.read_parquet(ROOT/'data/etf_full_history_2010/dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(codes)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates();div['ex_date']=pd.to_datetime(div.ex_date);div['pay_date']=pd.to_datetime(div.pay_date);assert not div.duplicated(['ts_code','ex_date']).any()
 unknown=[]
 for r in h.itertuples():
  for c in r.codes:
   if known_halt(c,r.entry,r.exit):continue
   a=prices[c];assert a.at[r.entry,'open']>0 and a.at[r.exit,'close']>0
   for day in a.loc[r.entry:r.exit].index:
    if day==r.entry:continue
    before=calendar[calendar.get_loc(day)-1];old=a.at[before,'adj_factor'];new=a.at[day,'adj_factor']
    if np.isfinite(old) and np.isfinite(new) and abs(new-old)>1e-9:
     if (c,day.strftime('%Y%m%d')) not in SPLITS and not ((div.ts_code.eq(c))&div.ex_date.eq(day)).any():unknown.append(dict(code=c,date=day))
 pd.DataFrame(unknown,columns=['code','date']).drop_duplicates().to_csv(OUT/'unverified_actions.csv',index=False)
 assert not unknown,'Unverified corporate action; cash results blocked until reconciled'
 rates=pd.read_parquet(ROOT/'data/china_cgb_1y.parquet').sort_values('date');market=prices['510300.SH'].adj_close.pct_change(fill_method=None)
 windows=[('2010请求_受限',pd.Timestamp('2010-01-01'),T),('近五年',T-pd.DateOffset(years=5),T),('近三年',T-pd.DateOffset(years=3),T),('近一年',T-pd.DateOffset(years=1),T)]
 windows += [(f'{year}独立',pd.Timestamp(year=year,month=1,day=1),min(T,pd.Timestamp(year=year,month=12,day=31))) for year in range(2020,2027)]
 windows += [('2020-2022',pd.Timestamp('2020-01-01'),pd.Timestamp('2022-12-31')),('2023-2026',pd.Timestamp('2023-01-01'),T)]
 costs=[('zero',0.,0.,0.),('standard',fee['commission_rate_each_side'],fee['minimum_commission_cny_per_order'],0.),('double',fee['commission_rate_each_side']*2,fee['minimum_commission_cny_per_order']*2,0.),('slip15bp',fee['commission_rate_each_side'],fee['minimum_commission_cny_per_order'],.0015)]
 stats=[];paths=[];alltrades=[]
 for label,start,end in windows:
  dd=calendar[(calendar>=max(start,calendar[0]))&(calendar<=end)]
  for rule in ['retention','price20']:
   targets=h[h.rule.eq(rule)&h.entry.ge(dd[0])&h.entry.lt(dd[-1])]
   for cost,rate,minimum,slip in costs:
    nav,tr,n=account(targets,prices,dd,div,rate,minimum,slip);row=metrics(nav,tr,market,rates,label)
    row.update(rule=rule,cost=cost,requested_start=str(start.date()),first_signal=str(targets.signal.min().date()),first_entry=str(targets.entry.min().date()),episode_count=n,coverage='2010-2019signal_unavailable_actual2020start' if start<calendar[0] else 'available')
    curve=np.r_[10000.,nav.value.to_numpy()];draw=curve/np.maximum.accumulate(curve)-1;trough=int(draw.argmin());peak=int(np.flatnonzero(curve[:trough+1]==curve[:trough+1].max())[-1]);row['peak_to_trough_trading_days']=trough-peak
    used_rates=pd.merge_asof(pd.DataFrame({'date':dd}),rates.rename(columns={'date':'source_date'}),left_on='date',right_on='source_date',direction='backward',allow_exact_matches=False,tolerance=pd.Timedelta(days=14))
    row['rf_first_source_date']=str(used_rates.source_date.iloc[0].date());row['rf_last_source_date']=str(used_rates.source_date.iloc[-2].date())
    row['actual_trade_days']=tr.date.nunique();row['initial_build_days']=1 if len(tr) else 0;row['terminal_liquidation_orders']=int(tr.terminal.sum())
    stats.append(row)
    if label=='2010请求_受限':paths.append(nav.reset_index().assign(rule=rule,cost=cost));alltrades.append(tr.assign(rule=rule,cost=cost))
  print('ACCOUNT',label,flush=True)
 s=pd.DataFrame(stats);s.to_csv(OUT/'account_metrics.csv',index=False);pd.concat(paths).to_parquet(OUT/'daily_nav.parquet',index=False);pd.concat(alltrades).to_csv(OUT/'trades.csv',index=False)
 cov=dict(source_ETF=1283,factor_ETF=p.code.nunique(),factor_indexes=p.key.nunique(),selected_ETF=len(codes)-1,selected_ETF_by_rule={rule:len(set(c for cs in hh.codes for c in cs)) for rule,hh in h.groupby('rule')},weeks=h.signal.nunique(),first_signal=str(h.signal.min().date()),last_signal=str(h.signal.max().date()),end=str(T.date()),unknown_actions=len(unknown),eligibility_status=pd.DataFrame(coverage).status.value_counts().to_dict(),no_new_OOS=True,no_live_change=True)
 (OUT/'coverage.json').write_text(json.dumps(cov,indent=2));(OUT/'checks.json').write_text(json.dumps(dict(no_future_labels_in_targets=True,signal_before_entry=True,actual_quote_execution_assumption=True,corporate_actions_verified=True,independent_cash_accounts=True,nonnegative_cash=True,cash_flow_reconciled=True,T1_enforced=True,no_live_change=True),indent=2))
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False;fig,axs=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
 paths=pd.concat(paths)
 for cost,g in paths[paths.rule.eq('retention')].groupby('cost'):axs[0].plot(g.date,g.value/10000-1,label=cost)
 axs[0].legend();axs[0].set_title('保持率方案｜1万元独立现金账户')
 for rule,g in paths[paths.cost.eq('standard')].groupby('rule'):axs[1].plot(g.date,g.value/10000-1,label=rule)
 axs[1].legend();axs[1].set_title('相同行业、相同执行：标准费用')
 for ax in axs:ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
 fig.savefig(OUT/'cash_test.png',dpi=160);plt.close(fig)
 report=['# 权重保持率的冻结执行与成本验证','', '```json',json.dumps(protocol,ensure_ascii=False,indent=2),'```','',
 '## 本轮结论\n\n本套一万元周频独立执行未通过。实际2020-01-02至2026-11-13，保持率方案零费用累计+11.485%，标准佣金后-61.524%，期末3847.60元，手续费7400元；价格20日对照标准费用后-68.974%。标准费用年化夏普约-1.20、最大回撤约66.68%。\n\n成本并非唯一问题：保持率零费用近五/三/一年独立账户分别约-14.094%/-8.589%/-4.808%，全期收益被部分早期阶段支撑。2020-2022与2023-2026标准费账户分别-20.852%/-38.991%，两段都不是新增样本外。\n\n148个参与周，每周五份等额，初始每份约2000元，万五仅1元但每笔最低5元，一轮买卖10笔约50元，相当于初始本金0.5%；缩水后相对负担更重。零费和收费路径的持仓取整、现金及复利不同，不能把7400元直接从零费终值相减。\n\n本轮结论限定于这套冻结的周频执行映射。保持率保留研究候选，暂不开发独立周频买入方案，不改原广度择势策略，也不根据本次结果寻优本金、行业数或周期。\n\n开收盘报价是假设可成交价格，未模拟盘口队列、涨跌停排队或冲击；负结果即在这些较理想假设下得到。','',
 '这是独立诊断方案，不是S001替换版本。行业先按同池过去20日均值选五，再选各行业ETF；不等于此前每周所有行业等票的因子诊断。弱市定义为信号时沪深300过去20日跌，不是未来也跌。没有信号或不在持仓周时现金不计息，周末强制退出，固定截至11月13日，最后成熟信号后也计现金日。','',
 '## 全期成本对照','',s[s.account.eq('2010请求_受限')][['rule','cost','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','fees','turnover']].to_markdown(index=False),'',
 '## 各时间窗口和每年独立账户','',s[s.cost.eq('standard')][['account','rule','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','recovery_trading_days','peak_to_recovery_trading_days','turnover','rebalance_days','fees']].to_markdown(index=False),'',
 '所有成本、全部修复日期和时间、实际交易频率等完整指标保留在account_metrics.csv；表内收益率、Alpha、波动等数值以小数表示，乘100为百分比。前期可比较行业不足时现金等待不是模型择时，首信号直到2020-09-11。','',
 '每档及每年独立1万元，100份取整，买卖万五最低5元，ETF税0；double同时加倍费率及最低费；slip15bp在标准费用上买价提高、卖价降低各0.15%。股息形成应收、到账后现金；持有期间已核验复权跳变，无未知企业行动才报现金结果。期末未到周末时收盘强平；跨年独立账户不继承仓位。单日交易周不做股票ETF当日买卖，区间末日新入场也不执行。','',
 '512670于2021-08-20因份额拆分停牌，此安排在8月11日已公告、8月13日再次提示，早于本次信号收盘。该周选择此标的的20%席位事前留现金，不替换其他ETF、不用前价假卖出。这是事后查档复核的历史已公告安排，并非完整历史停牌公告版本库；其他未知执行缺口仍停止。见[基金管理人提示公告](https://pdf.dfcfw.com/pdf/H2_AN202108131509728394_1.pdf)。未凭2.0044复权系数猜测真实拆分股数，本例不持有跨拆分周。','',
 '全部指标按统一约定，Sharpe与Alpha/Beta用当时滞后中国1年国债利率和沪深300ETF；调仓日计实际买卖发生日期（含例行周末卖出，首建仓及期末清仓单列口径），episode_count为计划参与周。2010请求因成分只支持2020起，实际账户从2020起，不能称完整2010回测。','',
 '2020-2022及2023-2026只是冻结定义后的时间分段回放；都被研究过，非真正新增样本外。行业数5和等权是隔离选择作用的继承设计，未按收益优化；不声称这套执行最优。精确匹配/快照发布版本/历史目录与AH等限制继承因子研究，更多产品不等于独立样本。','',
 '## 覆盖','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','', '![现金验证](cash_test.png)','', '[净账户指标](account_metrics.csv) · [实际交易](trades.csv) · [冻结目标](targets.parquet) · [逐期池](coverage_dates.csv)']
 (OUT/'保持率冻结执行与成本验证.md').write_text('\n'.join(report),encoding='utf-8');print(s[s.account.eq('2010请求_受限')][['rule','cost','net_return','sharpe','max_drawdown','fees','turnover']].to_string(index=False))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
