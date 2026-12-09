"""Compare frozen monthly and weekly dividend signals within the same cash weeks."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from project_paths import ROOT
from etf_dividend_shadow import shadow_catalog

store = ROOT / 'data/etf_full_history_2010'
updates = ROOT / 'data/etf_daily_updates'
results = ROOT / 'research/results'
out = results / 'research_s003_weekly_volume_results'
out.mkdir(exist_ok=True)
catalog = shadow_catalog(pd.read_parquet(store / 'catalog.parquet'))
monthly = pd.read_csv(results / 'research_s003_timing_placebo_results/现金月统一持有收益.csv',
                      parse_dates=['signal', 'entry'])
known_pool = pd.read_csv(results / 'research_s002_mechanism_challenges_results/机制样本.csv',
                         parse_dates=['signal'])
known_pool = known_pool[known_pool.red]
fields = ['date', 'ts_code', 'close', 'adj_close', 'amount', 'adj_factor']
files = [store / 'daily' / f'{code}.parquet' for code in catalog.index
         if (store / 'daily' / f'{code}.parquet').exists()]
files += sorted((updates / 'expanded_cash').glob('*.parquet')) + sorted(updates.glob('*_prices.parquet'))
bars = pd.concat([pd.read_parquet(file, columns=fields).loc[lambda x: x.ts_code.isin(catalog.index)]
                  for file in files], ignore_index=True).drop_duplicates(['date', 'ts_code'], keep='last')
dates = pd.DatetimeIndex(sorted(set(pd.read_parquet(store / 'daily/510300.SH.parquet', columns=['date']).date)
                                | {pd.Timestamp(f.name[:8]) for f in updates.glob('*_prices.parquet')}))
adj = bars.pivot(index='date', columns='ts_code', values='adj_close').reindex(dates)
amount = bars.pivot(index='date', columns='ts_code', values='amount').reindex(dates)
rows = []
for month in monthly.itertuples():
    period = month.entry.to_period('M')
    cohort = known_pool.loc[known_pool.signal.eq(month.signal), 'code'].tolist()
    assert month.code in cohort
    for boundary in dates[(dates >= month.entry) & (dates.to_period('M') == period)]:
        pos = dates.get_loc(boundary)
        if pos+1 >= len(dates):
            continue
        entry = dates[pos+1]
        if entry.to_period('W') == boundary.to_period('W') or entry.to_period('M') != period:
            continue
        downstream = dates[(dates.to_period('W') > entry.to_period('W')) | (dates.to_period('M') > period)]
        if downstream.empty:
            continue
        exit_day = downstream[0]
        history = amount.loc[:boundary, cohort].tail(60)
        if len(history)!=60 or history.isna().any().any():
            continue
        ratios = history.tail(5).mean() / history.mean()
        gain = adj.at[exit_day, month.code] / adj.at[entry, month.code] - 1
        if not np.isfinite(gain):
            continue
        rows.append(dict(month=str(period), signal=boundary, entry=entry, exit=exit_day, code=month.code,
                         representatives=len(cohort), weekly_trigger=bool(ratios.between(1.2,2).any()),
                         weekly_count=int(ratios.between(1.2,2).sum()), monthly_trigger=month.trigger, gross=gain))
events = pd.DataFrame(rows)
assert not events.duplicated(['month','signal']).any()
events.to_csv(out/'现金期周度同池.csv',index=False,encoding='utf-8-sig')
print(events.groupby('weekly_trigger').gross.agg(['size','mean','median']))
counts = events.groupby('month').weekly_trigger.nunique()
matched = counts[counts.eq(2)].index
paired = events[events.month.isin(matched)].groupby(['month','weekly_trigger']).gross.mean().unstack()
paired['delta']=paired[True]-paired[False]
paired.to_csv(out/'同一现金月周度配对.csv',encoding='utf-8-sig')
print('weeks',len(events),'months',events.month.nunique(),'paired',len(paired),
      'per-month edge',paired.delta.mean(),'wins',paired.delta.gt(0).sum())
if len(paired):
    rng=np.random.default_rng(42)
    weights=paired.delta.to_numpy()
    print('month cluster interval',np.quantile(rng.choice(weights,(10000,len(weights))).mean(axis=1),[.025,.975]))
    print('early',paired[paired.index<'2026-01'].delta.mean(),'recent',paired[paired.index>='2026-06'].delta.mean())
for label,frame in [('全部',events),('早期',events[events.month.lt('2026-01')]),('近期',events[events.month.ge('2026-06')])]:
    print(label,frame.groupby(['monthly_trigger','weekly_trigger']).gross.agg(['size','mean']).to_dict())

from etf_frozen_tracking import rebalance
from etf_validation_engine import risk_metrics

raw = bars.pivot(index='date', columns='ts_code', values='close').reindex(dates)
factor = bars.pivot(index='date', columns='ts_code', values='adj_factor').reindex(dates)
div = pd.read_parquet(store / 'dividends.parquet')
for source, name in [('ex_date', 'ex'), ('pay_date', 'pay')]:
    div[name] = pd.to_datetime(div[source].astype(str).str[:8], format='%Y%m%d', errors='coerce')
div = div[['ts_code', 'ex', 'pay', 'div_cash']].dropna().drop_duplicates()
payments = {key: chunk for key, chunk in div.groupby(['ex','ts_code'])}
fees = {'commission': .0005, 'minimum_commission': 5.}
benchmark_files = [store/'daily/510300.SH.parquet', *sorted(updates.glob('*_prices.parquet'))]
benchmark = pd.concat([pd.read_parquet(file,columns=['date','ts_code','adj_close'])
                       .loc[lambda x:x.ts_code.eq('510300.SH')] for file in benchmark_files])
market = benchmark.drop_duplicates('date',keep='last').set_index('date').adj_close.reindex(dates).pct_change(fill_method=None)
rates_files = [ROOT/'data/china_cgb_1y.parquet',ROOT/'etf_dashboard_backtest_results/rates.parquet']
rates = pd.concat([pd.read_parquet(file) for file in rates_files if file.exists()])
rates = rates.drop_duplicates('date',keep='last').sort_values('date')
starts = [pd.Timestamp('2020-01-01'),pd.Timestamp('2026-06-01'),
          *(dates[-1]-pd.DateOffset(years=years) for years in (1,3,5))]
accounts=[]
schedules={
    '每周放量':events.weekly_trigger,
    '月末放量':events.monthly_trigger,
    '每个可比周':pd.Series(True,index=events.index),
}
for label,active in schedules.items():
    decisions={day:{} for day in events.exit}
    decisions.update({x.entry:{x.code:1.} if active.iloc[x.Index] else {} for x in events.itertuples()})
    for requested_start in starts:
        # Each test starts in cash and uses only weekly entry dates after its start.
        local_events=events[events.entry.ge(requested_start)]
        local_orders=set(local_events.entry)|set(local_events.exit)
        for initial in (10000,100000):
            cash=float(initial)
            positions={}
            receivables=[]
            total_fees=orders=turnover_amount=rebalance_days=0
            curve=[]
            run_dates=dates[dates>=requested_start]
            for day in run_dates:
                for code, shares in positions.items():
                    distribution=payments.get((day,code))
                    if distribution is not None:
                        assert len(distribution)==1
                        receivables.extend((x.pay,shares*x.div_cash) for x in distribution.itertuples())
                    day_index=dates.get_loc(day)
                    previous=factor.iloc[day_index-1][code]
                    current=factor.at[day,code]
                    if pd.notna(previous) and pd.notna(current) and not np.isclose(previous,current,rtol=0,atol=1e-9) and distribution is None:
                        raise ValueError(f'Unverified corporate action {code} {day.date()}')
                cash+=sum(amount for due,amount in receivables if due<=day)
                receivables=[(due,amount) for due,amount in receivables if due>day]
                if day in local_orders:
                    cash,positions,fills=rebalance(cash,positions,raw.loc[day].to_dict(),decisions[day],fees)
                    total_fees+=sum(fill['commission'] for fill in fills)
                    orders+=len(fills)
                    turnover_amount+=sum(abs(fill['shares'])*fill['price'] for fill in fills)
                    rebalance_days+=int(bool(fills) and day!=run_dates[0])
                balance=cash+sum(raw.at[day,code]*shares for code,shares in positions.items())+sum(amount for _,amount in receivables)
                assert np.isfinite(balance)
                curve.append(balance)
            known=pd.merge_asof(pd.DataFrame({'date':run_dates}),rates,on='date',
                                direction='backward',tolerance=pd.Timedelta(days=14)).yield_pct
            rf=((1+known.shift()/100)**(1/252)-1).to_numpy()
            with np.errstate(divide='ignore',invalid='ignore'):
                stats=risk_metrics(np.asarray(curve)[None,:],np.array([total_fees]),np.array([turnover_amount]),
                                   np.array([orders]),np.array([rebalance_days]),run_dates,
                                   np.array([len(curve)-1]),rf,market.reindex(run_dates).to_numpy(),initial=initial).iloc[0]
            accounts.append(dict(rule=label,requested_start=str(requested_start.date()),capital=initial,
                                 rf_complete=np.isfinite(rf[1:]).all(),**stats.to_dict()))
account_frame=pd.DataFrame(accounts)
account_frame.to_csv(out/'周度现金分支双本金账户.csv',index=False,encoding='utf-8-sig')
print(account_frame.to_string(index=False))
