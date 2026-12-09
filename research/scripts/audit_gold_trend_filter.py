"""Frozen ablation: same stock budget, gold complement with/without trend filter."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from review_strategy_2026 import ledger,metrics
from research_etf_frozen_validation import SPLITS

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/audit_low_breadth_gold_sources_results'
SOURCE=ROOT/'research/results/research_low_breadth_gold_reentry_results'
STORE=ROOT/'data/etf_full_history_2010'


def main():
    OUT.mkdir(exist_ok=True)
    gold=pd.read_csv(ROOT/'research/results/research_low_breadth_defensive_budget_results/defensive_monthly_signals.csv',parse_dates=['signal'])
    gold=gold[gold.asset_class.eq('gold')]
    assert not gold.signal.duplicated().any()
    bysignal=gold.set_index('signal').code.to_dict();goldcodes=set(gold.code)
    t=pd.read_parquet(SOURCE/'targets.parquet')
    t=t[t.rule.eq('月初趋势补黄金')&~t.code.isin(goldcodes)].copy()
    augmented=[]
    for (pool,entry),g in t.groupby(['pool','entry']):
        extra=1-g.weight.sum();code=bysignal.get(g.signal.iloc[0])
        if code is not None and extra>1e-10:
            augmented.append(dict(pool=pool,rule='无条件黄金补位',entry=entry,signal=g.signal.iloc[0],code=code,weight=float(extra)))
    t['rule']='无条件黄金补位';t=pd.concat([t,pd.DataFrame(augmented)],ignore_index=True)
    t.to_parquet(OUT/'unfiltered_gold_targets.parquet',index=False)
    codes=sorted(set(t.code)|{'510300.SH'})
    raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in codes],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
    cal=pd.read_parquet(STORE/'trade_calendar.parquet');days=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open.astype(int).eq(1),'cal_date'])).sort_values()
    close=raw.pivot(index='date',columns='ts_code',values='close').reindex(days).ffill()
    monthly=pd.read_parquet(ROOT/'etf_dashboard_backtest_results/months.parquet').entry
    audit=[]
    for code in goldcodes:
        z=raw[raw.ts_code.eq(code)].set_index('date').sort_index()
        for date in z.index[z.adj_factor.diff().abs().gt(1e-9)]:
            held=False
            for entry in t.loc[t.code.eq(code)&t.weight.gt(0),'entry'].unique():
                entry=pd.Timestamp(entry);future=monthly[monthly.gt(entry)];stop=future.min() if len(future) else pd.Timestamp('2026-11-13')
                if entry<date<=stop:held=True
            audit.append(dict(code=code,date=date,planned_holding_at_action=held))
            assert not held, 'Gold action during held interval requires separate official reconciliation'
    pd.DataFrame(audit,columns=['code','date','planned_holding_at_action']).to_csv(OUT/'unfiltered_gold_action_audit.csv',index=False)
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash'])
    div=div[div.ts_code.isin(codes)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates();div['ex_date']=pd.to_datetime(div.ex_date);div['pay_date']=pd.to_datetime(div.pay_date)
    div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))]
    assert not div.duplicated(['ts_code','ex_date']).any()
    SPLITS[('512040.SH','20231011')]=2.
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date')
    market=raw[raw.ts_code.eq('510300.SH')].set_index('date').adj_close.sort_index().pct_change(fill_method=None)
    previous=pd.read_csv(SOURCE/'metrics.csv');jobs=previous[previous.cost.eq('standard')&previous.rule.eq('月初趋势补黄金')&previous.window.ne('2010请求')]
    rows=[];paths=[];pairs=[]
    for job in jobs.itertuples():
        dd=days[(days>=pd.Timestamp(job.start))&(days<=pd.Timestamp(job.end))]
        target=t[t.pool.eq(job.pool)&t.entry.between(dd[0],dd[-1])]
        prices={code:pd.DataFrame({'close':close[code].reindex(dd).fillna(0.)}) for code in target.code.unique()}
        nav,trades,pnl,positions=ledger(prices,target,dd,div)
        r=metrics(nav,trades,market,rates,job.window)
        r.update(pool=job.pool,rule='无条件黄金补位',requested_start=job.requested_start,first_signal=str(target.signal.min().date()),first_trade=str(trades.date.min().date()))
        rows.append(r);paths.extend(dict(pool=job.pool,window=job.window,date=d,value=v) for d,v in nav.value.items())
        pairs.append(dict(pool=job.pool,window=job.window,filtered_return=job.net_return,unfiltered_return=r['net_return'],filter_gain=job.net_return-r['net_return']))
        print('GOLD_ABLATION',job.pool,job.window,flush=True)
    # Preserve the requested long-history row without fabricating complete execution data.
    for pool in jobs.pool.unique():rows.append(dict(account='2010请求',pool=pool,rule='无条件黄金补位',coverage='insufficient_original_targets_88months',net_return=np.nan))
    pd.DataFrame(rows).to_csv(OUT/'unfiltered_gold_metrics.csv',index=False)
    pd.DataFrame(paths).to_parquet(OUT/'unfiltered_gold_daily_nav.parquet',index=False)
    paired=pd.DataFrame(pairs);paired.to_csv(OUT/'gold_filter_ablation.csv',index=False)
    (OUT/'gold_ablation_protocol.json').write_text(json.dumps(dict(goal='Explanatory ablation, not new winner selection',same_stock_target_weights=True,representative='same20day liquidity gold representative, with60day history and original5000thousandCNY floor; no return condition in ablation',fee=.0005,min_fee=5,stamp=0,shares=100,capital=10000,terminal_sale=False,cash_interest=0,no_new_OOS=True,no_live_change=True,additional_exploratory_controls=2),indent=2))
    print(paired[paired.pool.eq('原行业池')].to_string(index=False))


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
