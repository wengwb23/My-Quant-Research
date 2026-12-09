"""Compare segregated E007 and Treasury sleeves at a fixed 75/25 starting split."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research_e007_treasury_companion import OUT as PRIOR, ROOT, inputs, plans
from research_s003_dividend_diversification import load_data
from etf_personal_backtest import ensure, rebalance, rebalance_with_slippage, risk_metrics
from etf_review_candidate import e007_target, e007_gold_plans


OUT = ROOT/'research/results/research_e007_treasury_budget'


def timing(schedules, panel, calendar):
    px=panel.pivot(index='date',columns='ts_code',values='adj_close').reindex(calendar)
    mean=px.rolling(60,min_periods=60).mean()
    schedule, audit={},[]
    for day,long in schedules['long10'].items():
        short=schedules['short'][day]
        code=long['targets'][0]['code'] if long['targets'] else None
        p,m=(px.at[day,code],mean.at[day,code]) if code else (np.nan,np.nan)
        # Select the tenor using the month-end close, strictly before the execution session.
        use_long=bool(np.isfinite(p) and np.isfinite(m) and p>m)
        schedule[day]=long if use_long else short
        audit.append(dict(signal=day,execution=calendar[calendar.searchsorted(day,side='right')],
                          long_code=code,adjusted_close=p,ma60=m,chosen='long10' if use_long else 'short'))
    return schedule,pd.DataFrame(audit)


def bond_execution(day,cash,positions,prices,targets,fees,bps):
    if any(not prices.get(c,0)>0 for c in positions.keys()|targets.keys()):
        return cash,positions,[]
    if bps:
        return rebalance_with_slippage(cash,positions,prices,targets,fees,bps)
    return rebalance(cash,positions,prices,targets,fees)


def load_ledger(path):
    return (pd.read_parquet(path/'daily_nav.parquet').set_index('date'),
            pd.read_parquet(path/'trades.parquet'))


def metrics(nav, trades, capital, rf, market):
    if len(trades):
        turnover=(trades.signed_shares.abs()*trades.price_or_action_cash).sum()
        fees=trades.fee.sum()
        rebal=trades.loc[trades.date.ne(nav.index[0]),'date'].nunique()
    else:
        turnover=fees=rebal=0
    dates=nav.index
    return risk_metrics(nav.to_numpy()[None,:],[fees],[turnover],[len(trades)],[rebal],dates,
                        [len(nav)-1],rf.reindex(dates).to_numpy(),market.reindex(dates).to_numpy(),
                        initial=capital).iloc[0].to_dict()


def comparison_months(core, holdings, sleeve, name, bps, capital, gold, latest):
    marks=pd.concat([core.value.rename('core'),sleeve.value.rename('bond')],axis=1).dropna()
    agg=marks.groupby(marks.index.to_period('M')).last()
    agg['total']=agg.core+agg.bond
    result=agg.pct_change().dropna()
    result=result[result.index<latest.to_period('M')]
    if holdings.empty:
        result['branch']='cash'
    else:
        h=holdings.copy()
        h['month']=h.entry.dt.to_period('M')
        h['gold']=h.code.isin(gold.index)
        h=h.groupby('month').agg(gold=('gold','any'),entry=('entry','min'))
        exposure=core.value.sub(core.cash+core.receivable).gt(.01)
        for month,r in h.iterrows():
            if month in result.index and exposure.get(r.entry,False):
                result.loc[month,'branch']='gold' if r.gold else 'industry'
        if 'branch' not in result:
            result['branch']='cash'
        result['branch']=result.branch.fillna('cash')
    rates=pd.read_parquet(PRIOR/'东方财富10年国债收益率.parquet').set_index('date').yield10
    result['yield_change']=rates.groupby(rates.index.to_period('M')).last().diff()
    return result.rename_axis('month').reset_index().assign(arm=name,bps=bps,capital=capital)


def run():
    OUT.mkdir(exist_ok=True)
    catalog,bond_panel,calendar,latest=inputs()
    schedules,coverage=plans(catalog,bond_panel,calendar,latest)
    schedules['trend'],audit=timing(schedules,bond_panel,calendar)
    assert audit.signal.lt(audit.execution).all()
    audit.to_csv(OUT/'60日趋势信号.csv',index=False,encoding='utf-8-sig')
    _,core_panel,gold,_,check=load_data()
    assert latest==check
    calendar=calendar[calendar>=core_panel.date.min()]
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),
                     pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last')
    known=pd.merge_asof(pd.DataFrame({'date':calendar}),rates.sort_values('date'),on='date',
                        direction='backward',tolerance=pd.Timedelta(days=14)).set_index('date').yield_pct
    rf=(1+known.shift()/100)**(1/252)-1
    market=core_panel[core_panel.ts_code.eq('510300.SH')].set_index('date').adj_close.sort_index().pct_change()
    windows={'2020':pd.Timestamp('2020-01-01'),'common':pd.Timestamp('2023-08-01'),
             **{f'{n}y':latest-pd.DateOffset(years=n) for n in (5,3,1)},'june':pd.Timestamp('2026-06-01')}
    summaries,usage,months,curves=[],[],[],[]
    signals={}
    for label,start in windows.items():
        for capital in (10000,100000):
            core_path=OUT/'ledgers'/f'{label}_{capital}_core'
            ensure(core_panel,latest,gold=gold,calendar=calendar,capital=capital*.75,start=start,signals=signals,
                   research_output=core_path,target_transform=e007_target,additional_plans=e007_gold_plans)
            core,core_trades=load_ledger(core_path)
            hold=pd.read_parquet(core_path/'holdings.parquet')
            budget=capital*.25
            for bps in (0,10):
                for arm in ('cash','short','long10','trend'):
                    if arm=='cash':
                        bond=core[['value','cash','receivable']].copy()
                        bond[['value','cash']]=budget
                        bond['receivable']=0.
                        bond_trades=pd.DataFrame()
                    else:
                        path=OUT/'ledgers'/f'{label}_{capital}_{arm}_{bps}'
                        ensure(bond_panel,latest,gold=pd.DataFrame(),calendar=calendar,capital=budget,start=start,
                               signals=schedules[arm],research_output=path,target_transform=lambda m,p,g:m,
                               slippage_bps=bps,research_monthly_execution=bond_execution)
                        bond,bond_trades=load_ledger(path)
                    bond=bond.reindex(core.index)
                    assert bond.value.notna().all()
                    rate=(bond.value-bond.cash-bond.receivable)/bond.value
                    if len(bond_trades):
                        buys=bond_trades[bond_trades.signed_shares.gt(0)]
                        buy_days=pd.Index(buys.date.unique())
                        first_notional=(buys.loc[buys.date.eq(buy_days.min()),'signed_shares']*
                                         buys.loc[buys.date.eq(buy_days.min()),'price_or_action_cash']).sum()
                    else:
                        buy_days=pd.Index([])
                        first_notional=0.
                    day_rate=rate.reindex(buy_days)
                    usage.append(dict(window=label,capital=capital,bps=bps,arm=arm,budget=budget,
                                      first_buy_share_of_budget=first_notional/budget,
                                      average_invested_all_days=rate.mean(),buy_days=len(buy_days),
                                      average_invested_on_buy_days=day_rate.mean(),
                                      average_cash_on_buy_days=(bond.cash/bond.value).reindex(buy_days).mean(),
                                      bond_orders=len(bond_trades),bond_fees=bond_trades.fee.sum() if len(bond_trades) else 0))
                    total=core.value+bond.value
                    trades=pd.concat([core_trades,bond_trades],ignore_index=True)
                    summaries.append(dict(window=label,capital=capital,bps=bps,arm=arm,
                                          **metrics(total,trades,capital,rf,market)))
                    if label=='2020':
                        months.append(comparison_months(core,hold,bond,arm,bps,capital,gold,latest))
                    if label in ('common','june'):
                        curves.append(total.rename('nav').reset_index().assign(window=label,capital=capital,bps=bps,arm=arm))
            print(label,capital,flush=True)
    for name,d in [('组合双本金指标',pd.DataFrame(summaries)),('债券预算实际使用',pd.DataFrame(usage)),
                   ('股票黄金条件月度',pd.concat(months)),('共同期与六月起净值',pd.concat(curves))]:
        d.to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
