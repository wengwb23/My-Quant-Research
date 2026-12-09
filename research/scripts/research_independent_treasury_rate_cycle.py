"""Standalone Treasury duration decision using lagged yields, followed by E007 comparison."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research_e007_treasury_companion import OUT as PRIOR, ROOT, inputs, plans
from research_e007_treasury_budget import bond_execution, load_ledger
from etf_personal_backtest import ensure


OUT = ROOT/'research/results/research_independent_treasury_rate_cycle'


def rate_schedule(schedules, calendar):
    y = pd.read_parquet(PRIOR/'东方财富10年国债收益率.parquet').set_index('date').sort_index().yield10
    schedule, audit = {}, []
    for signal,long in schedules['long10'].items():
        known = y.loc[:calendar[calendar.searchsorted(signal)-1]].dropna()
        available = len(known)>60 and (signal-known.index[-1]).days<=7
        delta = float(known.iloc[-1]-known.iloc[-61]) if available else np.nan
        chosen = 'long10' if delta<0 else 'short'
        schedule[signal] = schedules[chosen][signal]
        audit.append(dict(signal=signal,latest_observation=known.index[-1] if available else pd.NaT,
                          prior_observation=known.index[-61] if available else pd.NaT,change_pct_points=delta,
                          chosen=chosen,code=schedule[signal]['targets'][0]['code'] if schedule[signal]['targets'] else None))
    return schedule,pd.DataFrame(audit),y


def conditional(curves, yields, latest):
    rows, details = [], []
    completed = latest.to_period('M')
    y = yields.groupby(yields.index.to_period('M')).last().diff()
    start = pd.Period('2023-09',freq='M')
    for capital in (10000,100000):
        e007 = pd.read_parquet(ROOT/f'etf_personal_backtest_results/20200101_e007_{capital}/daily_nav.parquet').set_index('date')
        if e007.index[-1] != latest:
            raise ValueError('E007账本截止日和国债账本不同')
        m = e007.groupby(e007.index.to_period('M')).last()
        active = e007.value.sub(e007.cash+e007.receivable).gt(.01).groupby(e007.index.to_period('M')).any()
        for bps in (0,10):
            sleeves = {arm:curves[arm,'common',capital,bps] for arm in ('short','long10','rate')}
            bond = pd.DataFrame(sleeves).dropna()
            r = bond.groupby(bond.index.to_period('M')).last().pct_change().dropna()
            r = r.join(m.value.pct_change().rename('e007')).join(active.rename('e007_active')).join(y.rename('yield_change'))
            r = r.loc[(r.index>=start)&(r.index<completed)].dropna()
            r['month'] = r.index.astype(str)
            details.append(r.reset_index(drop=True).assign(capital=capital,bps=bps))
            loss = r[r.e007_active&r.e007.lt(0)]
            for sample,g in [('all',r),('E007_active',r[r.e007_active]),
                             ('E007_loss',loss),('E007_loss_rate_up',loss[loss.yield_change.gt(0)]),
                             ('E007_loss_rate_down',loss[loss.yield_change.lt(0)])]:
                for arm in sleeves:
                    v=g[arm]
                    rows.append(dict(capital=capital,bps=bps,arm=arm,sample=sample,months=len(g),
                                     gain_months=v.gt(0).sum(),mean=v.mean(),
                                     corr=v.corr(g.e007) if v.nunique()>1 and g.e007.nunique()>1 else np.nan))
    return pd.DataFrame(rows),pd.concat(details,ignore_index=True)


def main():
    OUT.mkdir(exist_ok=True)
    catalog,panel,calendar,latest=inputs()
    schedules,coverage=plans(catalog,panel,calendar,latest)
    schedules['rate'],audit,y=rate_schedule(schedules,calendar)
    assert audit.dropna(subset=['latest_observation']).eval('latest_observation < signal').all()
    audit.to_csv(OUT/'先验利率与持仓.csv',index=False,encoding='utf-8-sig')
    prior=pd.read_csv(PRIOR/'双本金期限账户.csv')
    starts={'long':pd.Timestamp('2010-01-01'),'since2020':pd.Timestamp('2020-01-01'),
            'common':pd.Timestamp('2023-08-01'),**{f'{n}y':latest-pd.DateOffset(years=n) for n in (5,3,1)},
            'june':pd.Timestamp('2026-06-01')}
    stats,curves=[],{}
    for arm in ('short','long10','rate'):
        for window,start in starts.items():
            for cap in (10000,100000):
                for bps in (0,10):
                    folder=PRIOR/'ledgers'/f'{arm}_{window}_{cap}_{bps}'
                    if arm in ('short','long10') and window!='common':
                        if not ((prior.tenor.eq(arm))&(prior.window.eq(window))&(prior.capital.eq(cap))&
                                (prior.bps.eq(bps))&(prior.end.eq(str(latest.date())))).any():
                            raise ValueError('静态对照未在相同报价截止日验收')
                        info=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
                    else:
                        folder=OUT/'ledgers'/f'{arm}_{window}_{cap}_{bps}'
                        info=ensure(panel,latest,gold=pd.DataFrame(),calendar=calendar,capital=cap,start=start,
                                    signals=schedules[arm],research_output=folder,target_transform=lambda m,p,g:m,
                                    slippage_bps=bps,research_monthly_execution=bond_execution)
                    nav,_=load_ledger(folder)
                    stats.append(dict(arm=arm,window=window,capital=cap,bps=bps,
                                      avg_cash=nav.cash.div(nav.value).mean(),**info))
                    curves[arm,window,cap,bps]=nav.value
            print(arm,window,flush=True)
    result,details=conditional(curves,y,latest)
    for name,d in [('套用国债独立双本金指标',pd.DataFrame(stats)),('与E007条件对照',result),('共同期逐月',details)]:
        d.to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig')
    june=[]
    for (arm,window,cap,bps),v in curves.items():
        if window=='june':
            for m,value in v.groupby(v.index.to_period('M')).last().items():
                june.append(dict(arm=arm,capital=cap,bps=bps,month=m,value=value))
    pd.DataFrame(june).to_csv(OUT/'六月起资金.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
