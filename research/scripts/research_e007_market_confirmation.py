"""Confirm E007 risk exits with independent market/industry price evidence."""
from functools import partial

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research_e007_synced_exit import (
    ROOT, R, ensure, plan_exits, performance_files, load_data,
    candidate_target, weekly_exits, gold_schedule, weights,
)

OUT = R / 'research_e007_market_confirmation'
ARMS = ('industry_pool', 'two_broad_indices')
MARCH_STRESS = '2025-02-28'


def save(rows, name):
    pd.DataFrame(rows).to_csv(OUT / name, index=False, encoding='utf-8-sig')


def market_states(history, legs, marks, calendar, latest):
    returns = marks / marks.shift(5) - 1
    rows = []
    states = {}
    for event in history.itertuples():
        entry = event.entry
        top = set(legs.loc[legs.signal.eq(event.signal), 'code'])
        representatives = [code for code in event.codes.split('|') if code not in top]
        session = calendar[(calendar>=entry)&(calendar<=latest)&(calendar.to_period('M')==entry.to_period('M'))]
        recent = returns.loc[session,representatives]
        n = recent.notna().sum(axis=1)
        valid = n.ge(.8*len(representatives))
        median = recent.median(axis=1).where(valid)
        negative = recent.lt(0).sum(axis=1).div(n).where(valid)
        s = pd.DataFrame(dict(entry=entry, signal=event.signal, market300=returns.loc[session,'510300.SH'],
                              market500=returns.loc[session,'510500.SH'], represent_count=len(representatives),
                              valid_count=n, median_return=median, frac_down=negative))
        s['industry_pool'] = s.median_return.lt(0)
        s['two_broad_indices'] = s.market300.lt(0)&s.market500.lt(0)
        states[str(event.signal.date())] = s
        rows.extend(s.rename_axis('check').reset_index().to_dict('records'))
    save(rows,'行业与宽基每日状态.csv')
    return states


def setup():
    _,panel,gold,known,latest=load_data()
    calendar=known.union(pd.DatetimeIndex(panel.date.unique())).sort_values()
    series={c:g.set_index('date').sort_index() for c,g in panel[panel.ts_code.isin(gold.index)].groupby('ts_code')}
    path=R/'research_s002_top2_risk_audit_results'
    history=pd.read_csv(path/'高广度样本覆盖.csv',parse_dates=['signal','entry'])
    legs=pd.read_csv(path/'高广度逐月逐席位.csv',parse_dates=['signal']).query('rank<=2')
    pool=set('|'.join(history.codes).split('|'))|{'510300.SH','510500.SH'}
    px=panel[panel.ts_code.isin(pool)]
    closes=px.pivot(index='date',columns='ts_code',values='adj_close').reindex(calendar)
    vol=px.pivot(index='date',columns='ts_code',values='vol').reindex(calendar)
    actual_sessions=pd.DatetimeIndex(panel.date.unique()).sort_values()
    states=market_states(history,legs,closes.where(vol.gt(0)).reindex(actual_sessions),actual_sessions,latest)
    return panel,gold,calendar,latest,series,history,legs,closes,states


def run():
    OUT.mkdir(exist_ok=True)
    panel,gold,calendar,latest,series,history,legs,closes,states=setup()

    earlier=pd.read_csv(R/'research_e007_synced_exit/双本金账户.csv')
    baseline=earlier[earlier.strategy.eq('E007')]
    assert len(baseline)==14 and baseline.end.eq(str(latest.date())).all()
    rows=earlier[earlier.strategy.isin(('E007','sync_full'))].to_dict('records')
    signals, targets, plans = {}, {}, {}

    def target(raw,prices,catalog):
        stamp=raw['signal_date']
        if stamp not in targets:
            targets[stamp]=weights(candidate_target(raw,prices,catalog))
        return targets[stamp]

    def make_plan(model,weekly,*,end,arm):
        stamp=model['signal_date']
        entry=calendar[calendar.searchsorted(pd.Timestamp(stamp),side='right')]
        after=calendar[(calendar>entry)&(calendar.to_period('M')>entry.to_period('M'))]
        stop=after[0] if len(after) else pd.Timestamp.max
        return plan_exits(model,weekly,closes,calendar,entry,stop,end,'sync_full',
                          confirms=lambda day: bool(states[stamp][arm].get(day,False)))

    def filter_exit(model,weekly,*,end,arm,remove_march):
        stamp=model['signal_date']
        if model['branch']!='industry' or stamp not in states or (remove_march and stamp==MARCH_STRESS):
            return weekly
        key=(stamp,end,arm)
        if key not in plans:
            plans[key]=make_plan(model,weekly,end=end,arm=arm)
        return plans[key][0]

    def account(case,arm,*,remove_march=False):
        start,end=pd.Timestamp(case.requested_start),pd.Timestamp(case.end)
        name=arm+('_restore_march' if remove_march else '')
        path=OUT/'ledgers'/f'{case.window}_{name}_{case.capital}_{case.bps}'
        addon=gold_schedule(series,calendar,end,start,None,[])
        result=ensure(panel,end,gold=gold,calendar=calendar,capital=case.capital,start=start,
                      signals=signals,research_output=path,target_transform=target,
                      additional_plans=addon,slippage_bps=case.bps,
                      research_weekly_exit_filter=partial(filter_exit,end=end,arm=arm,remove_march=remove_march))
        row,_=performance_files(case.window,start,case.capital,name,1,result,path)
        assert (row['start'],row['end'],row['observations'])==(case.start,case.end,case.observations)
        return dict(row,bps=case.bps,source=str(path.relative_to(ROOT)))

    for case in baseline.itertuples():
        for arm in ARMS:
            rows.append(account(case,arm))
            if case.window=='long':
                rows.append(account(case,arm,remove_march=True))
        print(case.window,case.capital,case.bps,flush=True)
    save(rows,'双本金账户.csv')

    events=[]
    for event in history.itertuples():
        if event.signal not in signals:
            from etf_daily_review import select,apply_target_weights
            p=ROOT/'data/etf_broad_validation'
            meta=pd.read_parquet(p/'selected_metadata.parquet').set_index('ts_code')
            e=p/'coverage_expansion'
            through=pd.Timestamp(pd.read_json(e/'manifest.json',typ='series').history_through)
            if event.signal>through:
                meta=pd.concat([meta,pd.read_parquet(e/'metadata.parquet').set_index('ts_code')])
            source=panel[panel.date.between(event.signal-pd.Timedelta(days=400),event.signal)]
            signals[event.signal]=select(source,meta,event.signal,include_betas=True,include_representatives=True)
            apply_target_weights(signals[event.signal])
        model=target(signals[event.signal],panel,gold)
        assert [x['code'] for x in model['targets']]==legs[legs.signal.eq(event.signal)].sort_values('rank').code.tolist()
        entry=event.entry
        stop=calendar[(calendar>entry)&(calendar.to_period('M')>entry.to_period('M'))][0]
        weekly=weekly_exits(model,closes,calendar,entry,stop,latest)
        for arm in ARMS:
            _,audit=make_plan(model,weekly,end=latest,arm=arm)
            for x in audit:
                market=states[str(event.signal.date())].loc[x['signal']]
                events.append(dict(x,arm=arm,month=str(entry.to_period('M')),industry_median=market.median_return,
                                   industry_down=market.frac_down,market300=market.market300,market500=market.market500,
                                   gross_pair_effect=.5*(x['switched_return']-x['baseline_held_return'])))
    save(events,'提前退出逐席归因.csv')

    data=pd.DataFrame(rows)
    months,years=[],[]
    for case in data[(data.window.isin(['long','june']))&data.bps.eq(0)].itertuples():
        nav=pd.read_parquet(ROOT/case.source/'daily_nav.parquet').set_index('date').value
        if case.window=='june':
            months.extend(dict(strategy=case.strategy,capital=case.capital,month=str(key),value=v)
                          for key,v in nav.groupby(nav.index.to_period('M')).last().items())
        else:
            balances=nav.groupby(nav.index.year).last()
            years.extend(dict(strategy=case.strategy,capital=case.capital,year=year,return_net=ret)
                         for year,ret in (balances/balances.shift(fill_value=case.capital)-1).items())
    save(months,'六月起月末资金.csv')
    save(years,'连续账户逐年.csv')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
