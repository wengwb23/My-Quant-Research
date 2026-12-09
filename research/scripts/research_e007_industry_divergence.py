"""Test whether divergence between the industry pool and broad indices is actionable."""
from functools import partial
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from research_e007_synced_exit import (
    ROOT, R, load_data, candidate_target, ensure, performance_files,
    weekly_exits, gold_schedule, weights,
)
from etf_daily_review import select, apply_target_weights

OUT = R / 'research_e007_industry_divergence'
PRIOR = R / 'research_e007_market_confirmation'
AUDIT = R / 'research_s002_top2_risk_audit_results'
ARMS = {
    'divergence_only': ('divergence', 1, None),
    'divergence_residual': ('both', 1, None),
    'divergence_residual_delay': ('both', 2, None),
    'divergence_residual_restore_sep': ('both', 1, '2025-08-29'),
}


def save(data, name):
    pd.DataFrame(data).to_csv(OUT/name,index=False,encoding='utf-8-sig')


def time_states(model, prices, dates, market, entry, stop, end, normal):
    """Form signals with known closes and measure a hypothetical fixed two-sleeve portfolio."""
    targets = model['targets']
    codes = [row['code'] for row in targets]
    today = prices.loc[:,[*codes,'510300.SH','510500.SH']]
    log = np.log(today.where(today.gt(0))).diff()
    base=log['510300.SH']
    size=log['510500.SH']-base
    residual=pd.DataFrame({
        row['code']:log[row['code']]-row['beta_market']*base-row['beta_size']*size for row in targets
    })
    recent=residual.rolling(5,min_periods=5).sum()
    fit_ok=residual.rolling(60,min_periods=50).std().gt(0).all(axis=1)
    market=market.loc[(market.index>entry)&(market.index<stop)&(market.index<=end)].copy()
    market['residual1']=recent[codes[0]].reindex(market.index)
    market['residual2']=recent[codes[1]].reindex(market.index)
    market['known']=fit_ok.reindex(market.index)&market.residual1.notna()&market.residual2.notna()
    market['residual_weak']=market.residual1.lt(0)&market.residual2.lt(0)
    market['broad_up']=market.market300.ge(0)&market.market500.ge(0)
    market['divergence']=market.industry_pool&market.broad_up
    market['both']=market.divergence&market.residual_weak&market.known
    market['both_held']=(market.index<min(normal.values(),default=stop))
    market['entry']=entry
    market['code1'],market['code2']=codes
    markets_known=market.median_return.notna()&market.market300.notna()&market.market500.notna()
    for check in market.index[market.both_held & market.known & markets_known]:
        i=dates.searchsorted(check)
        # Same-month full five-session mark; these are not trades or independent daily trials.
        if i+5>=len(dates) or dates[i+5]>=stop or dates[i+5]>end:
            continue
        marks=prices.loc[dates[i:i+6],codes]
        if not marks.gt(0).all().all():
            continue
        path=marks/marks.iloc[0]
        path=path.mean(axis=1)
        market.loc[check,'first_day_return']=path.iloc[1]-1
        market.loc[check,'five_day_return']=path.iloc[-1]-1
        market.loc[check,'five_day_low']=path.min()-1
        market.loc[check,'five_day_return_after_next_close']=path.iloc[-1]/path.iloc[1]-1
        market.loc[check,'both_fell_5d']=bool(marks.iloc[-1].lt(marks.iloc[0]).all())
    return market


def execution_plans(model, weekly, states, prices, dates, stop, latest, arm):
    """Only an actually accelerated exit changes the original whole-share book."""
    flag, delay, restore = ARMS[arm]
    original={code:due for due,names in weekly.items() for code in names}
    updated=original.copy()
    picks=states.index[states[flag]&states.both_held]
    if len(picks)==0 or model['signal_date']==restore:
        return weekly,[]
    check=picks[0]
    pos=dates.searchsorted(check)+delay
    if pos>=len(dates) or dates[pos]>=stop or dates[pos]>latest:
        return weekly,[]
    due=dates[pos]
    entry=states.entry.iloc[0]
    events=[]
    for row in model['targets']:
        code=row['code']
        prior=original.get(code,stop)
        if due>=prior:
            continue
        comparison=min(prior,latest)
        points=prices.loc[[entry,check,due,comparison],code]
        if not points.gt(0).all():
            raise ValueError(f'Missing executable close for {code} at {due}')
        nav0,sig,early,normal=points
        updated[code]=due
        events.append(dict(arm=arm,entry=entry,signal=check,due=due,comparison=comparison,code=code,
                           signal_to_due=early/sig-1,due_to_original=normal/early-1,
                           daily_advantage=.5*(early-normal)/nav0,
                           industry_median=states.at[check,'median_return'],
                           market300=states.at[check,'market300'],market500=states.at[check,'market500']))
    exits={}
    for code,d in updated.items():
        exits.setdefault(d,[]).append(code)
    return exits,events


def study(panel,gold,dates,latest):
    p=ROOT/'data/etf_broad_validation'
    meta=pd.read_parquet(p/'selected_metadata.parquet').set_index('ts_code')
    e=p/'coverage_expansion'
    extended=pd.concat([meta,pd.read_parquet(e/'metadata.parquet').set_index('ts_code')])
    through=pd.Timestamp(pd.read_json(e/'manifest.json',typ='series').history_through)
    coverage=pd.read_csv(AUDIT/'高广度样本覆盖.csv',parse_dates=['signal','entry'])
    legs=pd.read_csv(AUDIT/'高广度逐月逐席位.csv',parse_dates=['signal']).query('rank<=2')
    market=pd.read_csv(PRIOR/'行业与宽基每日状态.csv',parse_dates=['signal','check']).set_index('check')
    assert coverage.signal.nunique()==24 and market.signal.nunique()==24 and market.index.max()<=latest
    codes=set(legs.code)|{'510300.SH','510500.SH'}
    prices=panel.loc[panel.ts_code.isin(codes)].pivot(index='date',columns='ts_code',values='adj_close').reindex(dates)
    decisions, all_states, all_events, signals={},[],[],{}
    for item in coverage.itertuples():
        seen=panel[panel.date.between(item.signal-pd.Timedelta(days=400),item.signal)]
        raw=select(seen,extended if item.signal>through else meta,item.signal,include_betas=True,
                   include_representatives=True)
        apply_target_weights(raw)
        signals[item.signal]=raw
        model=weights(candidate_target(raw,panel,gold))
        assert model['branch']=='industry'
        assert [r['code'] for r in model['targets']]==legs[legs.signal.eq(item.signal)].sort_values('rank').code.tolist()
        stop=dates[(dates>item.entry)&(dates.to_period('M')>item.entry.to_period('M'))][0]
        weekly=weekly_exits(model,prices,dates,item.entry,stop,latest)
        normal={code:due for due,group in weekly.items() for code in group}
        state=time_states(model,prices,dates,market[market.signal.eq(item.signal)],item.entry,stop,latest,normal)
        all_states.append(state.rename_axis('check').reset_index())
        for arm in ARMS:
            plan,events=execution_plans(model,weekly,state,prices,dates,stop,latest,arm)
            decisions[item.signal,arm]=plan
            all_events.extend(events)
    save(pd.concat(all_states,ignore_index=True),'持仓期事件与五日结果.csv')
    save(all_events,'可执行提前退出逐席位.csv')
    return decisions,signals


def run():
    OUT.mkdir(exist_ok=True)
    _,panel,gold,known,latest=load_data()
    dates=pd.DatetimeIndex(panel.date.unique()).sort_values()
    decisions,signals=study(panel,gold,dates,latest)
    calendar=dates.union(known)
    series={code:z.set_index('date').sort_index() for code,z in
            panel[panel.ts_code.isin(gold.index)].groupby('ts_code')}
    reference=pd.read_csv(PRIOR/'双本金账户.csv')
    base=reference[reference.strategy.eq('E007')]
    assert len(base)==14 and base.end.eq(str(latest.date())).all()
    rows=base.to_dict('records')
    cached={}

    def target(raw, prices, catalog):
        stamp=raw['signal_date']
        if stamp not in cached:
            cached[stamp]=weights(candidate_target(raw,prices,catalog))
        return cached[stamp]

    def filter_exit(model,weekly,*,arm,end):
        exits=decisions.get((pd.Timestamp(model['signal_date']),arm),weekly)
        return {d:group for d,group in exits.items() if d<=end}

    for case in base.itertuples():
        start,end=pd.Timestamp(case.requested_start),pd.Timestamp(case.end)
        arms=tuple(ARMS) if case.window=='long' else tuple(ARMS)[:2]
        for arm in arms:
            path=OUT/'ledgers'/f'{case.window}_{arm}_{case.capital}_{case.bps}'
            addon=gold_schedule(series,calendar,end,start,None,[])
            stats=ensure(panel,end,gold=gold,calendar=calendar,capital=case.capital,start=start,
                         signals=signals,research_output=path,additional_plans=addon,
                         target_transform=target,research_weekly_exit_filter=partial(filter_exit,arm=arm,end=end),
                         slippage_bps=case.bps)
            row,_=performance_files(case.window,start,case.capital,arm,1,stats,path)
            assert (row['start'],row['end'],row['observations'])==(case.start,case.end,case.observations)
            rows.append(dict(row,bps=case.bps,source=str(path.relative_to(ROOT))))
        print(case.window,case.capital,case.bps,flush=True)
    save(rows,'双本金账户.csv')
    accounts=pd.DataFrame(rows)
    monthly,annual=[],[]
    for case in accounts[(accounts.window.isin(['long','june']))&accounts.bps.eq(0)].itertuples():
        n=pd.read_parquet(ROOT/case.source/'daily_nav.parquet').set_index('date').value
        if case.window=='june':
            monthly.extend(dict(strategy=case.strategy,capital=case.capital,month=str(m),balance=v)
                           for m,v in n.groupby(n.index.to_period('M')).last().items())
        else:
            year=n.groupby(n.index.year).last()
            annual.extend(dict(strategy=case.strategy,capital=case.capital,year=y,net=v)
                          for y,v in (year/year.shift(fill_value=case.capital)-1).items())
    save(monthly,'六月起月末资金.csv')
    save(annual,'连续账户逐年.csv')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
