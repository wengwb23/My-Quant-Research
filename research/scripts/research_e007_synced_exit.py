"""Compare individual and synchronized earlier exits on the two E007 industry sleeves."""
from functools import partial
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from etf_review_candidate import candidate_target, weekly_exits
from research_current_gold_defense import ensure
from research_s003_dividend_diversification import load_data, performance_files
from track_s002_equal_gold_shadow import gold_schedule, weights

R = ROOT / 'research/results'
OUT = R / 'research_e007_synced_exit'
ARMS = ('individual_daily', 'sync_confirmed', 'sync_full')


def save(rows, name):
    pd.DataFrame(rows).to_csv(OUT / name, index=False, encoding='utf-8-sig')


def plan_exits(model, weekly, closes, calendar, entry, stop, end, arm, *, confirms=None):
    """Advance existing checks using only data available at the signal close."""
    codes = [x['code'] for x in model['targets']]
    next_original = {code:due for due, names in weekly.items() for code in names}
    due_by_code = next_original.copy()
    first = calendar.searchsorted(entry)
    events = []
    for i in range(first+1, len(calendar)-1):
        check, due = calendar[i:i+2]
        if next_original and check>=max(next_original.values()) and len(next_original)==len(codes):
            break
        if due>=stop or due>end:
            break
        active = [code for code in codes if due_by_code.get(code,stop)>check]
        if not active or (arm!='individual_daily' and len(active)!=2):
            break
        log_ret = np.log(closes.iloc[i-60:i+1]).diff().iloc[1:]
        market = log_ret['510300.SH']
        size = log_ret['510500.SH']-market
        measures = {}
        for row in model['targets']:
            code = row['code']
            if code not in active:
                continue
            residual = log_ret[code]-row['beta_market']*market-row['beta_size']*size
            recent = residual.tail(20)
            if residual.count()>=50 and residual.std()>0 and recent.notna().sum()==20:
                measures[code] = (recent.iloc[:15].sum(), recent.iloc[15:].sum())
        weak = [c for c,(a,b) in measures.items() if a<0 and b<0]
        if arm=='individual_daily':
            selected = weak
        else:
            if len(measures)!=2 or not weak or not all(b<0 for _,b in measures.values()):
                continue
            if confirms is not None and not confirms(check):
                continue
            selected = weak if arm=='sync_confirmed' else active
        for code in selected:
            old_due = next_original.get(code,stop)
            if due>=due_by_code.get(code,stop):
                continue
            due_by_code[code] = due
            closeout = min(old_due,end)
            forward = closes.at[closeout,code]/closes.at[due,code]-1
            assert np.isfinite(forward)
            events.append(dict(arm=arm,entry=entry,code=code,signal=check,due=due,
                               baseline_exit=old_due,comparison_end=closeout,
                               residual15=measures[code][0],residual5=measures[code][1],
                               individually_double_weak=code in weak,forward_to_baseline=forward,
                               baseline_held_return=closes.at[closeout,code]/closes.at[entry,code]-1,
                               switched_return=closes.at[due,code]/closes.at[entry,code]-1,
                               days_advanced=calendar.searchsorted(closeout)-calendar.searchsorted(due)))
    revised={}
    for code, due in sorted(due_by_code.items(),key=lambda row:row[1]):
        revised.setdefault(due,[]).append(code)
    return revised,events


def account_differences(rows):
    data=pd.DataFrame(rows)
    years=[]
    for case in data.query("window=='long' and bps==0").itertuples():
        nav=pd.read_parquet(ROOT/case.source/'daily_nav.parquet').set_index('date').value
        balances=nav.groupby(nav.index.year).last()
        differential=balances/balances.shift(fill_value=case.capital)-1
        years.extend(dict(strategy=case.strategy,capital=case.capital,year=y,net=v)
                     for y,v in differential.items())
    save(years,'连续账户逐年.csv')
    months=[]
    for case in data.query("window=='june' and bps==0").itertuples():
        nav=pd.read_parquet(ROOT/case.source/'daily_nav.parquet').set_index('date').value
        months.extend(dict(strategy=case.strategy,capital=case.capital,month=str(m),balance=v)
                      for m,v in nav.groupby(nav.index.to_period('M')).last().items())
    save(months,'六月起月末资金.csv')


def run():
    OUT.mkdir(exist_ok=True)
    _,panel,gold,known,latest=load_data()
    calendar=known.union(pd.DatetimeIndex(panel.date.unique())).sort_values()
    series={code:g.set_index('date').sort_index() for code,g in
            panel[panel.ts_code.isin(gold.index)].groupby('ts_code')}
    history=pd.read_csv(R/'research_s002_top2_risk_audit_results/高广度样本覆盖.csv',
                        parse_dates=['signal','entry'])
    legs=pd.read_csv(R/'research_s002_top2_risk_audit_results/高广度逐月逐席位.csv',
                     parse_dates=['signal']).query('rank<=2')
    pool=set(legs.code)|{'510300.SH','510500.SH'}
    closes=panel[panel.ts_code.isin(pool)].pivot(index='date',columns='ts_code',values='adj_close')
    closes=closes.reindex(calendar)

    archive=pd.read_csv(R/'research_s002_equal_gold_shadow_results/区间与压力账户.csv')
    baseline=archive.query("strategy=='shadow' and window in ['long','5y','3y','1y','june'] and bps in [0,15]").copy()
    assert len(baseline)==14 and baseline.end.eq(str(latest.date())).all()
    baseline['strategy']='E007'
    rows=baseline.to_dict('records')
    signals, targets, planned = {}, {}, {}

    def target(raw, prices, gold_catalog):
        stamp=raw['signal_date']
        if stamp not in targets:
            targets[stamp]=weights(candidate_target(raw,prices,gold_catalog))
        return targets[stamp]

    def filter_exit(model, weekly, *, end, arm):
        if model['branch']!='industry':
            return weekly
        stamp=pd.Timestamp(model['signal_date'])
        entry=calendar[calendar.searchsorted(stamp,side='right')]
        following=calendar[(calendar>entry)&(calendar.to_period('M')>entry.to_period('M'))]
        stop=following[0] if len(following) else pd.Timestamp.max
        key=(stamp,end,arm)
        if key not in planned:
            planned[key]=plan_exits(model,weekly,closes,calendar,entry,stop,end,arm)
        return planned[key][0]

    for case in baseline.itertuples():
        start,end=pd.Timestamp(case.requested_start),pd.Timestamp(case.end)
        for arm in ARMS:
            path=OUT/'ledgers'/f'{case.window}_{arm}_{case.capital}_{case.bps}'
            addon=gold_schedule(series,calendar,end,start,None,[])
            stats=ensure(panel,end,gold=gold,calendar=calendar,capital=case.capital,start=start,
                         signals=signals,research_output=path,target_transform=target,
                         additional_plans=addon,slippage_bps=case.bps,
                         research_weekly_exit_filter=partial(filter_exit,end=end,arm=arm))
            row,_=performance_files(case.window,start,case.capital,arm,1,stats,path)
            assert (row['start'],row['end'],row['observations'])==(case.start,case.end,case.observations)
            rows.append(dict(row,bps=case.bps,source=str(path.relative_to(ROOT))))
        print(case.window,case.capital,case.bps,flush=True)
    save(rows,'双本金账户.csv')
    account_differences(rows)
    events=[]
    for event in history.itertuples():
        # Recreate event audit even when the cached ledgers were loaded in this invocation.
        if event.signal not in signals:
            from etf_daily_review import select,apply_target_weights
            base_path=ROOT/'data/etf_broad_validation'
            meta=pd.read_parquet(base_path/'selected_metadata.parquet').set_index('ts_code')
            extra=base_path/'coverage_expansion'
            manifest=pd.read_json(extra/'manifest.json',typ='series')
            if event.signal>pd.Timestamp(manifest.history_through):
                meta=pd.concat([meta,pd.read_parquet(extra/'metadata.parquet').set_index('ts_code')])
            source=panel[panel.date.between(event.signal-pd.Timedelta(days=400),event.signal)]
            signals[event.signal]=select(source,meta,event.signal,include_betas=True,include_representatives=True)
            apply_target_weights(signals[event.signal])
        model=target(signals[event.signal],panel,gold)
        assert [x['code'] for x in model['targets']]==legs[legs.signal.eq(event.signal)].sort_values('rank').code.tolist()
        entry=event.entry
        stop=calendar[(calendar>entry)&(calendar.to_period('M')>entry.to_period('M'))][0]
        weekly=weekly_exits(model,closes,calendar,entry,stop,latest)
        for arm in ARMS:
            rule,event_log=plan_exits(model,weekly,closes,calendar,entry,stop,latest,arm)
            assert rule==filter_exit(model,weekly,end=latest,arm=arm)
            events.extend(event_log)
    save(events,'提前成交与反弹机会成本.csv')


def restore_largest_rebound():
    """Sensitivity: restore original execution for the identified Dec-2021 event."""
    _,panel,gold,known,latest=load_data()
    calendar=known.union(pd.DatetimeIndex(panel.date.unique())).sort_values()
    history=pd.read_csv(R/'research_s002_top2_risk_audit_results/高广度逐月逐席位.csv').query('rank<=2')
    pool=set(history.code)|{'510300.SH','510500.SH'}
    closes=panel[panel.ts_code.isin(pool)].pivot(index='date',columns='ts_code',values='adj_close').reindex(calendar)
    series={code:g.set_index('date').sort_index() for code,g in
            panel[panel.ts_code.isin(gold.index)].groupby('ts_code')}
    signals, targets, plans = {}, {}, {}

    def target(raw, prices, gold_catalog):
        stamp=raw['signal_date']
        if stamp not in targets:
            targets[stamp]=weights(candidate_target(raw,prices,gold_catalog))
        return targets[stamp]

    def filter_exit(model, weekly):
        stamp=model['signal_date']
        if model['branch']!='industry' or stamp=='2021-11-30':
            return weekly
        if stamp not in plans:
            entry=calendar[calendar.searchsorted(pd.Timestamp(stamp),side='right')]
            future=calendar[(calendar>entry)&(calendar.to_period('M')>entry.to_period('M'))]
            stop=future[0] if len(future) else pd.Timestamp.max
            plans[stamp]=plan_exits(model,weekly,closes,calendar,entry,stop,latest,'sync_full')[0]
        return plans[stamp]

    rows=[]
    start=pd.Timestamp('2020-01-01')
    for bps in (0,15):
        for capital in (10000,100000):
            path=OUT/'ledgers'/f'long_sync_full_restore_202112_{capital}_{bps}'
            addon=gold_schedule(series,calendar,latest,start,None,[])
            result=ensure(panel,latest,gold=gold,calendar=calendar,capital=capital,start=start,
                          signals=signals,research_output=path,target_transform=target,
                          additional_plans=addon,research_weekly_exit_filter=filter_exit,slippage_bps=bps)
            row,_=performance_files('long',start,capital,'sync_full_restore_202112',1,result,path)
            rows.append(dict(row,bps=bps,source=str(path.relative_to(ROOT))))
            print(capital,bps,flush=True)
    save(rows,'恢复最大反弹月压力.csv')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        if sys.argv[1:]==['--restore-largest-rebound']:
            restore_largest_rebound()
        else:
            run()
