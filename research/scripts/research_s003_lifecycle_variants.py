"""Fixed S003 trigger, sizing and exit counterfactuals using the independent ledger."""
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from etf_personal_backtest import ensure
from etf_review_candidate import weekly_exits
from research_s003_dividend_diversification import build_pair,load_data,performance_files
from research_s003_long_timer import ARCHIVE


R=ROOT/'research/results'
OUT=R/'research_s003_lifecycle_variants_results'
PRIOR=R/'research_s003_concentration_budget_results'
PULSE=R/'research_s003_long_timer_results/逐月红利指数代表.csv'
RULES=('base','two_index_pulse','confirmation','staged','hold_month','reentry')


def write(data,name):
    pd.DataFrame(data).to_csv(OUT/name,index=False,encoding='utf-8-sig')


def transform(raw,p,g,*,rule,pulses,base_target):
    target=base_target(raw,p,g)
    if target['branch']!='dividend_research':
        return target
    code=target['targets'][0]
    if rule=='hold_month':
        return {**target,'research_weekly_exit':False}
    if rule=='two_index_pulse':
        day=pd.Timestamp(raw['signal_date'])
        count=pulses.get(day)
        if count is None:
            raise ValueError(f'No contemporaneous breadth snapshot: {day.date()}')
        if count<2:
            return {**target,'branch':'cash','targets':[],'research_weekly_exit':False}
    if rule=='confirmation':
        return {**target,'targets':[],'research_weekly_exit':False,'pending_red':dict(code)}
    if rule=='staged':
        return {**target,'targets':[dict(code,target_weight=.5)]}
    return target


def first_week_ends(calendar, after, stop, available, *, strict):
    for day in calendar[(calendar>after if strict else calendar>=after)&
                        (calendar<stop)&(calendar<=available)]:
        j=calendar.get_loc(day)+1
        if j<len(calendar):
            due=calendar[j]
            if due<stop and due<=available and due.to_period('W')!=day.to_period('W'):
                yield day,due


def monthly_extra(target,p,calendar,entry,latest,*,rule,adj,start,audit):
    if target['branch']!='dividend_research' or entry<start:
        return
    row=target['pending_red'] if rule=='confirmation' else target['targets'][0]
    c=row['code']
    ref={**target,'targets':[row],'research_weekly_exit':row['weekly_exit_ready']}
    stop=next(iter(calendar[(calendar>entry)&(calendar.to_period('M')!=entry.to_period('M'))]),
              pd.Timestamp.max)
    today=adj[c]
    original_exits=weekly_exits(ref,adj,calendar,entry,stop,latest)
    first_exit=next(iter(original_exits),None)
    if rule=='reentry':
        if first_exit is None or first_exit>latest:
            return
        checks=first_week_ends(calendar,first_exit,stop,latest,strict=True)
        anchor=first_exit
    else:
        checks=iter(list(first_week_ends(calendar,entry,stop,latest,strict=True))[:1])
        anchor=entry
    for check,due in checks:
        values=today.reindex([anchor,check,due])
        if not values.gt(0).all():
            raise ValueError(f'Missing actual red execution/signal quote {c} {due.date()}')
        higher=values.iloc[1]>values.iloc[0]
        stopped=rule=='staged' and first_exit is not None and first_exit<=due
        audit.append(dict(variant=rule,entry=entry,code=c,check=check,due=due,anchor=anchor,
                          mark_change=values.iloc[1]/values.iloc[0]-1,
                          original_exit=first_exit,eligible=bool(higher and not stopped)))
        if stopped:
            return
        if not higher:
            continue
        yield check,due,[dict(row,target_weight=1.)]
        if rule in ('confirmation','reentry'):
            future=weekly_exits(ref,adj,calendar,due,stop,latest)
            for exit_date in future:
                if exit_date<=latest:
                    yield calendar[calendar.get_loc(exit_date)-1],exit_date,[]
        return


def exact_september_start(latest):
    return latest-pd.DateOffset(months=3)


def run():
    OUT.mkdir(exist_ok=True)
    store,base,gold,calendar,latest=load_data()
    panel,original,_,_,coverage=build_pair(store,base,latest)
    calendar=calendar.union(pd.DatetimeIndex(panel.date.unique())).sort_values()
    prior=pd.read_csv(PRIOR/'账户指标.csv')
    pulse=pd.read_csv(PULSE,parse_dates=['signal']).query('scope==@ARCHIVE').copy()
    assert not pulse.duplicated(['signal','code']).any()
    pulse['trigger']=pulse.vol_ratio.between(1.2,2.0)
    counts=pulse.groupby('signal').trigger.sum().to_dict()
    codes=set(pulse.code)|{'510300.SH','510500.SH'}
    adj=panel[panel.ts_code.isin(codes)].pivot(index='date',columns='ts_code',values='adj_close')
    source=R/'research_s003_product_attribution_results/时点替代品.csv'
    old=pd.read_csv(source,parse_dates=['signal'])
    pulse_trace=old.assign(positive_independent_indices=old.signal.map(counts))
    write(pulse_trace,'现金月扩散与原信号.csv')
    assert pulse_trace.loc[pulse_trace.original,'positive_independent_indices'].notna().all()
    windows={'2020起':pd.Timestamp('2020-01-01'),
             **{f'近{k}年':latest-pd.DateOffset(years=k) for k in (5,3,1)},
             '2026六月起':pd.Timestamp('2026-06-01'),'近三个月':exact_september_start(latest)}
    marks,monthly,results,signals={},[],[],{}
    for window,start in windows.items():
        for rule in RULES:
            costs=(0,15) if window in ('2020起','2026六月起') else (0,)
            for bps in costs:
                for cap in (10000,100000):
                    e=prior[(prior.window.eq(window)) & prior.strategy.eq('original') &
                            prior.capital.eq(cap) & prior.bps.eq(bps) & prior.end.eq(str(latest.date())) &
                            prior.requested_start.eq(str(start.date()))]
                    if rule=='base' and len(e)==1:
                        path=ROOT/e.iloc[0].source
                        stats=json.loads((path/'summary.json').read_text(encoding='utf-8'))
                    else:
                        path=OUT/'ledgers'/f'{window}_{rule}_{cap}_{bps}'
                        audit=[]
                        addon=partial(monthly_extra,rule=rule,adj=adj,start=start,audit=audit) if rule in (
                            'confirmation','staged','reentry') else None
                        project=partial(transform,rule=rule,pulses=counts,base_target=original)
                        stats=ensure(panel,latest,gold=gold,calendar=calendar,capital=cap,start=start,
                                     signals=signals,research_output=path,target_transform=project,
                                     slippage_bps=bps,additional_plans=addon)
                        if window=='2020起' and bps==0 and cap==10000 and audit:
                            write(audit,f'事件_{rule}.csv')
                    row,nav=performance_files(window,start,cap,rule,1,stats,path)
                    results.append(dict(row,bps=bps,source=str(path.relative_to(ROOT))))
                    if bps==0 and window in ('2020起','2026六月起'):
                        marks[window,rule,cap]=nav.value
                    if bps==0 and window=='2026六月起':
                        monthly.extend(dict(capital=cap,rule=rule,month=str(m),balance=v)
                                       for m,v in nav.value.groupby(nav.index.to_period('M')).last().items())
            write(results,'双本金账户.csv')
            print(window,rule,flush=True)
    sensitivity=[]
    for (window,rule,cap),nav in marks.items():
        if rule=='base':
            continue
        ref=marks[window,'base',cap]
        month=nav.groupby(nav.index.to_period('M')).last()
        baseline=ref.groupby(ref.index.to_period('M')).last()
        increment=np.log((month/month.shift(fill_value=cap))/(baseline/baseline.shift(fill_value=cap)))
        last_date=nav.index[-1]
        later_dates=calendar[calendar>last_date]
        if not len(later_dates) or later_dates[0].to_period('M')==last_date.to_period('M'):
            increment=increment.iloc[:-1]
        one=increment.idxmax()
        sensitivity.append(dict(window=window,rule=rule,capital=cap,settled_months=len(increment),
                                changed_positive=int(increment.gt(1e-10).sum()),
                                changed_negative=int(increment.lt(-1e-10).sum()),
                                best_month=str(one),best_lift=float(increment.max()),
                                relative=float(np.expm1(increment.sum())),
                                without_best=float(np.expm1(increment.drop(one).sum()))))
    write(sensitivity,'剔除最大增量月份.csv')
    write(monthly,'六月起资金变动.csv')
    audit_coverage={key:int(value) for key,value in coverage.items()}
    audit_coverage.update(latest=str(latest.date()),panel=int(panel.ts_code.nunique()))
    (OUT/'覆盖.json').write_text(json.dumps(audit_coverage,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
