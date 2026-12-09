"""S002 50/50 gold-defense shadow and two first-week emergency counterfactuals."""
from datetime import datetime, time
from functools import partial
import hashlib
import json
import sys
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from audit_s002_top2_risk import risk_extremes
from etf_review_candidate import e007_gold_exit, e007_weights as weights
from research_s002_four_improvements import (
    CAPITALS, ROOT, RESULTS, candidate_target, ensure, gold_exit, load_data, performance_files,
)


OUT = RESULTS/'research_s002_equal_gold_shadow_results'
PRIOR = RESULTS/'research_s002_top2_risk_audit_results'
REGISTRY = OUT/'shadow'
CHINA = ZoneInfo('Asia/Shanghai')
RULE = {
    'id':'E007', 'base':'S002', 'risk_on':'Same A top two and industry double-weak exits',
    'industry_weights':[.5,.5], 'gold':'Same monthly gold choice, plus weekly own 15/5 double weak',
    'execution':'Signal close, next execution close; do not reenter within the month',
    'costs':{'commission':.0005,'minimum':5,'lot':100,'stamp':0,'slippage_bps':[0,15,30]},
    'capital':[10000,100000], 'emergency':'research only',
}


def write(data, name):
    pd.DataFrame(data).to_csv(OUT/name,index=False,encoding='utf-8-sig')


def digest(data):
    return hashlib.sha256(json.dumps(data,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def append_snapshot(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        with path.open('x',encoding='utf-8') as fp:
            json.dump({'snapshot':data,'sha256':digest(data)},fp,ensure_ascii=False,indent=2)
    record=json.loads(path.read_text(encoding='utf-8'))
    if digest(record['snapshot'])!=record['sha256']:
        raise ValueError(f'Frozen snapshot verification failed: {path.name}')
    return record['snapshot']


def register():
    start = append_snapshot(REGISTRY/'rule.json',{'rule':RULE,'registered_at':datetime.now(CHINA).isoformat()})
    if start['rule']!=RULE:
        raise ValueError('Existing E007 registration differs; create another version')
    return start


def ordered_without_sectors(target, original):
    reps = [r for r in target['research_representatives'] if r['category'] not in {'healthcare','telecom'}]
    leaders = sorted((r for r in reps if r['persistent']),key=lambda r:(-r['adjusted20'],r['vol20'],r['code']))
    others = sorted((r for r in reps if not r['persistent']),key=lambda r:(r['vol20'],r['code']))
    selected = leaders+others
    if len(selected)<5:
        raise ValueError('Stress case lacks five qualifying original-pool industries')
    return {**original,'targets':[dict(row,target_weight=w)
                                 for row,w in zip(selected,(.30,.25,.20,.15,.10))]}


def gold_schedule(series, known_calendar, end, start, emergency, events):
    """A fresh gold position is one that did not carry through from last month."""
    former_code, former_exit = None, None
    def schedule(model,p,calendar,entry,latest):
        nonlocal former_code, former_exit
        if entry<start:
            return
        if model['branch']!='gold':
            former_code,former_exit=None,None
            return
        code=model['targets'][0]['code']
        gold_exit_dates=e007_gold_exit(series[code].adj_close,calendar,entry,latest)
        fresh=former_code!=code or (former_exit is not None and former_exit<entry)
        original=(*gold_exit_dates,[]) if gold_exit_dates else None
        chosen=original
        observed=calendar[(calendar>=entry)&(calendar<=latest)&(calendar.to_period('M')==entry.to_period('M'))]
        quotes=series[code].adj_close.reindex(observed)
        if len(quotes) and not quotes.gt(0).all():
            raise ValueError(f'Missing executable gold path: {code}, {entry.date()}')
        early_trigger=None
        if emergency is not None and fresh:
            # Five full close-to-close observations after the execution close.
            for day,ret in (quotes.iloc[1:6]/quotes.iloc[0]-1).items():
                if ret>emergency:
                    continue
                following=calendar[calendar>day]
                if not len(following) or following[0].to_period('M')!=entry.to_period('M'):
                    break
                due=following[0]
                if original is None or due<original[1]:
                    chosen=(day,due,[])
                    early_trigger=float(ret)
                break
        former_code=code
        former_exit=chosen[1] if chosen is not None else None
        if chosen is not None:
            yield chosen
        check=chosen[0] if chosen is not None else pd.NaT
        due=chosen[1] if chosen is not None else pd.NaT
        normal_due=original[1] if original is not None else pd.NaT
        next_month=known_calendar[(known_calendar>entry)&(known_calendar.to_period('M')>entry.to_period('M'))]
        closeout=min(normal_due if pd.notna(normal_due) else next_month[0] if len(next_month) else end,end)
        pre_exit_return=np.nan
        decision_diff=np.nan
        if pd.notna(due) and due<=end:
            marks=series[code].adj_close.reindex([entry,due,closeout])
            if not marks.gt(0).all():
                raise ValueError(f'Cannot measure gold execution: {code}, {due.date()}')
            pre_exit_return=marks.iloc[1]/marks.iloc[0]-1
            if early_trigger is not None:
                decision_diff=1-marks.iloc[2]/marks.iloc[1]
        events.append(dict(entry=entry,code=code,fresh=fresh,signal=check,exit=due,normal_exit=normal_due,
                           comparison_close=closeout,mode='emergency' if early_trigger is not None else
                           'double_weak' if chosen is not None else 'hold',
                           trigger_return=early_trigger,entry_to_exit=pre_exit_return,
                           gross_exit_advantage=decision_diff))
    return schedule


def write_metrics(window,start,end,rule,cap,bps,path,stats):
    row,nav = performance_files(window,start,cap,rule,1,stats,path)
    return dict(row,bps=bps,source=str(path.relative_to(ROOT)),**risk_extremes(nav,[],cap)),nav


def backtest(inputs, *, annual_only=False, windows_only=False):
    _,panel,gold,calendar,latest=inputs
    series={c:x.set_index('date').sort_index() for c,x in panel[panel.ts_code.isin(gold.index)].groupby('ts_code')}
    dates=pd.DatetimeIndex(panel.date.unique()).sort_values()
    cache,signals={},{}
    stress_rules={'base_stress','shadow_stress'}
    shadow_rules={'shadow','emergency3','emergency4','shadow_stress'}
    prior=pd.read_csv(PRIOR/'双本金压力回测.csv')
    def project(target,p,g,*,rule):
        stamp=target['signal_date']
        if stamp not in cache:
            cache[stamp]=candidate_target(target,p,g)
        base=cache[stamp]
        if rule in stress_rules and base['branch']=='industry':
            if stamp=='2025-07-31':
                return {**base,'branch':'cash','targets':[]}
            base=ordered_without_sectors(target,base)
        return weights(base) if rule in shadow_rules else base

    rows, annual, balances, events = [],[],[],[]
    windows={'long':pd.Timestamp('2020-01-01'),
             **{f'{n}y':latest-pd.DateOffset(years=n) for n in (5,3,1)},
             'june':pd.Timestamp('2026-06-01')}
    def account(window,start,end,rule,cap,bps):
        previous=prior[(prior.window.eq(window))&prior.strategy.eq('base')&prior.bps.eq(bps)&
                       prior.capital.eq(cap)&prior.end.eq(str(end.date()))&
                       prior.requested_start.eq(str(start.date()))]
        if rule=='base' and len(previous)==1:
            path=ROOT/previous.iloc[0].source
            stats=json.loads((path/'summary.json').read_text(encoding='utf-8'))
        else:
            path=OUT/'ledgers'/f'{window}_{rule}_{cap}_{bps}'
            gold_events=[]
            stop={'emergency3':-.03,'emergency4':-.04}.get(rule)
            addon=gold_schedule(series,calendar,end,start,stop,gold_events) if rule in shadow_rules else None
            stats=ensure(panel,end,gold=gold,calendar=calendar,capital=cap,start=start,signals=signals,
                         research_output=path,target_transform=partial(project,rule=rule),
                         additional_plans=addon,slippage_bps=bps)
            if window=='long' and cap==10000 and bps==0 and rule in shadow_rules:
                # Cache-hit reruns still retain the prior event file.
                file=OUT/f'黄金事件_{rule}.csv'
                if gold_events or not file.exists():
                    write(gold_events,file.name)
                events.extend(pd.read_csv(file).assign(strategy=rule).to_dict('records'))
        return write_metrics(window,start,end,rule,cap,bps,path,stats)
    for window,start in ([] if annual_only else windows.items()):
        for rule in ('base','shadow','emergency3','emergency4','base_stress','shadow_stress'):
            costs=(0,15,30) if window in ('long','june') else (0,)
            for bps in costs:
                for cap in CAPITALS:
                    row,nav=account(window,start,latest,rule,cap,bps)
                    rows.append(row)
                    if window=='june' and bps==0:
                        balances.extend(dict(strategy=rule,capital=cap,month=str(month),balance=value)
                                        for month,value in nav.value.groupby(nav.index.to_period('M')).last().items())
            write(rows,'区间与压力账户.csv')
        print(window,flush=True)
    for year in ([] if windows_only else range(2020,latest.year+1)):
        start=pd.Timestamp(year,1,1)
        end=dates.asof(min(latest,pd.Timestamp(year,12,31)))
        for rule in ('base','shadow','emergency3','emergency4','base_stress','shadow_stress'):
            for bps in ((0,15,30) if rule in ('base','shadow','base_stress','shadow_stress') else (0,)):
                for cap in CAPITALS:
                    row,_=account(str(year),start,end,rule,cap,bps)
                    annual.append(row)
        write(annual,'逐年独立账户.csv')
        print(year,flush=True)
    if not annual_only:
        write(balances,'六月起月末资金.csv')
        write(events,'黄金首周与周退事件.csv')


def observe(inputs):
    from etf_daily_review import select,apply_target_weights
    from project_paths import ROOT as project
    _,panel,gold,calendar,latest=inputs
    registration=register()
    now=datetime.now(CHINA)
    freeze_dir=REGISTRY/'signals'
    registered=pd.Timestamp(registration['registered_at'])
    available=pd.DatetimeIndex(panel.date.unique()).sort_values()
    next_days=calendar[calendar>latest]
    if len(next_days) and latest.to_period('M')!=next_days[0].to_period('M'):
        entry=next_days[0]
        deadline=pd.Timestamp(datetime.combine(entry.date(),time(9,15)),tz=CHINA)
        published=pd.Timestamp(datetime.combine(latest.date(),time(15)),tz=CHINA)
        if max(published,registered)<=pd.Timestamp(now)<deadline:
            base_dir=project/'data/etf_broad_validation'
            exp=base_dir/'coverage_expansion'
            meta=pd.read_parquet(base_dir/'selected_metadata.parquet').set_index('ts_code')
            if (exp/'manifest.json').exists() and latest>pd.Timestamp(json.loads((exp/'manifest.json').read_text())['history_through']):
                meta=pd.concat([meta,pd.read_parquet(exp/'metadata.parquet').set_index('ts_code')])
            raw=select(panel,meta,latest,include_betas=True,include_representatives=True)
            apply_target_weights(raw)
            base=candidate_target(raw,panel,gold)
            append_snapshot(freeze_dir/f'{latest:%Y%m%d}.json',{
                'registered_hash':digest(registration),'recorded_at':now.isoformat(),
                'signal':str(latest.date()),'entry':str(entry.date()),'raw':raw,
                'base':base,'shadow':weights(base),
            })

    snapshots={}
    for f in sorted(freeze_dir.glob('*.json')):
        frozen=append_snapshot(f,{})
        snap_entry=pd.Timestamp(frozen['entry'])
        deadline=pd.Timestamp(datetime.combine(snap_entry.date(),time(9,15)),tz=CHINA)
        recorded=pd.Timestamp(frozen['recorded_at'])
        if frozen['registered_hash']!=digest(registration) or not registered<=recorded<deadline:
            raise ValueError(f'Invalid forward snapshot: {f.name}')
        snapshots[snap_entry]=frozen
    state=dict(registered_at=registration['registered_at'],latest_quote=str(latest.date()),
               frozen_entries=len(snapshots),entered_months=0,status='waiting_for_first_frozen_month_end')
    if snapshots:
        first=min(snapshots)
        observed=available[(available>=first)&(available<=latest)]
        scan=observed.to_series().groupby(observed.to_period('M')).first()
        missing=[day for day in scan if day not in snapshots]
        if missing:
            observed=observed[observed<min(missing)]
            state['first_missing_frozen_entry']=str(min(missing).date())
        if len(observed):
            end=observed[-1]
            series={c:x.set_index('date').sort_index() for c,x in panel[panel.ts_code.isin(gold.index)].groupby('ts_code')}
            registered_signal={pd.Timestamp(f['signal']):f['raw'] for f in snapshots.values()}
            by_signal={f['signal']:f for f in snapshots.values()}
            def locked(raw,p,g,*,arm):
                return by_signal[raw['signal_date']][arm]
            accounts=[]
            for arm in ('base','shadow'):
                for cap in CAPITALS:
                    folder=REGISTRY/'accounts'/f'{arm}_{cap}'
                    monthly=(gold_schedule(series,calendar,end,first,None,[]) if arm=='shadow' else None)
                    st=ensure(panel,end,gold=gold,calendar=calendar,capital=cap,start=first,
                              signals=registered_signal,research_output=folder,additional_plans=monthly,
                              target_transform=partial(locked,arm=arm))
                    row,_=write_metrics('forward',first,end,arm,cap,0,folder,st)
                    accounts.append(row)
            pd.DataFrame(accounts).to_csv(REGISTRY/'accounts.csv',index=False,encoding='utf-8-sig')
            state.update(status='forward' if not missing else 'missing_frozen_month',as_of=str(end.date()),
                         entered_months=sum(day<=end for day in snapshots))
        elif missing:
            state['status']='missing_frozen_month'
        else:
            state['status']='signal_frozen_waiting_for_entry'
    (REGISTRY/'status.json').write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(state,ensure_ascii=False),flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    register()
    with threadpool_limits(limits=1):
        inputs=load_data()
        observe(inputs)
        if '--observe' not in sys.argv:
            backtest(inputs,annual_only='--annual-only' in sys.argv,windows_only='--windows-only' in sys.argv)
