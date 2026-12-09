"""E007 comparable industry selection and gold holding-period research."""
from functools import partial
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from track_s002_equal_gold_shadow import (
    CAPITALS, OUT as SHADOW, RESULTS, ROOT, candidate_target, ensure, gold_exit,
    gold_schedule, load_data, observe, weights, write_metrics,
)
from audit_s002_top2_risk import actual_exits
from etf_review_candidate import weekly_exits


OUT=RESULTS/'research_e007_selection_gold_holding_results'
PRIOR=RESULTS/'research_s002_top2_risk_audit_results'


def write(data,name):
    pd.DataFrame(data).to_csv(OUT/name,index=False,encoding='utf-8-sig')


def gold_alternative(series, start, kind, logs):
    previous, sold, peak = None, None, None
    def schedule(model,p,calendar,entry,latest):
        nonlocal previous,sold,peak
        if entry<start:
            return
        if model['branch']!='gold':
            previous,sold,peak=None,None,None
            return
        c=model['targets'][0]['code']
        q=series[c].adj_close
        fresh=c!=previous or (sold is not None and sold<entry)
        if fresh:
            peak=q.at[entry]
        normal=next(gold_exit(model,p,calendar,entry,latest,kind='gold_double',series=series,events=set()),None)
        chosen=normal
        reason='weekly' if normal else 'hold'
        sessions=calendar[(calendar>=entry)&(calendar<=latest)&(calendar.to_period('M')==entry.to_period('M'))]
        quotes=q.reindex(sessions)
        if not quotes.gt(0).all():
            raise ValueError(f'Missing adjusted close for gold: {c}, {entry}')
        for day,price in quotes.items():
            if chosen is not None and day>=chosen[1]:
                break
            peak=max(peak,price)
            if kind=='daily_double':
                hist=q.reindex(calendar[calendar<=day][-21:])
                if len(hist)!=21 or not hist.gt(0).all():
                    continue
                r=np.log(hist).diff().dropna()
                crossed=r.iloc[:15].sum()<0 and r.iloc[-5:].sum()<0
            else:
                crossed=price/peak-1<=-.05
            if not crossed:
                continue
            following=calendar[calendar>day]
            if not len(following) or following[0].to_period('M')!=entry.to_period('M'):
                break
            if normal is None or following[0]<normal[1]:
                chosen=(day,following[0],[])
                reason=kind
            # If equal to weekly, there can be no strictly earlier opportunity on a later day.
            break
        previous,sold=c,chosen[1] if chosen else None
        normal_due=normal[1] if normal else pd.NaT
        future=calendar[(calendar>entry)&(calendar.to_period('M')>entry.to_period('M'))]
        endpoint=min(latest,normal_due if normal else future[0] if len(future) else latest)
        due=chosen[1] if chosen else pd.NaT
        signal=chosen[0] if chosen else pd.NaT
        effect=np.nan
        if reason==kind and due<=latest:
            compared=q.reindex([due,endpoint])
            if not compared.gt(0).all():
                raise ValueError(f'Invalid counterfactual endpoint: {c}, {due}, {endpoint}')
            effect=1-compared.iloc[-1]/compared.iloc[0]
        day_in_month=int(sessions.searchsorted(signal)) if pd.notna(signal) else None
        logs.append(dict(kind=kind,entry=entry,code=c,fresh=fresh,check=signal,trade=due,
                         reason=reason,baseline_weekly_trade=normal_due,compare_end=endpoint,
                         avoided_loss_or_missed_gain=effect,signal_offset=day_in_month))
        if chosen:
            yield chosen
    return schedule


def historical_industry(panel,calendar,latest,signals,coverage,adjusted):
    rows=[]
    for event in coverage.itertuples():
        stamp=pd.Timestamp(event.signal)
        entry=pd.Timestamp(event.entry)
        later=calendar[(calendar>entry)&(calendar.to_period('M')>entry.to_period('M'))]
        if not len(later) or later[0]>latest:
            continue
        stop=later[0]
        sig=signals[stamp]
        reps=sig['research_representatives']
        ranked=[r['code'] for r in sig['targets']]
        assert len(reps)==event.representatives
        assert set(event.codes.split('|'))==set(r['code'] for r in reps)
        all_exits=weekly_exits({'branch':'industry','targets':reps},adjusted,calendar,entry,stop,latest)
        exit_by_code={c:d for d,codes in all_exits.items() for c in codes}
        raw=sorted(reps,key=lambda r:(not r['persistent'],-r['return20'],r['vol20'],r['code']))
        raw_codes=[r['code'] for r in raw[:2]]
        for r in reps:
            code=r['code']
            exit=exit_by_code.get(code,stop)
            values=adjusted[code].reindex([entry,exit,stop])
            if not values.gt(0).all():
                rows.append(dict(signal=stamp,entry=entry,code=code,industry=r['category'],
                                 status='missing_actual_endpoint'))
                continue
            rows.append(dict(signal=stamp,entry=entry,code=code,industry=r['category'],status='ok',
                             selected=code in ranked[:2],raw=code in raw_codes,ranked_five=code in ranked,
                             exit=exit,stop=stop,r_exit=values.iloc[1]/values.iloc[0]-1,
                             r_hold=values.iloc[2]/values.iloc[0]-1,
                             cash_advantage=(values.iloc[1]-values.iloc[2])/values.iloc[0],
                             post_exit_return=values.iloc[2]/values.iloc[1]-1))
    x=pd.DataFrame(rows)
    write(x,'行业同日全池逐席位.csv')
    cases=[]
    rng=np.random.default_rng(7007)
    sim={key:[] for key in ('all','five')}
    for month,e in x.groupby('entry'):
        if not e.status.eq('ok').all():
            continue
        selected=e[e.selected]
        row=dict(entry=month,year=month.year,pool=len(e),case_month=str(month.to_period('M')),
                 e007=selected.r_exit.mean(),raw=e.loc[e.raw,'r_exit'].mean(),
                 same_pool=e.r_exit.mean(),five_pool=e.loc[e.ranked_five,'r_exit'].mean(),
                 e007_hold=selected.r_hold.mean(),exit_cash_advantage=selected.cash_advantage.mean(),
                 exits=int(selected.exit.lt(selected.stop).sum()))
        for key, group in [('all',e),('five',e[e.ranked_five])]:
            v=group.r_exit.to_numpy()
            pair=(v[:,None]+v[None,:])/2
            possibilities=pair[np.triu_indices(len(v),k=1)]
            sim[key].append(rng.choice(possibilities,size=20000))
            row[f'rank_{key}']=np.mean(possibilities<=row['e007']+1e-12)
        cases.append(row)
    summary=pd.DataFrame(cases)
    assert len(summary)>0
    write(summary,'行业逐月同池对照.csv')
    runs=[]
    for mask_name,mask in [('all',summary.entry.notna()),
                           ('ex_aug2025',~summary.case_month.eq('2025-08')),
                           ('ex_2025',summary.year.ne(2025))]:
        obs=summary[mask]
        for key, competitor in [('all','same_pool'),('five','five_pool'),('raw','raw')]:
            delta=obs.e007-obs[competitor]
            year_data=pd.DataFrame({'d':delta,'year':obs.year}).groupby('year').d.agg(['sum','size'])
            bootstrap=rng.integers(len(year_data),size=(20000,len(year_data)))
            means=year_data['sum'].to_numpy()[bootstrap].sum(axis=1)/year_data['size'].to_numpy()[bootstrap].sum(axis=1)
            null=np.array(sim[key])[mask.to_numpy()].mean(axis=0) if key in sim else None
            p=np.nan if null is None else (1+np.sum(null>=obs.e007.mean()))/(len(null)+1)
            runs.append(dict(sample=mask_name,comparator=key,months=len(obs),years=len(year_data),
                             top2_mean=obs.e007.mean(),comparator_mean=obs[competitor].mean(),
                             gap=delta.mean(),wins=int(delta.gt(0).sum()),
                             lower=np.quantile(means,.025),upper=np.quantile(means,.975),
                             conditional_permutation_tail=p))
    write(runs,'行业条件置换与年度块区间.csv')


def gold_path(events,series,calendar,latest):
    rows=[]
    weekly_log=pd.read_csv(SHADOW/'黄金事件_shadow.csv',parse_dates=['entry','exit'])
    for r in weekly_log.itertuples():
        following=calendar[calendar>r.entry]
        next_month=following[following.to_period('M')!=r.entry.to_period('M')]
        stop=next_month[0] if len(next_month) else latest
        end=min(stop,latest)
        q=series[r.code].adj_close
        prices=q.reindex(calendar[(calendar>=r.entry)&(calendar<=end)])
        assert prices.gt(0).all()
        gain=prices/prices.iloc[0]-1
        dd=prices/prices.cummax()-1
        hit_day=dd.index[dd.le(-.05)]
        age=None if not len(hit_day) else prices.index.get_loc(hit_day[0])
        exit_gain=np.nan if pd.isna(r.exit) else 1-prices.iloc[-1]/prices.at[r.exit]
        rows.append(dict(entry=r.entry,code=r.code,fresh=r.fresh,monthly_close=end,
                         sessions=len(prices)-1,loss_trough=dd.min(),trough_day=dd.idxmin(),
                         first_5pct_dd_age=age,first_five_dd=dd.iloc[:6].min(),net_hold=gain.iloc[-1],
                         weekly_exit=r.exit,weekly_vs_monthly_exit=exit_gain))
    write(rows,'黄金逐段路径与周退反事实.csv')
    table=pd.DataFrame(events)
    write(table,'黄金提前退出反事实.csv')


def run():
    OUT.mkdir(exist_ok=True)
    inputs=load_data()
    observe(inputs)
    _,panel,gold,calendar,latest=inputs
    calendar=calendar.union(pd.DatetimeIndex(panel.date.unique())).sort_values()
    series={c:g.set_index('date').sort_index() for c,g in panel[panel.ts_code.isin(gold.index)].groupby('ts_code')}
    base=pd.read_csv(SHADOW/'区间与压力账户.csv')
    old=pd.read_csv(PRIOR/'双本金压力回测.csv')
    coverage=pd.read_csv(PRIOR/'高广度样本覆盖.csv',parse_dates=['signal','entry'])
    legs=pd.read_csv(PRIOR/'高广度逐月逐席位.csv',parse_dates=['entry','exit','horizon'])
    e007=base.query('strategy=="shadow" and window=="long" and bps==0')
    exit_accounts={('E007',r.capital):ROOT/r.source for r in e007.itertuples()}
    write(actual_exits(legs[legs['rank'].le(2)],exit_accounts),'E007周退现金与收益.csv')
    signals,cache={},{}
    quotes=panel[panel.ts_code.isin(set('|'.join(coverage.codes).split('|'))|{'510300.SH','510500.SH'})]
    adj=quotes.pivot(index='date',columns='ts_code',values='adj_close')
    def allocate(raw,p,g,*,rule):
        d=raw['signal_date']
        if d not in cache:
            cache[d]=weights(candidate_target(raw,p,g))
        result=cache[d]
        if rule!='raw_weekly' or result['branch']!='industry':
            return result
        chosen=sorted(raw['research_representatives'],
                      key=lambda r:(not r['persistent'],-r['return20'],r['vol20'],r['code']))[:2]
        return {**result,'targets':[dict(r,target_weight=.5) for r in chosen]}
    rows,events,months=[],[],[]
    windows={'long':pd.Timestamp('2020-01-01'),
             **{f'{n}y':latest-pd.DateOffset(years=n) for n in (5,3,1)},'june':pd.Timestamp('2026-06-01')}
    for window,start in windows.items():
        for arm in ('weekly','daily_double','peak5','raw_weekly','monthly_gold'):
            bps_values=(0,15,30) if window in ('long','june') else (0,)
            for bps in bps_values:
                for capital in CAPITALS:
                    source=base if arm=='weekly' else old
                    reuse=source[(source.window.eq(window))&
                                 (source.strategy.eq('shadow' if arm=='weekly' else 'equal'))&
                                 source.capital.eq(capital)&source.bps.eq(bps)&source.end.eq(str(latest.date()))]
                    if arm in ('weekly','monthly_gold') and len(reuse)==1:
                        record=reuse.iloc[0].to_dict()
                        record['strategy']=arm
                        nav=pd.read_parquet(ROOT/record['source']/'daily_nav.parquet').set_index('date')
                        if window=='long' and arm=='weekly' and capital==10000 and bps==0:
                            # Populate the original signal dictionary for all comparable dates.
                            meta=ROOT/'data/etf_broad_validation'
                            from etf_daily_review import select,apply_target_weights
                            orig=pd.read_parquet(meta/'selected_metadata.parquet').set_index('ts_code')
                            exp=meta/'coverage_expansion'
                            expanded=pd.concat([orig,pd.read_parquet(exp/'metadata.parquet').set_index('ts_code')])
                            through=pd.Timestamp(json.loads((exp/'manifest.json').read_text(encoding='utf-8'))['history_through'])
                            for time in coverage.signal:
                                t=select(panel,expanded if time>through else orig,time,include_betas=True,include_representatives=True)
                                apply_target_weights(t)
                                signals[time]=t
                            historical_industry(panel,calendar,latest,signals,coverage,adj)
                    else:
                        path=OUT/'ledgers'/f'{window}_{arm}_{capital}_{bps}'
                        picks=[]
                        addon=(gold_alternative(series,start,arm,picks) if arm in ('daily_double','peak5')
                               else gold_schedule(series,calendar,latest,start,None,[]) if arm=='raw_weekly' else None)
                        result=ensure(panel,latest,gold=gold,calendar=calendar,capital=capital,start=start,
                                      signals=signals,research_output=path,target_transform=partial(allocate,rule=arm),
                                      additional_plans=addon,slippage_bps=bps)
                        record,nav=write_metrics(window,start,latest,arm,capital,bps,path,result)
                        if window=='long' and capital==10000 and bps==0 and arm in ('daily_double','peak5'):
                            efile=OUT/f'黄金事件_{arm}.csv'
                            if picks:
                                write(picks,efile.name)
                            events.extend(pd.read_csv(efile).to_dict('records'))
                    rows.append(record)
                    if window=='june' and bps==0:
                        months.extend(dict(rule=arm,capital=capital,month=str(month),balance=value)
                                      for month,value in nav.value.groupby(nav.index.to_period('M')).last().items())
            write(rows,'双本金账户对照.csv')
            print(window,arm,flush=True)
    gold_path(events,series,calendar,latest)
    write(months,'六月起月末余额.csv')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
