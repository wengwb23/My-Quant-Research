"""Explain E007 and S002 flat 2026 NAV and test cash-period execution alternatives."""
from functools import partial

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research_e007_synced_exit import ROOT,R,load_data,ensure,performance_files
from etf_review_candidate import candidate_target,e007_weights,e007_gold_exit,e007_gold_plans,gold_signal
from etf_daily_review import select,apply_target_weights

OUT=R/'research_s002_e007_cash_stagnation'
S003=R/'research_e007_s002_s003_comparison'
MONEY='511880.SH'
FIELDS=['date','ts_code','close','adj_close','adj_factor','vol','amount']


def write(rows,name):
    pd.DataFrame(rows).to_csv(OUT/name,index=False,encoding='utf-8-sig')


def money_quotes(panel,dates):
    archive=ROOT/'data/etf_full_history_2010/daily'/f'{MONEY}.parquet'
    chunks=[pd.read_parquet(archive,columns=FIELDS)]
    money_base=chunks[0].date.max()
    for path in sorted((ROOT/'data/etf_daily_updates').glob('????????_prices.parquet')):
        if pd.Timestamp(path.name[:8])<=money_base:
            continue
        q=pd.read_parquet(path,columns=FIELDS)
        chunks.append(q.loc[q.ts_code.eq(MONEY)])
    money=pd.concat(chunks,ignore_index=True).drop_duplicates('date',keep='last').set_index('date')
    valid=(money.close.gt(0)&money.adj_factor.gt(0)&money.vol.gt(0)).reindex(dates,fill_value=False)
    assert valid[dates>=pd.Timestamp('2020-01-01')].all(), 'Money ETF price history has missing marks'
    money=money.reset_index()
    return pd.concat([panel[panel.ts_code.ne(MONEY)],money[money.date.isin(dates)]],ignore_index=True)


def year_signals(stock,quotes,gold,dates,latest):
    meta_path=ROOT/'data/etf_broad_validation'
    meta=pd.read_parquet(meta_path/'selected_metadata.parquet').set_index('ts_code')
    extra=meta_path/'coverage_expansion'
    expanded=pd.concat([meta,pd.read_parquet(extra/'metadata.parquet').set_index('ts_code')])
    archive=R/'research_current_gold_defense_results/逐月覆盖和信号.csv'
    recorded=pd.read_csv(archive,parse_dates=['signal']).set_index('signal')
    through=pd.Timestamp(pd.read_json(extra/'manifest.json',typ='series').history_through)
    px=quotes.pivot(index='date',columns='ts_code',values='adj_close')
    benchmarks=stock[stock.ts_code.isin(['510300.SH','510500.SH'])].pivot(index='date',columns='ts_code',values='adj_close')
    rows=[]
    for signal in dates.to_series().groupby(dates.to_period('M')).last():
        if not pd.Timestamp('2025-12-31')<=signal<latest:
            continue
        i=dates.searchsorted(signal)
        entry=dates[i+1]
        if signal in recorded.index:
            old=recorded.loc[signal]
            breadth,representatives=old.breadth,old.representatives
        else:
            target=select(stock,expanded if signal>through else meta,signal)
            breadth,representatives=target['breadth'],target['representatives']
        code,g20,g60=gold_signal(quotes,gold,signal)
        regime='industry' if breadth>=.7 else 'gold' if g20>0 and g60>0 else 'cash'
        follow=dates[(dates>entry)&(dates.to_period('M')>entry.to_period('M'))]
        stop=min(follow[0] if len(follow) else latest,latest)
        rec=dict(signal=signal,entry=entry,month=str(entry.to_period('M')),breadth=breadth,
                 reps=representatives,gold=code,gold20=g20,gold60=g60,regime=regime,end=stop)
        for label,series in (('300',benchmarks['510300.SH']),('500',benchmarks['510500.SH']),('gold_hold',px[code])):
            rec[label]=series.loc[stop]/series.loc[entry]-1
        rows.append(rec)
    write(rows,'2026逐月平线归因.csv')


def run():
    OUT.mkdir(exist_ok=True)
    _,stock,gold,known,latest=load_data()
    dates=pd.DatetimeIndex(stock.date.unique()).sort_values()
    calendar=dates.union(known)
    quotes=stock[stock.ts_code.isin(gold.index)]
    gold_close=quotes.pivot(index='date',columns='ts_code',values='adj_close')
    panel=money_quotes(stock,dates)
    year_signals(stock,quotes,gold,dates,latest)
    reference=pd.read_csv(S003/'统一账户指标.csv',dtype={'window':str})
    base=reference[reference.strategy.isin(['S002','E007'])&
                   reference.window.isin(['long','5y','3y','1y','3m','june','2026'])]
    assert len(base)==36 and base.end.eq(str(latest.date())).all()
    rows=base.assign(arm='baseline').to_dict('records')
    signals,targets,seen_weeks,probes={},{},{},{}

    def original(raw,p,catalog):
        stamp=raw['signal_date']
        if stamp not in targets:
            targets[stamp]=candidate_target(raw,p,catalog)
        return targets[stamp]

    def target_model(raw,p,catalog,*,strategy,arm):
        model=original(raw,p,catalog)
        if model['branch']=='cash' and arm=='money':
            return {**model,'branch':'money_etf_research','targets':[{'code':MONEY,'target_weight':1.}]}
        return e007_weights(model) if strategy=='E007' else model

    def weekly_states(entry,stop,end):
        if entry not in seen_weeks:
            weeks=[]
            for i in range(calendar.searchsorted(entry),len(calendar)-1):
                check,due=calendar[i:i+2]
                if due>=stop or due>end:
                    break
                if check.to_period('W')==due.to_period('W'):
                    continue
                code,r20,r60=gold_signal(quotes,gold,check)
                weeks.append((check,due,code,r20,r60))
            seen_weeks[entry]=weeks
        return seen_weeks[entry]

    def add_plans(model,p,cal,entry,end,*,strategy,arm,start):
        if entry<start:
            return
        if strategy=='E007' and model['branch']=='gold':
            yield from e007_gold_plans(model,p,cal,entry,end)
        if model['branch']!='cash' or arm not in ('weekly1','weekly2'):
            return
        next_month=cal[cal.to_period('M')>entry.to_period('M')]
        stop=next_month[0] if len(next_month) else pd.Timestamp.max
        streak=0
        prev=None
        needed=1 if arm=='weekly1' else 2
        for check,due,code,r20,r60 in weekly_states(entry,stop,end):
            eligible=r20>0 and r60>0
            streak=(streak+1 if code==prev else 1) if eligible else 0
            prev=code
            if streak<needed:
                continue
            mark=gold_close[code]
            if not mark.get(due,-1)>0:
                raise ValueError(f'Missing gold fill for {code} on {due.date()}')
            yield check,due,[{'code':code,'target_weight':1.}]
            exit_dates=e007_gold_exit(mark,cal,due,end) if strategy=='E007' else None
            if exit_dates:
                yield *exit_dates,[]
            terminal=exit_dates[1] if exit_dates else min(stop,end)
            if terminal>end:
                terminal=end
            ret=mark.loc[terminal]/mark.loc[due]-1
            probes[strategy,arm,entry]=dict(strategy=strategy,arm=arm,entry=entry,signal=check,
                                           due=due,gold=code,gold20=r20,gold60=r60,close=terminal,gross=ret)
            break

    for c in base.itertuples():
        start,end=pd.Timestamp(c.requested_start),pd.Timestamp(c.end)
        arms=['money','weekly1']
        if c.window in ('long','june','2026') and c.bps==0:
            arms.append('weekly2')
        # Existing year and recent records only come in the zero-slippage schedule.
        for arm in arms:
            path=OUT/'ledgers'/f'{c.window}_{c.strategy}_{arm}_{c.capital}_{c.bps}'
            p=panel if arm=='money' else stock
            result=ensure(p,end,gold=gold,calendar=calendar,capital=c.capital,start=start,
                          signals=signals,research_output=path,slippage_bps=c.bps,
                          target_transform=partial(target_model,strategy=c.strategy,arm=arm),
                          additional_plans=partial(add_plans,strategy=c.strategy,arm=arm,start=start))
            row,_=performance_files(c.window,start,c.capital,c.strategy,1,result,path)
            assert (row['start'],row['end'],row['observations'])==(c.start,c.end,c.observations)
            rows.append(dict(row,bps=c.bps,arm=arm,source=str(path.relative_to(ROOT))))
        print(c.window,c.strategy,c.capital,c.bps,flush=True)
    write(rows,'双本金账户.csv')
    # Generate a stable event audit even if the account folders were all served from cache.
    audit=pd.read_csv(R/'research_s003_top2_accounts_results/逐月信号核对.csv',parse_dates=['signal'])
    rate_coverage=dates[dates<latest]
    for signal in audit.signal:
        entry=dates[dates.searchsorted(signal,side='right')]
        for strategy in ('S002','E007'):
            for arm in ('weekly1','weekly2'):
                list(add_plans({'branch':'cash'},stock,calendar,entry,latest,
                               strategy=strategy,arm=arm,start=rate_coverage[0]))
    write(probes.values(),'周度黄金实际触发.csv')
    records=pd.DataFrame(rows)
    monthly=[]
    for c in records[records.window.eq('june')&records.bps.eq(0)].itertuples():
        nav=pd.read_parquet(ROOT/c.source/'daily_nav.parquet').set_index('date').value
        monthly.extend(dict(strategy=c.strategy,arm=c.arm,capital=c.capital,month=str(m),balance=v)
                       for m,v in nav.groupby(nav.index.to_period('M')).last().items())
    write(monthly,'六月起月末资金.csv')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
