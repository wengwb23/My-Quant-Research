"""Test confirmation across two distinct dividend benchmarks on S003's existing entries."""
import json

import pandas as pd
from threadpoolctl import threadpool_limits

from etf_dividend_backtest import dividend_backtest_inputs
from etf_dividend_shadow import read_snapshot, shadow_catalog
from research_current_gold_defense import ROOT, ensure
from research_s003_dividend_diversification import load_data, performance_files


RESULTS = ROOT/'research/results'
OUT = RESULTS/'research_s003_trigger_breadth_results'
BASE, BROAD = '原红利接力', '双基准确认'


def audit_triggers(store, panel, latest):
    catalog = shadow_catalog(pd.read_parquet(store/'catalog.parquet'))
    cache = ROOT/'data/etf_daily_updates'
    paths = [store/'daily'/f'{code}.parquet' for code in catalog.index]
    paths += sorted((cache/'expanded_cash').glob('*.parquet'))
    cols = ['date','ts_code','adj_close','amount']
    frames = [pd.read_parquet(path, columns=cols) for path in paths if path.is_file()]
    history = pd.concat([*frames,panel[cols]],ignore_index=True)
    history = history[history.ts_code.isin(catalog.index)].drop_duplicates(['date','ts_code'],keep='last')
    dates = pd.DatetimeIndex(sorted(panel.date.unique()))
    close = history.pivot(index='date',columns='ts_code',values='adj_close').reindex(dates)
    amount = history.pivot(index='date',columns='ts_code',values='amount').reindex(dates)
    listed = pd.to_datetime(catalog.list_date.astype('string'),errors='coerce')
    ended = pd.to_datetime(catalog.delist_date.astype('string'),errors='coerce')
    known = RESULTS/'research_s002_dividend_attribution_results'/'红利时机与选品.csv'
    archived = pd.read_csv(known,parse_dates=['signal']).set_index('signal')
    summaries = []
    for dt, row in archived.loc[archived.index<latest].iterrows():
        cp = close.loc[:dt].tail(61)
        am = amount.loc[:dt].tail(60)
        eligible = (listed.le(dt)&(ended.isna()|ended.gt(dt))&
                    cp.gt(0).sum().eq(61).reindex(catalog.index,fill_value=False)&
                    am.tail(20).mean().ge(5000).reindex(catalog.index,fill_value=False))
        q = catalog.loc[eligible,['benchmark_key']].assign(amount20=am.tail(20).mean(),
                                                          vol_ratio=am.tail(5).mean()/am.mean())
        reps = q.sort_index().sort_values('amount20',ascending=False,kind='stable').drop_duplicates('benchmark_key')
        mild = reps.loc[reps.vol_ratio.between(1.2,2.0)]
        leader_index = catalog.at[row.leader,'benchmark_key']
        summaries.append(dict(signal=dt,source='重建',original_trigger=pd.notna(row.chosen),
                              index_count=len(reps),mild_count=len(mild),
                              outside_count=int(mild.benchmark_key.ne(leader_index).sum()),leader=row.leader,
                              mild_codes='|'.join(mild.index),leader_gross_month=row.leader_gross))
    for path in sorted((ROOT/'etf_daily_output/dividend_shadow').glob('[0-9]'*8+'.json')):
        snap = read_snapshot(path)
        dt = pd.Timestamp(snap['signal_date'])
        if dt>=latest or snap['regime']!='cash':
            continue
        tracks=snap['tracks']['V1']
        reps=pd.DataFrame(snap['pool']).query('representative')
        mild=reps[reps.vol_ratio.between(1.2,2.0)]
        leader=tracks['B']['code'] if isinstance(tracks['B'],dict) else None
        index=reps.loc[reps.code.eq(leader),'benchmark_key']
        summaries.append(dict(signal=dt,source='冻结快照',original_trigger=leader is not None,
                              index_count=len(reps),mild_count=len(mild),
                              outside_count=int(mild.benchmark_key.ne(index.iloc[0]).sum()) if len(index) else 0,
                              leader=leader,mild_codes='|'.join(mild.code)))
    return pd.DataFrame(summaries).drop_duplicates('signal',keep='last').sort_values('signal')


def main():
    OUT.mkdir(exist_ok=True)
    store, base, gold, calendar, latest = load_data()
    prices, original = dividend_backtest_inputs(ROOT, base, latest)
    audit = audit_triggers(store, base, latest)
    audit['broad_trigger'] = audit.original_trigger & audit.mild_count.ge(2)
    audit.to_csv(OUT/'触发指数覆盖.csv',index=False,encoding='utf-8-sig')
    allowed = set(audit.loc[audit.broad_trigger,'signal'])
    print(audit.tail(9).to_string(index=False),flush=True)
    print('trigger counts',len(audit),int(audit.original_trigger.sum()),len(allowed),flush=True)
    signals, monthly = {}, {}

    def baseline(target, p, catalog):
        dt = target['signal_date']
        if dt not in monthly:
            monthly[dt] = original(target,p,catalog)
        return monthly[dt]

    def confirmed(target, p, catalog):
        lead = baseline(target,p,catalog)
        if lead['branch']=='dividend_research' and pd.Timestamp(target['signal_date']) not in allowed:
            return {**lead,'branch':'cash','targets':[],'research_weekly_exit':False}
        return lead

    windows = {'2020起':pd.Timestamp('2020-01-01'),
               **{f'近{n}年':latest-pd.DateOffset(years=n) for n in (5,3,1)},
               '2026六月起':pd.Timestamp('2026-06-01')}
    results = []
    for window,start in windows.items():
        for name,transform in ((BASE,baseline),(BROAD,confirmed)):
            for cap in (10000,100000):
                folder=OUT/f'{window}_{name}_{cap}'
                previous=RESULTS/'research_gold_weak_sizing_results'/f'红利接力_{window}_1_原仓位_{cap}'
                if name==BASE and (previous/'summary.json').is_file():
                    cached=json.loads((previous/'summary.json').read_text(encoding='utf8'))
                    if cached['end']==str(latest.date()) and cached['requested_start']==str(start.date()):
                        folder=previous
                if folder==previous:
                    stats=cached
                else:
                    stats=ensure(prices,latest,gold=gold,calendar=calendar,capital=cap,start=start,
                                 signals=signals,research_output=folder,target_transform=transform)
                row,nav=performance_files(window,start,cap,name,1,stats,folder)
                results.append(dict(row,source=str(folder.relative_to(ROOT))))
                print(window,name,cap,f"{stats['net_return']:+.2%}",flush=True)
    pd.DataFrame(results).to_csv(OUT/'账户指标.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
