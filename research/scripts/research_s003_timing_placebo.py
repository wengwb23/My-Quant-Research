import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
import research_current_gold_defense as g


d=g.daily
out=g.OUT.parent/'research_s003_timing_placebo_results'
out.mkdir(exist_ok=True)

store=g.ROOT/'data/etf_full_history_2010'
gold=g.gold_universe(store)
p=pd.read_parquet(d.DATA/'research_ready.parquet')
m=pd.read_parquet(d.DATA/'selected_metadata.parquet').set_index('ts_code')
em=pd.concat([m,pd.read_parquet(d.EXPANSION/'metadata.parquet').set_index('ts_code')])
p=pd.concat([p,pd.read_parquet(d.EXPANSION/'research_ready.parquet')],ignore_index=True)
pending=pd.DatetimeIndex([pd.Timestamp(x.name[:8]) for x in sorted(d.CACHE.glob('*_prices.parquet'))])
pending=pending[pending>p.date.max()]
calendar=pd.concat([pd.read_parquet(store/'trade_calendar.parquet'),pd.read_parquet(g.OUT/'补充交易日历.parquet')])
calendar=pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.is_open.astype(int).eq(1),'cal_date'].astype(str)).unique()).sort_values()
cutoff = pending[-1] if len(pending) else p.date.max()
expected_days = calendar[(calendar > p.date.max()) & (calendar <= cutoff)]
if not pending.equals(expected_days) or calendar.max() <= cutoff:
    raise ValueError('行情缓存与已知交易日历缺少共同覆盖')
p=d.update(None,p,em,pending)
latest=p.date.max()
bullion=g.gold_history(store,d.CACHE/'gold',gold,latest,None)
p=pd.concat([bullion[bullion.date.isin(p.date)],p],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
signals={}


from etf_dividend_shadow import exposure
from etf_review_candidate import candidate_target

selection_file=out.parent/'research_s002_dividend_attribution_results'/'红利时机与选品.csv'
selection=pd.read_csv(selection_file,parse_dates=['signal']).set_index('signal')
triggered=set(selection.index[selection.chosen.notna()])
selected_codes=set(selection.leader)
fields=['date','ts_code','close','adj_factor','adj_close','vol','amount']
files=[store/'daily'/f'{code}.parquet' for code in sorted(selected_codes)]
files.extend(sorted((d.CACHE/'expanded_cash').glob('*.parquet')))
red=pd.concat([pd.read_parquet(file,columns=fields).loc[lambda x:x.ts_code.isin(selected_codes)] for file in files],
              ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
red=red[red.date.isin(p.date)]
p=pd.concat([red,p],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
pricing=p[p.ts_code.isin(selected_codes|{'510300.SH','510500.SH'})].pivot(index='date',columns='ts_code',values='adj_close').sort_index()
frozen={}
for date,row in selection.iterrows():
    for track,code in [('dynamic',row.leader)]:
        params=exposure(pricing.loc[:date].tail(253),code)
        frozen[date,track]=dict(code=code,target_weight=1.,**params)
windows={
    '2020连续':pd.Timestamp('2020-01-01'),
    '2026六月起':pd.Timestamp('2026-06-01'),
    **{f'近{years}年':latest-pd.DateOffset(years=years) for years in (1,3,5)},
}





from itertools import combinations
from math import comb
from etf_review_candidate import weekly_exits

observations=[]
for date,row in selection.iterrows():
    code=row.leader
    entry=pricing.index[pricing.index.searchsorted(date,side='right')]
    month=entry.to_period('M')
    stop=calendar[calendar.to_period('M')>month][0]
    x=frozen[date,'dynamic']
    model={'branch':'dividend_research','targets':[x],'research_weekly_exit':x['weekly_exit_ready']}
    exits=weekly_exits(model,pricing,calendar.union(pricing.index).sort_values(),entry,stop,latest)
    exit_day=min([min(stop,latest),*exits.keys()])
    gross=pricing.at[exit_day,code]/pricing.at[entry,code]-1
    assert np.isfinite(gross)
    observations.append((date,entry,exit_day,code,date in triggered,gross))
events=pd.DataFrame(observations,columns=['signal','entry','exit','code','trigger','gross'])
events.to_csv(out/'现金月统一持有收益.csv',index=False,encoding='utf-8-sig')
rng=np.random.default_rng(42)
permutation=[]
for label, frame in [('全部',events),('2026年前',events[events.entry.dt.year<2026]),
                     ('去前三贡献月',events[~events.entry.dt.strftime('%Y-%m').isin(['2020-11','2024-02','2026-07'])])]:
    blocks=[]
    stand=0.
    for year,group in frame.groupby(frame.entry.dt.year):
        values=np.log1p(group.gross.to_numpy())
        k=int(group.trigger.sum())
        stand+=values[group.trigger.to_numpy()].sum()
        if comb(len(values),k)<100000:
            outcomes=np.array([sum(values[list(index)]) for index in combinations(range(len(values)),k)])
        else:
            outcomes=np.array([rng.choice(values,size=k,replace=False).sum() for _ in range(10000)])
        blocks.append(outcomes)
    size=1
    for values in blocks:size*=len(values)
    if size<=1000000:
        draws=np.array([0.])
        for values in blocks:draws=(draws[:,None]+values).ravel()
        calculation='exact'
    else:
        draws=sum(rng.choice(values,100000) for values in blocks)
        calculation='mc'
    percentile=(np.count_nonzero(draws<stand-1e-12)+.5*np.count_nonzero(np.abs(draws-stand)<=1e-12))/len(draws)
    pvalue=np.count_nonzero(draws>=stand-1e-12)/len(draws)
    permutation.append(dict(scope=label,months=len(frame),triggers=int(frame.trigger.sum()),method=calculation,
                            comparisons=len(draws),actual=np.expm1(stand),median=np.expm1(np.median(draws)),
                            p10=np.expm1(np.quantile(draws,.1)),p90=np.expm1(np.quantile(draws,.9)),
                            percentile=percentile,pvalue=pvalue))
pd.DataFrame(permutation).to_csv(out/'分年同频率置换.csv',index=False,encoding='utf-8-sig')
print(pd.DataFrame(permutation).to_string(index=False),flush=True)

records=[]
decisions={}
for label,allowed,periods in [
    ('V1流动性',triggered,tuple(windows)),
    ('每个现金月买头部红利',set(selection.index),tuple(windows)),
    ('仅未触发现金月买头部红利',set(selection.index)-triggered,('2020连续','2026六月起')),
]:
    def transform(original,panel,catalog):
        date=pd.Timestamp(original['signal_date'])
        if date not in decisions:
            decisions[date]=candidate_target(original,panel,catalog)
        base=decisions[date]
        if date not in allowed:
            return base
        if base['branch']!='cash':
            raise ValueError(f'{date.date()} 红利候选与 S002 现金分支不一致')
        target=frozen[date,'dynamic']
        return {**base,'branch':'dividend_research','targets':[target],
                'research_weekly_exit':target['weekly_exit_ready']}
    for window in periods:
        for capital in (10000,100000):
            folder=out/f'{window}_{capital}_{label}'
            with threadpool_limits(limits=1):
                stats=g.ensure(p,latest,gold=gold,calendar=calendar,capital=capital,start=windows[window],signals=signals,
                               research_output=folder,target_transform=transform)
            records.append(dict(window=window,capital=capital,rule=label,
                                **{k:v for k,v in stats.items() if k!='fingerprint'}))
            print(window,capital,label,stats['net_return'],stats['sharpe'],flush=True)
baseline=pd.read_csv(out.parent/'research_s002_dividend_integration_results'/'账户指标.csv')
baseline=baseline.loc[baseline.rule.eq('S002')&~baseline.exclude_august].drop(columns='exclude_august')
test=pd.DataFrame(records)
assert len(test)==24 and test.end.eq(str(latest.date())).all()
assert len(baseline)==10 and baseline.end.eq(str(latest.date())).all()
pd.concat([baseline,test],ignore_index=True).to_csv(out/'账户指标.csv',index=False,encoding='utf-8-sig')
