import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
import research_current_gold_defense as g


d=g.daily
out=g.OUT.parent/'research_s003_first_week_exit_results'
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






records=[]
decisions={}
scenarios=[
    ('触发月首周退出',triggered,tuple(windows)),
    ('全部现金月首周退出',set(selection.index),tuple(windows)),
    ('触发月首周退出去两事件',triggered-{pd.Timestamp('2020-10-30'),pd.Timestamp('2026-06-30')},('2020连续','2026六月起')),
]
for label,allowed,periods in scenarios:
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
        return {**base,'branch':'dividend_research','targets':[target],'research_first_week_exit':True}
    for window in periods:
        for capital in (10000,100000):
            folder=out/f'{window}_{capital}_{label}'
            with threadpool_limits(limits=1):
                stats=g.ensure(p,latest,gold=gold,calendar=calendar,capital=capital,start=windows[window],signals=signals,
                               research_output=folder,target_transform=transform)
            records.append(dict(window=window,capital=capital,rule=label,
                                **{k:v for k,v in stats.items() if k!='fingerprint'}))
            print(window,capital,label,stats['net_return'],stats['sharpe'],flush=True)
baseline=pd.read_csv(out.parent/'research_s003_timing_placebo_results'/'账户指标.csv')
baseline=baseline[baseline.rule.isin(['S002','V1流动性','每个现金月买头部红利'])]
test=pd.DataFrame(records)
assert len(test)==24 and test.end.eq(str(latest.date())).all()
assert len(baseline)==30 and baseline.end.eq(str(latest.date())).all()
pd.concat([baseline,test],ignore_index=True).to_csv(out/'账户指标.csv',index=False,encoding='utf-8-sig')
for cap in (10000,100000):
    files={
        'S002':out.parent/'research_s002_dividend_integration_results'/f'2020连续_{cap}_S002_0',
        '原S003':out.parent/'research_s003_timing_placebo_results'/f'2020连续_{cap}_V1流动性',
        '首周版':out/f'2020连续_{cap}_触发月首周退出',
    }
    nav=pd.DataFrame({key:pd.read_parquet(folder/'daily_nav.parquet').set_index('date').value for key,folder in files.items()})
    assert nav.notna().all().all()
    nav.to_csv(out/f'连续净值_{cap}.csv',encoding='utf-8-sig')
