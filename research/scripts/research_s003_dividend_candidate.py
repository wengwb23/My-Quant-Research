import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
import research_current_gold_defense as g


d=g.daily
out=g.OUT.parent/'research_s003_dividend_candidate_results'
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
selection=pd.read_csv(selection_file,parse_dates=['signal']).dropna(subset=['chosen']).set_index('signal')
selected_codes=set(selection.chosen)|set(selection.leader)
fields=['date','ts_code','close','adj_factor','adj_close','vol','amount']
files=[store/'daily'/f'{code}.parquet' for code in sorted(selected_codes)]
files.extend(sorted((d.CACHE/'expanded_cash').glob('*.parquet')))
red=pd.concat([pd.read_parquet(file,columns=fields).loc[lambda x:x.ts_code.isin(selected_codes)] for file in files],
              ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
red=red[red.date.isin(p.date)]
p=pd.concat([red,p],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
pricing=p[p.ts_code.isin(selected_codes|{'510300.SH','510500.SH'})].pivot(index='date',columns='ts_code',values='adj_close').sort_index()
features=pd.read_csv(out.parent/'research_s002_mechanism_challenges_results'/'机制样本.csv',parse_dates=['signal'])
fixed=features[features.red & features.code.eq('510880.SH')].set_index('signal')
assert len(fixed)==30 and fixed.index.is_unique and selection.index.isin(fixed.index).all()
frozen={}
for date in fixed.index:
    params=exposure(pricing.loc[:date].tail(253),'510880.SH')
    frozen[date]=dict(code='510880.SH',target_weight=1.,**params)
windows={
    '2020连续':pd.Timestamp('2020-01-01'),
    '2026六月起':pd.Timestamp('2026-06-01'),
    **{f'近{years}年':latest-pd.DateOffset(years=years) for years in (1,3,5)},
}

cases=[
    ('固定红利有触发',set(selection.index),tuple(windows)),
    ('固定红利每个现金月',set(fixed.index),tuple(windows)),
    ('固定触发去近期七八月',set(selection.index)-{pd.Timestamp('2026-06-30'),pd.Timestamp('2026-07-31')},('2026六月起',)),
    ('固定触发去前三事件',set(selection.index)-{pd.Timestamp('2020-10-30'),pd.Timestamp('2024-01-31'),pd.Timestamp('2026-06-30')},('2020连续',)),
]
decisions={}
records=[]
for label,allowed,periods in cases:
    def transform(original,panel,catalog):
        date=pd.Timestamp(original['signal_date'])
        if date not in decisions:
            decisions[date]=candidate_target(original,panel,catalog)
        base=decisions[date]
        if date not in allowed:
            return base
        if base['branch']!='cash':
            raise ValueError(f'{date.date()} 红利候选与 S002 现金分支不一致')
        target=frozen[date]
        return {**base,'branch':'dividend_research','targets':[target],
                'research_weekly_exit':target['weekly_exit_ready']}
    for window in periods:
        for capital in (10000,100000):
            folder=out/f'{label}_{window}_{capital}'
            with threadpool_limits(limits=1):
                stats=g.ensure(p,latest,gold=gold,calendar=calendar,capital=capital,start=windows[window],
                               signals=signals,research_output=folder,target_transform=transform)
            records.append(dict(window=window,capital=capital,rule=label,
                                **{k:v for k,v in stats.items() if k!='fingerprint'}))
            print(window,capital,label,stats['net_return'],stats['sharpe'],flush=True)
baseline=pd.read_csv(out.parent/'research_s002_dividend_integration_results'/'账户指标.csv')
baseline=baseline.loc[baseline.rule.isin(['S002','V1流动性'])&~baseline.exclude_august].drop(columns='exclude_august')
test=pd.DataFrame(records)
assert len(test)==24 and test.end.eq(str(latest.date())).all()
assert baseline.end.eq(str(latest.date())).all()
pd.concat([baseline,test],ignore_index=True).to_csv(out/'账户指标.csv',index=False,encoding='utf-8-sig')
