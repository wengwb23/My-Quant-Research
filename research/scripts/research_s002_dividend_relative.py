import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
import research_current_gold_defense as g


d=g.daily
out=g.OUT.parent/'research_s002_dividend_relative_results'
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
frozen={}
for date,row in selection.iterrows():
    for track in ('chosen','leader'):
        code=row[track]
        params=exposure(pricing.loc[:date].tail(253),code)
        frozen[date,track]=dict(code=code,target_weight=1.,**params)
windows={
    '2020连续':pd.Timestamp('2020-01-01'),
    '2026六月起':pd.Timestamp('2026-06-01'),
    **{f'近{years}年':latest-pd.DateOffset(years=years) for years in (1,3,5)},
}

mechanism=pd.read_csv(out.parent/'research_s002_mechanism_challenges_results'/'机制样本.csv',parse_dates=['signal'])
red_sample=mechanism[mechanism.red].copy()
assert not red_sample.duplicated(['signal','code']).any()
red_sample['qualifies']=red_sample.shock.between(1.2,2)
gate=red_sample.groupby('signal').agg(pool=('code','size'),count=('qualifies','sum'))
benchmark=pricing['510300.SH'].pct_change(20,fill_method=None).reindex(gate.index)
gate['red20']=red_sample.groupby('signal').r20.mean()
gate['market20']=benchmark
gate['relative20']=gate.red20-gate.market20
assert gate[['red20','market20']].notna().all().all()
assert set(gate.index[gate['count'].gt(0)])==set(selection.index)
audit=gate.join(selection[['entry','leader','leader_gross']])
audit['group']=np.select(
    [audit.relative20.le(0),audit.red20.le(0)],
    ['未跑赢市场','相对强且绝对非正'],default='相对及绝对均强')
audit.to_csv(out/'红利相对强弱逐月.csv',encoding='utf-8-sig')
print(audit[audit['count'].gt(0)].groupby('group').leader_gross.agg(['size','mean']).to_string(),flush=True)
print(audit[audit['count'].gt(0)].loc[:,['entry','red20','market20','group','leader_gross']].to_string(),flush=True)
decisions={}
historical_top={'2020-11','2024-02','2026-07'}
recent_pair={'2026-07','2026-08'}
cases=[
    ('相对强',lambda row:row.relative20>0,set(),tuple(windows)),
    ('相对及绝对均强',lambda row:row.relative20>0 and row.red20>0,set(),tuple(windows)),
    ('相对强去前三事件',lambda row:row.relative20>0,historical_top,('2020连续',)),
    ('相对强去近期七八月',lambda row:row.relative20>0,recent_pair,('2026六月起',)),
]
records=[]
for label,accept,excluded,periods in cases:
    def transform(original,panel,catalog):
        date=pd.Timestamp(original['signal_date'])
        if date not in decisions:
            decisions[date]=candidate_target(original,panel,catalog)
        base=decisions[date]
        if date not in selection.index or not accept(gate.loc[date]) or str(date.to_period('M')+1) in excluded:
            return base
        if base['branch']!='cash':
            raise ValueError(f'{date.date()} 红利候选与 S002 现金分支不一致')
        target=frozen[date,'leader']
        return {**base,'branch':'dividend_research','targets':[target],
                'research_weekly_exit':target['weekly_exit_ready']}
    for window in periods:
        start=windows[window]
        for capital in (10000,100000):
            folder=out/f'{label}_{window}_{capital}'
            with threadpool_limits(limits=1):
                stats=g.ensure(p,latest,gold=gold,calendar=calendar,capital=capital,start=start,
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
