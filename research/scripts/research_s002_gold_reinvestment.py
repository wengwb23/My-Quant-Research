import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
import research_current_gold_defense as g


d=g.daily
out=g.OUT.parent/'research_s002_gold_reinvestment_results'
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

windows={
    '2020连续':pd.Timestamp('2020-01-01'),
    '2026六月起':pd.Timestamp('2026-06-01'),
    **{f'近{years}年':latest-pd.DateOffset(years=years) for years in (1,3,5)},
}
records=[]
for window,start in windows.items():
    for capital in (10000, 100000):
        for reinvest in (False, True):
            label='黄金承接' if reinvest else 'S002'
            folder=out/f'{window}_{capital}_{label}'
            with threadpool_limits(limits=1):
                stats=g.ensure(p,latest,gold=gold,calendar=calendar,capital=capital,start=start,
                               signals=signals,research_output=folder,reinvest_exits_in_gold=reinvest)
            trades=pd.read_parquet(folder/'trades.parquet')
            gold_adds=trades[trades.event.eq('gold_after_exit')] if not trades.empty else trades
            records.append(dict(window=window,capital=capital,rule=label,gold_adds=len(gold_adds),
                                **{k:v for k,v in stats.items() if k!='fingerprint'}))
            print(window,capital,label,stats['net_return'],stats['sharpe'],len(gold_adds),flush=True)
summary=pd.DataFrame(records)
summary.to_csv(out/'账户指标.csv',index=False,encoding='utf-8-sig')
for capital in (10000, 100000):
    nav={}
    for rule in ('S002','黄金承接'):
        data=pd.read_parquet(out/f'2020连续_{capital}_{rule}'/'daily_nav.parquet').set_index('date').value
        nav[rule]=data
    pair=pd.DataFrame(nav)
    assert pair.notna().all().all()
    pair['相对财富']=pair['黄金承接']/pair['S002']
    pair.to_csv(out/f'连续净值_{capital}.csv',encoding='utf-8-sig')
    changes=np.log(pair[['S002','黄金承接']]).diff().groupby(pair.index.to_period('M')).sum()
    spread=changes['黄金承接']-changes['S002']
    print(capital,'relative log difference',spread.sum(),'without 2025-03 and 2025-04',spread.drop(index=['2025-03','2025-04']).sum(),flush=True)
