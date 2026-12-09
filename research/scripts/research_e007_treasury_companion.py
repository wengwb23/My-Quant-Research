"""Independent duration sleeves and E007 loss-window comparisons."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research_s003_dividend_diversification import ROOT, load_data
from etf_personal_backtest import ensure, rebalance, rebalance_with_slippage


OUT = ROOT/'research/results/research_e007_treasury_companion'
STORE = ROOT/'data/etf_full_history_2010'
FIELDS = ['date','ts_code','close','adj_close','adj_factor','vol','amount']


def inputs():
    catalog = pd.read_parquet(STORE/'catalog.parquet').set_index('ts_code')
    bonds = catalog[catalog.fund_type.eq('债券型')&catalog.benchmark.str.contains('国债',na=False)].copy()
    bonds['tenor'] = np.select([
        bonds.benchmark.str.contains(r'0-3|1-3',na=False),
        bonds.benchmark.str.contains('上证5年|金边中期',na=False),
        bonds.benchmark.str.contains('30年',na=False),
        bonds.benchmark.str.contains('10年',na=False),
    ], ['short','mid','long30','long10'], default='excluded_unspecified')
    _, base, _, calendar, latest = load_data()
    codes = bonds.index.union(pd.Index(['510300.SH']))
    archive = [pd.read_parquet(STORE/'daily'/f'{c}.parquet',columns=FIELDS) for c in codes]
    cache = ROOT/'data/etf_daily_updates'
    for p in sorted(cache.glob('????????_prices.parquet')):
        day = pd.Timestamp(p.name[:8])
        if pd.Timestamp('2026-11-13') < day <= latest:
            archive.append(pd.read_parquet(p,columns=FIELDS).loc[lambda x:x.ts_code.isin(codes)])
    archive.extend(pd.read_parquet(p,columns=FIELDS)
                   for p in sorted((OUT/'补充国债行情').glob('*.parquet')))
    missing = set(calendar[(calendar>pd.Timestamp('2026-11-13'))&(calendar<=latest)])-set(base.date)
    assert not missing
    panel = pd.concat(archive,ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
    panel['turnover_quality_proxy_pct'] = np.nan
    return bonds,panel[panel.date.le(latest)],calendar,latest


def plans(bonds,panel,calendar,latest):
    close = panel.pivot(index='date',columns='ts_code',values='close')
    amount = panel.pivot(index='date',columns='ts_code',values='amount')
    vol = panel.pivot(index='date',columns='ts_code',values='vol')
    dates = calendar[(calendar>=panel.date.min())&(calendar<=latest)]
    ends = dates.to_series().groupby(dates.to_period('M')).last().iloc[:-1]
    schedules, coverage = {}, []
    for tenor,catalog in bonds.groupby('tenor'):
        if tenor == 'excluded_unspecified':
            continue
        previous=None
        schedule={}
        for day in ends:
            i=dates.get_loc(day)
            window=dates[max(0,i-19):i+1]
            listed=pd.to_datetime(catalog.list_date.astype(str),format='%Y%m%d',errors='coerce')
            delisted=pd.to_datetime(catalog.delist_date.astype(str),format='%Y%m%d',errors='coerce')
            alive=catalog.index[listed.le(day)&(delisted.isna()|delisted.gt(day))]
            q,a,v=[table.reindex(index=window,columns=alive) for table in (close,amount,vol)]
            eligible=q.gt(0).sum().eq(20)&v.gt(0).sum().eq(20)&a.notna().sum().eq(20)&a.mean().ge(5000)
            ordered=a.mean()[eligible].sort_index().sort_values(ascending=False,kind='stable')
            chosen=previous if previous in ordered.index else (ordered.index[0] if len(ordered) else None)
            coverage.append(dict(tenor=tenor,signal=day,entry=dates[i+1],listed=len(alive),eligible=len(ordered),code=chosen))
            schedule[day]={'branch':'bond_research', 'targets':[{'code':chosen,'target_weight':1.}] if chosen else []}
            previous=chosen
        schedules[tenor]=schedule
    return schedules,pd.DataFrame(coverage)


def conditional(curves, latest, coverage):
    results=[]
    sources={}
    yields=pd.read_parquet(OUT/'东方财富10年国债收益率.parquet').set_index('date').sort_index().yield10
    changes=yields.groupby(yields.index.to_period('M')).last().diff().rename('yield_change')
    for cap in (10000,100000):
        e=pd.read_parquet(ROOT/f'etf_personal_backtest_results/20200101_e007_{cap}/daily_nav.parquet').set_index('date')
        # Use month-end to month-end returns, and exclude the in-progress calendar month.
        monthly=e.groupby(e.index.to_period('M')).last()
        er=monthly.value.pct_change()
        active=(monthly.cash/monthly.value).shift().lt(.95) | monthly.cash.div(monthly.value).lt(.95)
        exposed=active | er.ne(0)  # catches trades and exits fully inside a calendar month
        sources[cap]=(er,exposed)
    for (tenor,capital,bps),v in curves.items():
        e,active=sources[capital]
        eligible=coverage.loc[coverage.tenor.eq(tenor)&coverage.code.notna(),'entry']
        if eligible.empty:
            continue
        # The first reported month for a sleeve must begin after the first eligible allocation.
        r=v.groupby(v.index.to_period('M')).last().pct_change().rename('bond')
        x=pd.concat([e.rename('e007'),r,active.rename('active')],axis=1).dropna()
        x=x[(x.index>eligible.min().to_period('M'))&(x.index<latest.to_period('M'))]
        x=x.join(changes)
        loss=x[x.active&x.e007.lt(0)]
        for sample,g in [('all',x),('active',x[x.active]),('loss',loss),
                         ('loss_rate_up',loss[loss.yield_change.gt(0)]),
                         ('loss_rate_down',loss[loss.yield_change.lt(0)]),
                         ('flat_cash',x[~x.active&x.e007.eq(0)])]:
            ordered=g.bond.sort_values()
            results.append(dict(tenor=tenor,capital=capital,bps=bps,sample=sample,months=len(g),
                                corr=g.e007.corr(g.bond) if len(g)>2 and g.e007.nunique()>1 and g.bond.nunique()>1 else np.nan,
                                bond_mean=g.bond.mean(),positive=g.bond.gt(0).sum(),
                                without_best=ordered.iloc[:-1].mean(),e007_mean=g.e007.mean()))
    return pd.DataFrame(results)


def main():
    OUT.mkdir(exist_ok=True)
    bonds,panel,calendar,latest=inputs()
    schedules,coverage=plans(bonds,panel,calendar,latest)
    bonds.to_csv(OUT/'国债ETF目录.csv',encoding='utf-8-sig')
    coverage.to_csv(OUT/'期限逐月覆盖.csv',index=False,encoding='utf-8-sig')
    windows={'long':pd.Timestamp('2010-01-01'),'since2020':pd.Timestamp('2020-01-01'),
             **{f'{y}y':latest-pd.DateOffset(years=y) for y in (5,3,1)},'june':pd.Timestamp('2026-06-01')}
    stats,curves,gaps=[],{},[]
    for tenor,schedule in schedules.items():
        signals={day:target for day,target in schedule.items()}
        for window,start in windows.items():
            for capital in (10000,100000):
                for bps in (0,10):
                    folder=OUT/'ledgers'/f'{tenor}_{window}_{capital}_{bps}'
                    def execute(day,cash,positions,prices,targets,fees,slip):
                        missing=[c for c in positions.keys()|targets.keys() if not prices.get(c,0)>0]
                        if missing:
                            gaps.append(dict(date=day,tenor=tenor,window=window,capital=capital,bps=bps,
                                             codes='|'.join(sorted(missing))))
                            return cash,positions,[]
                        if slip:
                            return rebalance_with_slippage(cash,positions,prices,targets,fees,slip)
                        return rebalance(cash,positions,prices,targets,fees)
                    try:
                        summary=ensure(panel,latest,gold=pd.DataFrame(),calendar=calendar,capital=capital,start=start,
                                       signals=signals,research_output=folder,target_transform=lambda model,p,g:model,
                                       slippage_bps=bps,research_monthly_execution=execute)
                    except ValueError as exc:
                        stats.append(dict(tenor=tenor,window=window,capital=capital,bps=bps,error=str(exc)))
                        continue
                    nav=pd.read_parquet(folder/'daily_nav.parquet').set_index('date')
                    stats.append(dict(tenor=tenor,window=window,capital=capital,bps=bps,
                                      avg_cash=nav.cash.div(nav.value).mean(),**summary))
                    if window=='since2020':
                        curves[tenor,capital,bps]=nav.value
    pd.DataFrame(stats).to_csv(OUT/'双本金期限账户.csv',index=False,encoding='utf-8-sig')
    conditional(curves,latest,coverage).to_csv(OUT/'E007风险月份对照.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(gaps,columns=['date','tenor','window','capital','bps','codes']).to_csv(
        OUT/'成交缺失留原仓.csv',index=False,encoding='utf-8-sig')
    print(pd.DataFrame(stats).groupby('tenor').size().to_dict(),latest.date())


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
