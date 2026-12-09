"""Compare observable shocks across four distinct index exposures."""
import pandas as pd
from diagnose_etf_flow_signatures import ROOT, STORE, EXT, END, OUT as OLD

OUT=ROOT/'research/results/diagnose_multi_index_shocks_results'
CODES={'沪深300':'510300.SH','中证500':'510500.SH','中证1000':'512100.SH','创业板指':'159915.SZ'}


def main():
    OUT.mkdir(exist_ok=True)
    quotes={name:pd.read_parquet(STORE/f'daily/{code}.parquet').set_index('date').sort_index()
            for name,code in CODES.items()}
    index=quotes['沪深300'].index
    px=pd.DataFrame({k:v.adj_close.reindex(index) for k,v in quotes.items()}).loc[:END]
    amount=pd.DataFrame({k:v.amount.reindex(px.index) for k,v in quotes.items()})
    r=px.pct_change(fill_method=None)
    z=r/r.rolling(60).std().shift()
    rel_amount=amount/amount.rolling(20).mean().shift()
    f=pd.DataFrame(index=px.index)
    common=z.notna().all(axis=1)&rel_amount.notna().all(axis=1)
    f['shock_count']=z.ge(2).sum(axis=1).where(common)
    f['up_count']=r.gt(0).sum(axis=1).where(common)
    f['shock300']=z['沪深300'].ge(2).where(common)
    f['rest_median_z']=z.drop(columns='沪深300').median(axis=1).where(common)
    f['up_and_high_amount_count']=(r.gt(0)&rel_amount.gt(1)).sum(axis=1).where(common)
    f['median_z']=z.median(axis=1).where(common)
    for name in CODES:
        f[f'{name}_z']=z[name]
        f[f'{name}_amount_ratio']=rel_amount[name]
    for h in [1,5,10]:
        y=px.shift(-1-h)/px.shift(-1)-1
        f[f'future300_{h}']=y['沪深300']
        f[f'future_rest_{h}']=y.drop(columns='沪深300').mean(axis=1,skipna=False)
    f=f.loc['2020-01-02':].dropna(subset=['shock_count'])
    old=pd.read_csv(OLD/'events.csv',parse_dates=['date']).set_index('date')
    f=f.join(old[['prep']],how='left')
    reps=pd.read_parquet(EXT/'industry_representatives.parquet')
    reps=reps[reps.scope.eq('原720重建遗留版')&reps.entry.ge('2020-01-01')]
    sector_prices=pd.DataFrame({c:pd.read_parquet(STORE/f'daily/{c}.parquet')
        .set_index('date').adj_close.reindex(px.index) for c in reps.code.unique()})
    sector_returns=sector_prices.pct_change(fill_method=None)
    months=sorted(reps.entry.unique())
    for month,stop in zip(months,months[1:]+[END+pd.Timedelta(days=1)]):
        sample=sector_returns.loc[(sector_returns.index>=month)&(sector_returns.index<stop),
                                 reps.loc[reps.entry.eq(month),'code'].tolist()]
        f.loc[f.index.intersection(sample.index),'breadth']=sample.gt(0).sum(axis=1)/sample.notna().sum(axis=1)
    f.to_csv(OUT/'daily_signals.csv')
    events=f[f.shock_count.gt(0)].copy()
    events['type']='其他宽基急拉，300未达门槛'
    events.loc[events.shock300.eq(True)&events.shock_count.eq(1),'type']='仅300急拉'
    events.loc[events.shock300.eq(True)&events.shock_count.gt(1),'type']='300与其他宽基同步急拉'
    events.to_csv(OUT/'shock_events.csv')
    stats=[]
    for scope,g in [('全部',events),('去掉2020',events[events.index.year!=2020]),
                    *[(str(y),x) for y,x in events.groupby(events.index.year)]]:
        for name,h in g.groupby('type'):
            first=h.groupby(h.index.to_period('M')).head(1)
            stats.append(dict(scope=scope,type=name,events=len(h),months=len(first),
                              n5=h.future300_5.count(),mean300_5=h.future300_5.mean(),
                              mean_rest_5=h.future_rest_5.mean(),median300_5=h.future300_5.median(),
                              first_month_mean300_5=first.future300_5.mean(),
                              industry_breadth=h.breadth.mean(),all_four_up=h.up_count.eq(4).sum(),
                              at_least_three_up_and_high_amount=h.up_and_high_amount_count.ge(3).sum()))
    s=pd.DataFrame(stats)
    s.to_csv(OUT/'summary.csv',index=False)
    print(f'common days={len(f)}, {f.index.min().date()} through {f.index.max().date()}')
    print(s[s.scope.isin(['全部','去掉2020'])].to_string(index=False))


if __name__=='__main__':
    main()
