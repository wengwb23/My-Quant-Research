"""Frozen shock events, two-day diffusion, and a common delayed outcome."""
import pandas as pd
from diagnose_multi_index_shocks import OUT as INPUT, CODES, ROOT, STORE, END

OUT=ROOT/'research/results/validate_flow_path_factors_results'


def main():
    OUT.mkdir(exist_ok=True)
    d=pd.read_csv(INPUT/'daily_signals.csv',index_col=0,parse_dates=True).sort_index()
    price=pd.read_parquet(STORE/'daily/510300.SH.parquet').set_index('date').adj_close.sort_index().loc[:END]
    index=d.index
    session=dict(zip(price.index,range(len(price))))
    sources={name:pd.read_parquet(STORE/f'daily/{code}.parquet').set_index('date').sort_index()
             for name,code in CODES.items()}
    rows=[]
    shocks=d[d.shock_count.gt(0)]
    shocks=shocks.groupby(shocks.index.to_period('W-SUN')).head(1)
    for t,a in shocks.iterrows():
        i=session[t]
        if i+8>=len(price):continue
        check=price.index[i+2]
        if check not in index:continue
        block=d.reindex(price.index[i+1:i+3])
        if block.breadth.isna().any() or pd.isna(a.breadth):continue
        follow=[name for name in CODES if a[f'{name}_z']<2]
        if not follow:continue
        up=[]; active=[]
        for name in follow:
            quote=sources[name]
            move=quote.adj_close.reindex(price.index[i:i+3]).pct_change(fill_method=None).iloc[1:]
            volume=block[f'{name}_amount_ratio']
            if move.isna().any() or volume.isna().any():break
            up.append(move.gt(0).sum())
            active.append((move.gt(0).to_numpy()&volume.gt(1).to_numpy()).sum())
        if len(up)!=len(follow):continue
        rows.append(dict(shock=t,confirm=check,execution=price.index[i+3],year=t.year,leaders=int(a.shock_count),
            market_weak=price.iloc[i-1]<price.iloc[i-21],initial_breadth=a.breadth,
            breadth_change=block.breadth.mean()-a.breadth,
            breadth_follow=block.breadth.mean(),
            price_follow=sum(up)/(2*len(follow)),volume_follow=sum(active)/(2*len(follow)),
            retention=(price.iloc[i+2]-price.iloc[i-1])/(price.iloc[i]-price.iloc[i-1]) if price.iloc[i]>price.iloc[i-1] else float('nan'),
            forward5=price.iloc[i+8]/price.iloc[i+3]-1))
    e=pd.DataFrame(rows)
    assert e.execution.gt(e.confirm).all()
    e.to_csv(OUT/'events.csv',index=False)
    stats=[]
    factors=['initial_breadth','breadth_change','breadth_follow','price_follow','volume_follow','retention']
    for factor in factors:
        for year,g in e.dropna(subset=[factor]).groupby('year'):
            history=e.loc[e.confirm.lt(pd.Timestamp(year=year,month=1,day=1)),factor].dropna()
            if len(history)<12:continue
            median=history.median()
            for row in g.itertuples():
                stats.append(dict(factor=factor,shock=row.shock,year=year,market_weak=row.market_weak,
                                  high=getattr(row,factor)>median,forward5=row.forward5,threshold=median))
    f=pd.DataFrame(stats)
    f.to_csv(OUT/'forward_groups.csv',index=False)
    out=[]
    for label,g in [('全部',f),('此前弱市',f[f.market_weak]),('2025起',f[f.year.ge(2025)])]:
        for (factor,high),h in g.groupby(['factor','high']):
            out.append(dict(scope=label,factor=factor,high=high,n=len(h),
                            mean=h.forward5.mean(),median=h.forward5.median()))
    pd.DataFrame(out).to_csv(OUT/'summary.csv',index=False)
    print(f'Eligible events: {len(e)}')


if __name__=='__main__':
    main()
