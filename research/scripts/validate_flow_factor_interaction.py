"""Cross-check pre-shock activity and post-shock industry diffusion."""
import pandas as pd
from validate_flow_path_factors import OUT as PATH, INPUT, CODES, ROOT, STORE, END

OUT=ROOT/'research/results/validate_flow_factor_interaction_results'


def main():
    OUT.mkdir(exist_ok=True)
    e=pd.read_csv(PATH/'events.csv',parse_dates=['shock','confirm'])
    groups=pd.read_csv(PATH/'forward_groups.csv',parse_dates=['shock'])
    groups=groups[groups.factor.eq('breadth_follow')][['shock','high']]
    e=e.merge(groups,on='shock',validate='one_to_one')
    daily=pd.read_csv(INPUT/'daily_signals.csv',index_col=0,parse_dates=True)
    days=pd.read_parquet(STORE/'daily/510300.SH.parquet').date.sort_values()
    days=pd.DatetimeIndex(days[days.le(END)])
    counts=[]; price_counts=[]
    for name,code in CODES.items():
        q=pd.read_parquet(STORE/f'daily/{code}.parquet').set_index('date').reindex(days)
        r=q.adj_close.pct_change(fill_method=None)
        amount=q.amount/q.amount.rolling(20).mean().shift()
        counts.append((r.gt(0)&amount.gt(1)).where(r.notna()&amount.notna()).rolling(5).sum().shift().rename(name))
        price_counts.append(r.gt(0).where(r.notna()).rolling(5).sum().shift().rename(name))
    leaders=daily[[f'{c}_z' for c in CODES]].set_axis(list(CODES),axis=1).ge(2)
    activity=pd.concat(counts,axis=1).reindex(e.shock)
    prior_up=pd.concat(price_counts,axis=1).reindex(e.shock)
    mask=leaders.reindex(e.shock)
    assert mask.any(axis=1).all() and (activity.notna()|~mask).all().all()
    # Best pre-activity among the actual shock-day leaders; matched price-only reference.
    e['active_days']=activity.where(mask).max(axis=1).to_numpy()
    e['up_days']=prior_up.where(mask).max(axis=1).to_numpy()
    e['prep']=e.active_days.ge(3)
    e['price_only']=e.up_days.ge(3)
    e.to_csv(OUT/'events.csv',index=False)
    rows=[]
    scopes={'全部':e,'弱市':e[e.market_weak],'2025起':e[e.year.ge(2025)]}
    scopes.update({f'剔除{year}':e[e.year.ne(year)] for year in sorted(e.year.unique())})
    for scope,g in scopes.items():
        for name,h in [('放量上涨',g),('仅在至少三日上涨中比较成交额',g[g.price_only])]:
            for high in [False,True]:
                for prep in [False,True]:
                    z=h[h.high.eq(high)&h.prep.eq(prep)].forward5
                    rows.append(dict(scope=scope,comparison=name,diffusion_high=high,prep=prep,
                                     events=len(z),mean5=z.mean(),median5=z.median(),positive5=int(z.gt(0).sum())))
    summary=pd.DataFrame(rows)
    summary.to_csv(OUT/'summary.csv',index=False)
    print(summary[summary.scope.isin(['全部','弱市','2025起'])].to_string(index=False))


if __name__=='__main__':
    main()
