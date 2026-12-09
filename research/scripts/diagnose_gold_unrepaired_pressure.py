"""Distinguish recent downside acceleration from subsequent price repair."""
import pandas as pd
from audit_gold_downside_stability import OUT as SOURCE, ROOT, STORE, END

OUT=ROOT/'research/results/diagnose_gold_unrepaired_pressure_results'


def main():
    OUT.mkdir(exist_ok=True)
    events=pd.read_csv(SOURCE/'events.csv',parse_dates=['signal','entry'])
    days=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet').index
    days=days[days<=END]
    for code,g in events.groupby('code'):
        p=pd.read_parquet(STORE/f'daily/{code}.parquet').set_index('date').adj_close.reindex(days)
        r=p.pct_change(fill_method=None)
        loss=r.clip(upper=0).pow(2)
        for n in [3,5,10]:
            features=pd.DataFrame({f'pressure{n}':loss.rolling(n).mean()-loss.shift(n).rolling(20-n).mean(),
                                   f'price{n}':p/p.shift(n)-1})
            events.loc[g.index,features.columns]=features.reindex(g.signal).to_numpy()
    summaries=[]
    for n in [3,5,10]:
        a,b=f'pressure{n}',f'price{n}'
        events[f'unrepaired{n}']=(events[a].gt(0)&events[b].lt(0)).where(events[[a,b]].notna().all(axis=1))
        for pool,g in events.groupby('pool'):
            for era,h in [('全部',g),('截至2025',g[g.entry.dt.year<2026]),
                          ('剔除三月',g[g.entry.ne(pd.Timestamp('2026-03-02'))])]:
                for name,k in [('全部合格',h),('原动态会限仓',h[h.ratio.gt(1)])]:
                    k=k.dropna(subset=[a,b]).copy()
                    k['state']='抛压未加速'
                    k.loc[k[a].gt(0)&k[b].ge(0),'state']='抛压加速但价格守住'
                    k.loc[k[a].gt(0)&k[b].lt(0),'state']='抛压加速且价格下跌'
                    for state,z in k.groupby('state'):
                        summaries.append(dict(pool=pool,era=era,screen=name,window=n,state=state,months=len(z),
                            mean=z.gross_return.mean(),median=z.gross_return.median(),
                            loss_rate=z.gross_return.lt(0).mean(),mean_abs=z.gross_return.abs().mean()))
    events.to_csv(OUT/'events.csv',index=False)
    pd.DataFrame(summaries).to_csv(OUT/'summary.csv',index=False)


if __name__=='__main__':
    main()
