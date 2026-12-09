"""First pullback after an observable broad ETF shock, with next-close outcomes."""
import numpy as np
import pandas as pd
from diagnose_etf_flow_signatures import OUT as SOURCE, ROOT, STORE, END, BENCH

OUT=ROOT/'research/results/diagnose_flow_pullbacks_results'


def main():
    OUT.mkdir(exist_ok=True)
    market=pd.read_parquet(STORE/f'daily/{BENCH}.parquet').set_index('date').sort_index().loc[:END]
    px=market.adj_close
    volume_ratio=market.amount/market.amount.rolling(20).mean().shift()
    shocks=pd.read_csv(SOURCE/'events.csv',parse_dates=['date'])
    rows=[]
    for shock in shocks.itertuples():
        i=px.index.get_loc(shock.date)
        future=px.iloc[i+1:i+6]
        pullbacks=future[px.pct_change(fill_method=None).reindex(future.index).lt(0)]
        if pullbacks.empty:continue
        date=pullbacks.index[0]
        j=px.index.get_loc(date)
        retained=(px.iloc[j]-px.iloc[i-1])/(px.iloc[i]-px.iloc[i-1])
        ratio=volume_ratio.at[date]
        rec=dict(shock=shock.date,confirmation=date,execution=px.index[j+1] if j+1<len(px) else pd.NaT,
                 year=shock.year,prior_weak=shock.prior_weak,prep=shock.prep,narrow=shock.narrow,fade=shock.fade,
                 retained=retained,amount_ratio=ratio,
                 supported=retained>=.5 and ratio<1,
                 reversal=retained<=0 and ratio>1)
        for h in [1,5,10]:
            rec[f'future{h}']=px.iloc[j+1+h]/px.iloc[j+1]-1 if j+1+h<len(px) else np.nan
        rows.append(rec)
    e=pd.DataFrame(rows)
    assert e.execution.dropna().gt(e.loc[e.execution.notna(),'confirmation']).all()
    e.to_csv(OUT/'events.csv',index=False)
    summary=[]
    for name,g in [('全部',e),('此前弱市',e[e.prior_weak]),('去掉2020',e[e.year.ne(2020)]),
                   *[(str(y),z) for y,z in e.groupby('year')]]:
        for label,h in [('全部回撤',g),('缩量守住',g[g.supported]),('放量跌回',g[g.reversal]),
                        ('其余',g[~(g.supported|g.reversal)]),('前期异动且缩量守住',g[g.prep&g.supported])]:
            rec=dict(period=name,group=label,events=len(h))
            for n in [1,5,10]:
                r=h[f'future{n}'].dropna()
                rec.update({f'n{n}':len(r),f'mean{n}':r.mean(),f'median{n}':r.median()})
            summary.append(rec)
    pd.DataFrame(summary).to_csv(OUT/'summary.csv',index=False)


if __name__=='__main__':
    main()
