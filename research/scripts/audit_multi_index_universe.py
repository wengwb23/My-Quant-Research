"""Compare index baskets and point-in-time shock definitions on common dates."""
import numpy as np
import pandas as pd
from diagnose_multi_index_shocks import ROOT, STORE, END, CODES

OUT=ROOT/'research/results/audit_multi_index_universe_results'
EXTRA={'上证50':'510050.SH','科创50':'588000.SH','中证A500':'159338.SZ'}


def main():
    OUT.mkdir(exist_ok=True)
    codes=CODES|EXTRA
    q={k:pd.read_parquet(STORE/f'daily/{c}.parquet').set_index('date').sort_index().loc[:END]
       for k,c in codes.items()}
    days=q['沪深300'].index
    px=pd.DataFrame({k:v.adj_close.reindex(days) for k,v in q.items()})
    r=px.pct_change(fill_method=None)
    future=px['沪深300'].shift(-6)/px['沪深300'].shift(-1)-1
    flags={}
    for n in [40,60,120]:
        z=r/r.rolling(n).std().shift()
        for k in [1.5,2.,2.5]:
            flags[f'{n}日波动×{k:g}']=z.ge(k).where(z.notna())
    for n in [126,252]:
        for cut in [.95,.975]:
            past=r.rolling(n).quantile(cut).shift()
            flags[f'{n}日历史分位{cut:.1%}']=(r.ge(past)&r.gt(0)).where(past.notna()&r.notna())
    baskets={'原四宽基':list(CODES)}
    for k in CODES:baskets['去掉'+k]=[c for c in CODES if c!=k]
    for k in EXTRA:baskets['加入'+k]=[*CODES,k]
    baskets['全部七只']=list(codes)
    results=[]; overlaps=[]; coverage=[]
    for label,f in flags.items():
        for name,selected in baskets.items():
            compare=list(dict.fromkeys([*CODES,*selected]))
            g=f.loc['2020-01-02':,compare].dropna()
            if g.empty:continue
            base=g[list(CODES)].astype(int).mean(axis=1).ge(.5)
            planned=g[selected].astype(int).mean(axis=1).ge(.5)
            for scope,mask in [('共同全段',g.index.year>=2020),('排除2020',g.index.year>2020),
                               ('2025至今',g.index.year>=2025)]:
                a,b=base[mask],planned[mask]
                y=future.reindex(b.index[b])
                months=y.groupby(y.index.to_period('M')).head(1)
                results.append(dict(definition=label,basket=name,scope=scope,days=len(b),
                    baseline_events=int(a.sum()),events=int(b.sum()),added=int((b&~a).sum()),
                    removed=int((a&~b).sum()),valid_months=months.count(),
                    mean5=y.mean(),first_month_mean5=months.mean(),
                    first_month_median5=months.median()))
            coverage.append(dict(definition=label,basket=name,start=g.index.min(),end=g.index.max(),days=len(g)))
        core=f.loc['2020-01-02':,list(CODES)].dropna().astype(bool)
        for i,name in enumerate(CODES):
            for other in list(CODES)[i+1:]:
                pair=core[[name,other]]
                overlaps.append(dict(definition=label,first=name,second=other,
                    return_correlation=r.loc[pair.index,[name,other]].corr().iloc[0,1],
                    shock_overlap=(pair[name]&pair[other]).sum()/(pair[name]|pair[other]).sum()))
    s=pd.DataFrame(results)
    s.to_csv(OUT/'sensitivity.csv',index=False)
    pd.DataFrame(coverage).to_csv(OUT/'coverage.csv',index=False)
    pd.DataFrame(overlaps).to_csv(OUT/'overlap.csv',index=False)


if __name__=='__main__':
    main()
