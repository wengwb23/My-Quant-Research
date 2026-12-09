"""Test whether gold-relative volatility predicts direction or primarily dispersion."""
import sys
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from validate_gold_budget_information import ROOT, STORE, PREV, REF, BASE, LIVE, FULL, PURE, END

OUT=ROOT/'research/results/diagnose_gold_relative_volatility_results'


def main():
    OUT.mkdir(exist_ok=True)
    source=pd.read_parquet(PREV/'targets.parquet')
    source=source[source.pool.isin([LIVE,FULL])&source.rule.eq(BASE)]
    older=pd.read_parquet(REF/'targets.parquet')
    source=pd.concat([source,older[older.pool.eq(PURE)&older.rule.eq(BASE)]])
    days=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet').index
    days=days[days<=END]
    q=pd.DataFrame({c:pd.read_parquet(STORE/f'daily/{c}.parquet').set_index('date').adj_close.reindex(days)
                    for c in set(source.code)|{'510300.SH'}})
    r=q.pct_change(fill_method=None)
    gold=set(pd.read_csv(PREV/'gold_budget_audit.csv').query('gold_budget.notna()',engine='python').pool)
    assert {LIVE,FULL}.issubset(gold)
    rows=[]
    for pool,g in source.groupby('pool'):
        entries=sorted(g.entry.unique())
        for entry,stop in zip(entries,entries[1:]+[END]):
            z=g[g.entry.eq(entry)&g.weight.gt(0)]
            if len(z)!=1:continue
            x=z.iloc[0]
            p=r.loc[:x.signal,[x.code,'510300.SH']]
            a=p.tail(252).dropna();b=p.tail(60).dropna()
            if len(a)<200 or len(b)<50:continue
            cov=(LedoitWolf().fit(a).covariance_+LedoitWolf().fit(b).covariance_)/2
            sigma_ratio=np.sqrt(cov[0,0]/cov[1,1])
            valid=stop>entry and stop in q.index and pd.notna(q.at[stop,x.code]) and pd.notna(q.at[entry,x.code])
            y=q.at[stop,x.code]/q.at[entry,x.code]-1 if valid else np.nan
            path=q.loc[entry:stop,x.code].pct_change(fill_method=None).dropna()
            rows.append(dict(pool=pool,code=x.code,signal=x.signal,entry=entry,exit=stop,ratio=sigma_ratio,
                nominal_cap=min(1.,1/sigma_ratio),gross_return=y,absolute_return=abs(y),
                forward_vol=path.std()*np.sqrt(252) if len(path)>=10 else np.nan,year=entry.year))
    e=pd.DataFrame(rows).sort_values(['pool','entry'])
    saved=pd.read_csv(PREV/'gold_budget_audit.csv',parse_dates=['entry'])
    check=e[e.pool.isin([LIVE,FULL])].merge(saved[['pool','entry','gold_budget']],on=['pool','entry'],validate='one_to_one')
    assert len(check)==e.pool.isin([LIVE,FULL]).sum()
    assert np.allclose(check.nominal_cap,check.gold_budget,atol=1e-10,rtol=0)
    e['prior_median']=e.groupby('pool').ratio.transform(lambda x:x.expanding(min_periods=12).median().shift())
    e.to_csv(OUT/'events.csv',index=False)
    results=[]
    for pool,g in e.groupby('pool'):
        for era,h in [('全部',g),('截至2025',g[g.year.le(2025)]),('排除2026三月',g[g.entry.ne(pd.Timestamp('2026-03-02'))])]:
            for test,s in [('实际限仓阈值',h),('事前历史中位数',h[h.prior_median.notna()])]:
                s=s[s.gross_return.notna()]
                high=s.ratio.gt(1) if test=='实际限仓阈值' else s.ratio.gt(s.prior_median)
                for group,z in s.groupby(high):
                    results.append(dict(pool=pool,period=era,test=test,high=group,months=len(z),
                        mean=z.gross_return.mean(),median=z.gross_return.median(),
                        loss_rate=z.gross_return.lt(0).mean(),mean_abs=z.absolute_return.mean(),
                        realized_vol=z.forward_vol.mean()))
    out=pd.DataFrame(results)
    out.to_csv(OUT/'summary.csv',index=False)
    print(e.groupby('pool').agg(months=('entry','size'),etfs=('code','nunique'),first=('entry','min'),last=('entry','max')).to_string())
    print(out[out.period.eq('截至2025')].to_string(index=False))


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
