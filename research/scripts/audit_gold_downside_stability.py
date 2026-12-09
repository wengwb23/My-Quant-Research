"""Sensitivity of downside-dominance at the actual gold-cap events."""
import numpy as np
import pandas as pd
from diagnose_gold_relative_volatility import OUT as SOURCE, ROOT, STORE, END

OUT=ROOT/'research/results/audit_gold_downside_stability_results'


def main():
    OUT.mkdir(exist_ok=True)
    e=pd.read_csv(SOURCE/'events.csv',parse_dates=['signal','entry','exit'])
    days=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet').index
    days=days[days<=END]
    e=e[e.gross_return.notna()].copy()
    windows=[10,20,40,60]
    for c,g in e.groupby('code'):
        q=pd.read_parquet(STORE/f'daily/{c}.parquet').set_index('date').adj_close.reindex(days)
        r=q.pct_change(fill_method=None)
        squared=r.pow(2)
        for n in windows:
            frac=squared.where(r.lt(0),0).where(r.notna()).rolling(n).sum()/squared.rolling(n).sum()
            e.loc[g.index,f'down{n}']=frac.reindex(g.signal).to_numpy()
    e.to_csv(OUT/'events.csv',index=False)
    rows=[]
    for pool,g in e.groupby('pool'):
        for era,h in [('全部',g),('截至2025',g[g.entry.dt.year.lt(2026)]),
                      ('去掉2026三月',g[g.entry.ne(pd.Timestamp('2026-03-02'))])]:
            for screen,subset in [('合格月',h),('原动态会限仓',h[h.ratio.gt(1)])]:
                for n in windows:
                    s=subset.dropna(subset=[f'down{n}'])
                    for cutoff in [.4,.5,.6]:
                        high=s[f'down{n}'].gt(cutoff)
                        # Compare changes in each month's gold sleeve vs full allocation.
                        # No reinvestment, share rounding or fees in this mechanism diagnostic.
                        original=-(1-s.nominal_cap)*s.gross_return
                        triggered=original.where(high,0)
                        rows.append(dict(pool=pool,era=era,screen=screen,window=n,cutoff=cutoff,
                            months=len(s),high=int(high.sum()),low=int((~high).sum()),
                            high_mean=s.loc[high,'gross_return'].mean(),low_mean=s.loc[~high,'gross_return'].mean(),
                            original_effect=original.sum(),gated_effect=triggered.sum()))
    f=pd.DataFrame(rows)
    f.to_csv(OUT/'sensitivity.csv',index=False)
    # Exact parity with the audited strategy signal.
    audited=pd.read_csv(ROOT/'research/results/research_gold_downside_budget_results/signal_audit.csv',parse_dates=['entry'])
    common=e.merge(audited[['pool','entry','downside_share']],on=['pool','entry'],validate='one_to_one')
    assert len(common)==len(audited)
    assert np.allclose(common.down20,common.downside_share,equal_nan=True)


if __name__=='__main__':
    main()
