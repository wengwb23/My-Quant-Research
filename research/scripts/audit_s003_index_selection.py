"""Verify S003 index changes and compare with same-frequency within-year placebos."""
from itertools import combinations, product

import numpy as np
import pandas as pd

from research_s003_index_selection import BASE, OUT, ROOT, RULE


def main():
    signals=pd.read_csv(OUT/'逐月指数选择.csv',parse_dates=['signal'])
    completed=signals.loc[signals.ready&signals.alternative_minus_leader.notna()].copy()
    completed['year']=completed.signal.dt.year
    components=[]
    for _,group in completed.groupby('year'):
        payoffs=group.alternative_minus_leader.to_numpy()
        components.append([sum(combo) for combo in combinations(payoffs,int(group.switch.sum()))])
    placebos=np.array([sum(values) for values in product(*components)])
    actual=completed.loc[completed.switch,'alternative_minus_leader'].sum()
    comparator=pd.DataFrame([dict(completed=len(completed),switched=int(completed.switch.sum()),
                                  sum_gross_delta=actual,placebos=len(placebos),
                                  median_placebo=np.median(placebos),
                                  one_sided_p=(placebos>=actual-1e-12).mean())])
    comparator.to_csv(OUT/'分年同频切换对照.csv',index=False,encoding='utf-8-sig')
    metrics=pd.read_csv(OUT/'账户指标.csv')
    assert len(metrics)==20 and metrics.end.nunique()==1 and metrics.rf_complete.all()
    assert metrics.groupby(['window','strategy']).capital.nunique().eq(2).all()
    expected=signals.set_index('signal')
    for row in metrics[metrics.window.eq('2020起')].itertuples():
        holdings=pd.read_parquet(ROOT/row.source/'holdings.parquet')
        holdings=holdings[holdings.signal.isin(expected.index)].set_index('signal').code.sort_index()
        required=expected['leader' if row.strategy==BASE else 'selected'].sort_index().rename('code')
        pd.testing.assert_series_equal(holdings,required)
    print(comparator.to_string(index=False))
    print(metrics[metrics.window.isin(['2020起','2026六月起'])][
        ['strategy','window','capital','net_return','sharpe','max_drawdown']].to_string(index=False))


if __name__=='__main__':
    main()
