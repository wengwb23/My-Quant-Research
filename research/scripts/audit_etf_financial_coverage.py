"""Separate calendar, index selection and information loss in earnings diagnostics."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from diagnose_etf_earnings_repricing import OUT, finance, snapshots


def monthly(groups, score):
    rows = []
    for date, q in groups.groupby('signal'):
        if len(q) < 5 or q[score].nunique() < 3:
            continue
        x = price_controls(q)
        high, low = buckets(q[score], q.return20.to_numpy(), x)
        rows.append(dict(signal=date, indices=len(q), high=high, low=low, spread=high-low))
    return pd.DataFrame(rows, columns=['signal','indices','high','low','spread'])


def price_controls(q):
    return np.column_stack([np.ones(len(q)),q[['momentum','A']].rank(pct=True)])


def buckets(score, returns, x):
    ranks = pd.Series(score).rank(pct=True).to_numpy()
    z = ranks-x@np.linalg.lstsq(x,ranks,rcond=None)[0]
    if np.ptp(z) < 1e-10:
        # Tied scores convey no ranking information. Preserve the paired month.
        return returns.mean(), returns.mean()
    above = z>np.median(z)
    return (returns[above].mean() if above.any() else np.nan, returns[~above].mean())


def preparations(groups):
    f = finance()
    old = f[['ts_code','end_date','ann_date','netprofit_yoy']].rename(
        columns={'ann_date':'prior_ann','netprofit_yoy':'prior_growth'})
    old['end_date'] += pd.DateOffset(years=1)
    f = f.merge(old,on=['ts_code','end_date'],validate='one_to_one')
    weight = snapshots()
    result = []
    for date, g in groups.groupby('signal'):
        recent = (f[f.ann_date.lt(date)].sort_values(['end_date','ann_date'])
                  .drop_duplicates('ts_code',keep='last').set_index('ts_code'))
        recent = recent.loc[recent.ann_date.ge(date-pd.Timedelta(days=45))
                            & recent.prior_ann.lt(recent.ann_date)]
        recent = recent.dropna(subset=['netprofit_yoy','prior_growth'])
        basket = []
        for r in g.itertuples():
            weights = weight[r.index][r.snapshot]
            weights = weights.loc[weights.index.intersection(recent.index)]
            assert np.isclose(weights.sum(), r.common_weight)
            source = recent.loc[weights.index,'netprofit_yoy'].gt(0).to_numpy()
            assert np.isclose(weights.to_numpy()@source/weights.sum(),r.growth)
            basket.append((weights.index,weights.to_numpy(),source))
        issuers = pd.Index(sorted(set().union(*(set(b[0]) for b in basket))))
        cohorts = [(issuers.get_indexer(index), weights, signs) for index,weights,signs in basket]
        result.append((date, cohorts, len(issuers), price_controls(g), g.return20.to_numpy()))
    return result


def mask_experiment(groups):
    prepared = preparations(groups)
    rng = np.random.default_rng(270007)
    results = []
    for run in range(400):
        for date, baskets, size, x, returns in prepared:
            priority = rng.random(size)
            scores, cover = [], []
            for ids, weight, signs in baskets:
                order = np.argsort(priority[ids])
                cumulative = np.cumsum(weight[order])
                end = np.argmin(np.abs(cumulative-.4))+1
                selected = order[:end]
                scores.append(weight[selected]@signs[selected]/cumulative[end-1])
                cover.append(cumulative[end-1])
            high, low = buckets(scores, returns, x)
            results.append((run,date,high,low,high-low,np.mean(cover)))
    return pd.DataFrame(results,columns=['run','signal','high','low','spread','retained_coverage'])


def main():
    frame = pd.read_csv(OUT/'同比与加速共同样本.csv',parse_dates=['signal','snapshot'])
    frame = frame.loc[frame.common_names.ge(5)].dropna(subset=['return20','A','momentum','growth'])
    high = frame[frame.common_weight.ge(.6)]
    anchor = monthly(high,'growth')
    dates = anchor.signal
    wide = frame[frame.common_weight.ge(.4)&frame.signal.isin(dates)]
    comparisons = {'high_original':anchor,'wide_same_dates':monthly(wide,'growth'),
                   'added_indices_only':monthly(wide[wide.common_weight.lt(.6)],'growth'),
                   'coverage_only_same_wide_pool':monthly(wide,'common_weight')}
    grid = [monthly(frame[frame.common_weight.ge(level)],'growth').assign(threshold=level)
            for level in (.30,.35,.40,.45,.50,.55,.60,.65,.70,.75)]
    masks = mask_experiment(high[high.signal.isin(dates)])
    assert masks.groupby('run').signal.nunique().eq(len(dates)).all()
    for name,data in [('覆盖门槛网格',pd.concat(grid)),('覆盖日历与指数组成',pd.concat(
        [d.assign(test=name) for name,d in comparisons.items()])),('固定样本随机遮盖',masks)]:
        data.to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
