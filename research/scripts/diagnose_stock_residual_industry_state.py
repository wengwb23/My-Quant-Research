"""Test whether industry strength conditions the frozen stock residual-path score."""
import math

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from diagnose_e007_stock_participation import expanded_seats, snapshots
from diagnose_stock_residual_path import OUT as PRIOR, R, evaluate


OUT = R / 'research_stock_residual_industry_state'
METRICS = ['two_halves', 'vs_A', 'vs_raw', 'ic_vs_raw', 'ic_two']


def exact_pool(stocks):
    reps = expanded_seats()
    reps = reps[reps.entry.isin(stocks.entry)].sort_values(['amount20', 'code'], ascending=[False, True])
    reps = reps[reps.index_code.isna() | ~reps.duplicated(['entry', 'index_code'])]
    weights = snapshots()
    candidates, audit = [], []
    for x in reps.itertuples():
        history = weights.get(x.index_code, {})
        day = max((d for d in history if 31 <= (x.signal-d).days <= 150), default=None)
        row = dict(entry=x.entry, industry=x.index_code, code=x.code, category=x.industry,
                   snapshot=day, strength=x.A20, momentum=x.return20, breadth=x.breadth)
        if day is None:
            audit.append(dict(row, status='unmapped' if pd.isna(x.index_code) else 'missing_snapshot'))
        else:
            audit.append(dict(row, status='snapshot_available'))
            candidates.extend(dict(entry=x.entry, industry=x.index_code, code=c) for c in history[day].index)
    cohort = pd.DataFrame(candidates).merge(stocks.drop(columns='industry'), on=['entry', 'code'], validate='many_to_one')
    coverage = cohort.groupby(['entry', 'industry']).forward.agg(eligible='size', covered='count')
    good = coverage[coverage.eligible.ge(15) & coverage.covered.ge(.90*coverage.eligible)].index
    cohort = cohort[cohort.set_index(['entry', 'industry']).index.isin(good)]
    return cohort, pd.DataFrame(audit).merge(coverage, on=['entry', 'industry'], how='left')


def prepare(stocks):
    sw = pd.read_csv(PRIOR/'同行业排序逐月.csv', parse_dates=['entry'])
    # The median trailing stock return provides a second, broader definition of industry strength.
    sw_signal = stocks.groupby(['entry', 'industry']).raw.median().rename('strength').reset_index()
    industry_index, audit = exact_pool(stocks)
    exact = evaluate(industry_index)
    sector = paired(sw).merge(sw_signal, on=['entry', 'industry'], validate='one_to_one').assign(scope='SW1')
    benchmark = paired(exact).merge(audit.dropna(subset=['industry']), on=['entry', 'industry'],
                                    validate='one_to_one').assign(scope='index')
    assert benchmark.strength.notna().all()
    return pd.concat([benchmark, sector], ignore_index=True), industry_index, audit


def paired(d):
    x = d.pivot(index=['entry', 'industry', 'e007_high'], columns='factor', values=['excess', 'ic'])
    return pd.DataFrame(dict(two_halves=x['excess']['two_halves'], A20=x['excess']['A20'], raw=x['excess']['raw'],
                             vs_A=x['excess']['two_halves']-x['excess']['A20'],
                             vs_raw=x['excess']['two_halves']-x['excess']['raw'],
                             ic_vs_raw=x['ic']['two_halves']-x['ic']['raw'], ic_two=x['ic']['two_halves'])).reset_index()


def condition(d):
    out = []
    for (scope, entry), g in d.groupby(['scope', 'entry']):
        signals = ['strength', 'momentum'] if scope == 'index' else ['strength']
        for field in signals:
            valid = g.dropna(subset=[field, *METRICS])
            if len(valid) < 8:
                continue
            rank = valid[field].rank(pct=True)
            low, mid, high = rank.le(1/3), rank.gt(1/3) & rank.le(2/3), rank.gt(2/3)
            for name in METRICS + ['A20', 'raw']:
                y = valid[name]
                if y.nunique() < 2:
                    continue
                other = 'momentum' if field == 'strength' else 'strength'
                partial = np.nan
                if scope == 'index' and valid[other].notna().all():
                    ranks = valid[[field, other, name]].rank(pct=True)
                    partial = ranks[field].corr(ranks[name])-ranks[field].corr(ranks[other])*ranks[name].corr(ranks[other])
                    denom = np.sqrt((1-ranks[field].corr(ranks[other])**2)*(1-ranks[name].corr(ranks[other])**2))
                    partial = partial/denom if denom > 1e-8 else np.nan
                out.append(dict(scope=scope, entry=entry, field=field, metric=name, groups=len(valid),
                                e007_high=valid.e007_high.iloc[0], rank_ic=rank.corr(y.rank()),
                                partial_ic=partial, low=y[low].mean(), middle=y[mid].mean(), high=y[high].mean(),
                                high_minus_low=y[high].mean()-y[low].mean()))
    return pd.DataFrame(out)


def key_summary(d):
    rng = np.random.default_rng(7007)
    out = []
    for (scope, field, metric), g in d.groupby(['scope', 'field', 'metric']):
        subsets = {'all': g, '2021-2023': g[g.entry.dt.year.le(2023)], '2024+': g[g.entry.dt.year.ge(2024)],
                   '2026-06+': g[g.entry.ge('2026-06-01')], 'high_market': g[g.e007_high], 'other_market': g[~g.e007_high]}
        for sample, q in subsets.items():
            for item in ('rank_ic', 'partial_ic', 'low', 'middle', 'high', 'high_minus_low'):
                y = q.set_index('entry')[item].dropna()
                if y.empty:
                    continue
                lo = hi = np.nan
                blocks = list(y.groupby(y.index.year))
                if len(blocks) >= 2:
                    idx = rng.integers(len(blocks), size=(10000, len(blocks)))
                    sizes = np.array([len(v) for _, v in blocks])
                    sums = np.array([v.sum() for _, v in blocks])
                    lo, hi = np.quantile(sums[idx].sum(axis=1)/sizes[idx].sum(axis=1), [.025, .975])
                out.append(dict(scope=scope, field=field, metric=metric, sample=sample, statistic=item,
                                months=len(y), mean=y.mean(), positive=y.gt(0).sum(), low95=lo, high95=hi))
    return pd.DataFrame(out)


def decompose(cohort):
    out = []
    for (entry, industry), g in cohort.groupby(['entry', 'industry']):
        k = math.ceil(len(g)/5)
        a = g.sort_values(['two_halves', 'code'], ascending=[False, True]).head(k).set_index('code').forward
        b = g.sort_values(['raw', 'code'], ascending=[False, True]).head(k).set_index('code').forward
        common = a.index.intersection(b.index)
        only_a, only_b = a.drop(common), b.drop(common)
        out.append(dict(entry=entry, industry=industry, overlap=len(common)/k, names=k,
                        both_full=a.notna().all() and b.notna().all(),
                        replacement=only_a.mean()-only_b.mean(), paired=a.mean()-b.mean()))
    return pd.DataFrame(out)


def stress(observations, monthly):
    indexes = observations[observations.scope.eq('index')]
    first_pool = indexes.loc[indexes.entry.eq(indexes.entry.min()), 'industry']
    target = "scope=='index' and field=='strength' and metric=='vs_raw'"
    original = monthly.query(target)
    fixed = condition(indexes[indexes.industry.isin(first_pool)]).query(target)
    rows = []
    for label, d in [('all_indexes', original), ('first_month_indexes', fixed)]:
        for year, g in d.groupby(d.entry.dt.year):
            rows.append(dict(check=label, year=str(year), months=len(g), difference=g.high_minus_low.mean()))
        for name, x in [('all', d), ('2024+', d[d.entry.dt.year.ge(2024)])]:
            greatest = x.high_minus_low.idxmax()
            rows.append(dict(check=label, year=name, months=len(x), difference=x.high_minus_low.mean(),
                             ex_best=x.drop(greatest).high_minus_low.mean(),
                             greatest=x.loc[greatest, 'entry']))
    return pd.DataFrame(rows)


def main():
    stocks = pd.read_parquet(PRIOR/'个股因子面板.parquet')
    assert not stocks.duplicated(['entry', 'code']).any()
    observations, cohort, coverage = prepare(stocks)
    monthly = condition(observations)
    exact = observations[observations.scope.eq('index')]
    replacement = decompose(cohort.merge(exact[['entry', 'industry']], on=['entry', 'industry'], validate='many_to_one'))
    OUT.mkdir(exist_ok=True)
    for frame, name in [(observations, '行业条件逐组.csv'), (coverage, 'ETF指数覆盖.csv'),
                        (monthly, '逐月条件检验.csv'), (key_summary(monthly), '条件检验汇总.csv'),
                        (replacement, '与原始动量重叠.csv'), (stress(observations, monthly), '固定池与年份压力核对.csv')]:
        frame.to_csv(OUT/name, index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
