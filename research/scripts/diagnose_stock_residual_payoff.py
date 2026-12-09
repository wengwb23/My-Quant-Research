"""Attribute the frozen double-window versus raw-momentum top-quintile spread."""
import math

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from diagnose_stock_residual_industry_state import OUT as STATE, PRIOR, R, exact_pool
from diagnose_stock_residual_path import prices


OUT = R / 'research_stock_residual_payoff'
DIFFS = ['total', 'upside', 'downside', 'early', 'late', 'rise_share', 'left_tail', 'past_raw',
         'past_vol', 'past_abs_peak', 'past_amount', 'worst_close', 'relative_upside', 'relative_downside']


def selections(g):
    n = math.ceil(len(g)/5)
    a = g.sort_values(['two_halves', 'code'], ascending=[False, True]).head(n).set_index('code')
    b = g.sort_values(['raw', 'code'], ascending=[False, True]).head(n).set_index('code')
    return n, a, b


def relative_parts(g):
    n, a, b = selections(g)
    common = a.index.intersection(b.index)
    a, b = a.total.drop(common), b.total.drop(common)
    if a.isna().any() or b.isna().any():
        return {}
    base = g.total.mean()
    pieces = {}
    for name, bound in [('relative_upside', {'lower': 0}), ('relative_downside', {'upper': 0})]:
        x, y = (a-base).clip(**bound), (b-base).clip(**bound)
        pieces.update({name: (x.sum()-y.sum())/n, f'{name}_double_only': x.mean(), f'{name}_raw_only': y.mean()})
    return pieces


def stock_paths(stocks, dates, quotes):
    daily = np.log(quotes['close']).diff()
    prior_vol = daily.rolling(20, min_periods=20).std()
    prior_peak = daily.abs().rolling(20, min_periods=20).max()
    prior_amount = quotes['amount'].rolling(20, min_periods=18).mean()
    parts = []
    for (signal, entry, end), g in stocks.groupby(['signal', 'entry', 'end']):
        codes = g.code
        start_price = quotes['open'].loc[entry, codes]
        current = dates[(dates >= entry) & (dates <= end)]
        path = quotes['close'].loc[current, codes]
        fifth = path.iloc[4]
        full = path.iloc[-1]/start_price-1
        assert np.allclose(full, g.set_index('code').forward.reindex(codes), equal_nan=True)
        parts.append(pd.DataFrame(dict(entry=entry, code=codes.to_numpy(), total=full.to_numpy(),
                                       early=(fifth/start_price-1).to_numpy(),
                                       late=((path.iloc[-1]-fifth)/start_price).to_numpy(),
                                       past_vol=prior_vol.loc[signal, codes].to_numpy(),
                                       past_abs_peak=prior_peak.loc[signal, codes].to_numpy(),
                                       past_amount=(prior_amount.loc[signal, codes]/1000).to_numpy(),
                                       worst_close=(path.min()/start_price-1).where(path.notna().all()).to_numpy())))
    return pd.concat(parts, ignore_index=True)


def contributions(g):
    n, path, raw = selections(g)
    overlap = path.index.intersection(raw.index)
    leg_a, leg_b = path.drop(overlap), raw.drop(overlap)
    result = dict(replacements=len(leg_a), names=n, overlap=len(overlap)/n)
    if leg_a[['total', 'early', 'late']].isna().any().any() or leg_b[['total', 'early', 'late']].isna().any().any():
        return dict(result, status='missing_endpoint')
    result['status'] = 'ok'
    fields = {'total': g.total, 'early': g.early, 'late': g.late, 'upside': g.total.clip(lower=0),
              'downside': g.total.clip(upper=0), 'rise_share': g.total.gt(0), 'left_tail': g.total.lt(-.10),
              'past_raw': g.raw, 'past_vol': g.past_vol, 'past_abs_peak': g.past_abs_peak,
              'past_amount': g.past_amount, 'worst_close': g.worst_close}
    for name, v in fields.items():
        lookup = pd.Series(v.to_numpy(dtype=float), index=g.code)
        a, b = lookup.reindex(leg_a.index), lookup.reindex(leg_b.index)
        if a.isna().any() or b.isna().any():
            result[name] = np.nan
            continue
        result[name] = (a.sum()-b.sum())/n
        if len(a):
            result[f'{name}_double_only'], result[f'{name}_raw_only'] = a.mean(), b.mean()
    assert np.isclose(result['total'], result['early']+result['late'], atol=1e-6)
    assert np.isclose(result['total'], result['upside']+result['downside'], atol=1e-6)
    result.update(relative_parts(g))
    assert np.isclose(result['total'], result['relative_upside']+result['relative_downside'], atol=1e-6)
    return result


def summary(table):
    rng = np.random.default_rng(7007)
    out = []
    for scope, group in table[table.status.eq('ok')].groupby('scope'):
        sets = {'all': group, '2021-2023': group[group.entry.dt.year.le(2023)],
                '2024+': group[group.entry.dt.year.ge(2024)], '2026-06+': group[group.entry.ge('2026-06-01')],
                'high_market': group[group.e007_high], 'other_market': group[~group.e007_high]}
        if scope == 'index':
            since2024 = group[group.entry.dt.year.ge(2024)]
            sets.update(high_A_2024=since2024[since2024.high_A], other_A_2024=since2024[~since2024.high_A])
        for name, d in sets.items():
            cols = DIFFS + ['overlap', *[f'{x}_{leg}' for x in DIFFS for leg in ('double_only', 'raw_only')]]
            monthly = d.groupby('entry')[cols].mean()
            for key in cols:
                y = monthly[key].dropna()
                if y.empty:
                    continue
                lo = hi = np.nan
                blocks = list(y.groupby(y.index.year))
                if len(blocks) >= 2:
                    idx = rng.integers(len(blocks), size=(10000, len(blocks)))
                    n = np.array([len(v) for _, v in blocks])
                    v = np.array([v.sum() for _, v in blocks])
                    lo, hi = np.quantile(v[idx].sum(axis=1)/n[idx].sum(axis=1), [.025, .975])
                out.append(dict(scope=scope, sample=name, metric=key, months=len(y), groups=len(d),
                                average=y.mean(), wins=y.gt(0).sum(), low95=lo, high95=hi))
    return pd.DataFrame(out)


def main():
    panel = pd.read_parquet(PRIOR/'个股因子面板.parquet')
    cohorts, _ = exact_pool(panel)
    fixed = pd.read_csv(STATE/'行业条件逐组.csv', parse_dates=['entry'])
    fixed['high_A'] = fixed.groupby(['scope', 'entry']).strength.rank(pct=True).gt(2/3)
    dates, quotes = prices()
    paths = stock_paths(panel, dates, quotes)
    p = pd.concat([panel.assign(scope='SW1'), cohorts.assign(scope='index')], ignore_index=True)
    p = p.merge(fixed[['scope', 'entry', 'industry', 'high_A']], on=['scope', 'entry', 'industry'], validate='many_to_one')
    p = p.merge(paths, on=['entry', 'code'], validate='many_to_one')
    results = []
    for (scope, entry, industry), g in p.groupby(['scope', 'entry', 'industry']):
        results.append(dict(scope=scope, entry=entry, industry=industry, e007_high=g.e007_high.iloc[0],
                            high_A=g.high_A.iloc[0], **contributions(g)))
    rows = pd.DataFrame(results)
    assert len(rows) == len(fixed)
    OUT.mkdir(exist_ok=True)
    rows.to_csv(OUT/'逐行业替换归因.csv', index=False, encoding='utf-8-sig')
    summary(rows).to_csv(OUT/'替换归因汇总.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
