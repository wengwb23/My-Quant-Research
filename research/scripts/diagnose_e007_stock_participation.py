"""Diagnose concentration and forward stock participation within frozen ETF industry pools."""
import math

import numpy as np
import pandas as pd

from diagnose_e007_stock_transfer import OUT as PRIOR, PROXY, REF, R, STORE, seats, snapshots
from diagnose_extended_etf_states import EXT, SCOPE


OUT = R / 'research_e007_stock_participation'
TARGETS = ['mean', 'median', 'rising', 'trimmed', 'without_prior_leaders']


def expanded_seats():
    x = pd.read_parquet(EXT / 'industry_representatives.parquet')
    x = x[x.scope.eq(SCOPE)].copy()
    exact = pd.read_csv(REF / 'ETF_index_exact_name_mapping.csv')
    exact = exact[exact.status.eq('unique_exact_match')].set_index('key').index_codes
    x['index_code'] = x.benchmark_key.map(exact).fillna(x.benchmark_key.str.replace(r'100$', '', regex=True).map(exact))
    canonical = x.canonical_index.str.replace('^idx:', '', regex=True)
    x['index_code'] = x.index_code.fillna(canonical.where(canonical.isin(exact)))
    return x.rename(columns={'category': 'industry'}).assign(selected=False)


def prices(dates, signal, entry, end):
    past = dates[dates <= signal][-21:]
    q = STORE.bars(start=str((past[0] if len(past) else entry).date()),
                   end=str(end.date()), columns=['date', 'ts_code', 'open', 'close', 'adj_factor'])
    raw = q.set_index(['date', 'ts_code'])

    def adjusted(date, field):
        if date not in raw.index.get_level_values(0):
            return pd.Series(dtype=float)
        daily = raw.loc[date]
        p = daily[field].where(daily[field].gt(0))
        return (p * daily.adj_factor.where(daily.adj_factor.gt(0))).dropna()

    forward = (adjusted(end, 'close') / adjusted(entry, 'open') - 1).dropna()
    trailing = (adjusted(signal, 'close') / adjusted(past[0], 'close') - 1).dropna() if len(past) == 21 else pd.Series(dtype=float)
    history = q[q.date.isin(past[-20:]) & q.close.gt(0)].groupby('ts_code').size()
    return forward, trailing, history[history.ge(15)].index


def measure(members, forward, trailing):
    y = forward.reindex(members)
    x = trailing.reindex(members)
    total = len(members)
    out = dict(n=total, n_forward=y.count(), n_trailing=x.count())
    if total < 8 or y.count() / total < .90:
        out['status'] = 'insufficient_forward'
        return out
    valid = y.dropna().sort_values()
    trim = math.ceil(len(valid) * .10)
    bottom = valid.iloc[:-trim]
    out.update(status='ok', mean=valid.mean(), median=valid.median(), rising=valid.gt(0).mean(),
               trimmed=bottom.mean(), upper_tail_lift=valid.mean()-bottom.mean())
    if x.count() / total < .90:
        return out
    x = x.dropna().sort_index()
    leaders = x.sort_values(ascending=False, kind='stable').head(math.ceil(len(x)*.20)).index
    rest = x.index.difference(leaders)
    rest_y = y.reindex(rest)
    if rest_y.notna().mean() >= .90:
        out['without_prior_leaders'] = rest_y.mean()
    out.update(trailing_breadth=x.gt(0).mean(), trailing_median=x.median(), trailing_equal=x.mean())
    return out


def observe(original, expanded):
    weights = snapshots()
    d = pd.concat([original.assign(sample='E007'), expanded.assign(sample='expanded')], ignore_index=True)
    dates = pd.DatetimeIndex(STORE.calendar(start=STORE.manifest()['first'],
                                           end=STORE.manifest()['last']).date.unique())
    cutoff = dates[-1].to_period('M')
    d = d[d.entry.dt.to_period('M').lt(cutoff) & d.entry.ge(dates[0])].copy()
    out = []
    for (signal, entry), g in d.groupby(['signal', 'entry']):
        end = dates[dates.to_period('M') == entry.to_period('M')][-1]
        y, past, eligible = prices(dates, signal, entry, end)
        sw = STORE.industry_members(signal)[['ts_code', 'l1_code']].drop_duplicates()
        sw = sw[~sw.ts_code.duplicated(keep=False)]
        groups = sw.groupby('l1_code').ts_code.agg(list)
        cached = {}
        for item in g.itertuples():
            history = weights.get(item.index_code, {})
            snap = max((s for s in history if 31 <= (signal-s).days <= 150), default=None)
            proxy = PROXY.get(item.industry)
            base = dict(sample=item.sample, signal=signal, entry=entry, end=end, code=item.code,
                        category=item.industry, selected=item.selected, A=item.A20, etf_trailing=item.return20,
                        market_breadth=item.breadth)
            for scope, key, date in [('index', item.index_code, snap), ('SW1', proxy, None)]:
                row = dict(base, scope=scope, group=key, snapshot=date)
                cache_key = (scope, key, date)
                if cache_key not in cached:
                    if scope == 'index' and snap is not None:
                        stat = measure(history[snap].index, y, past)
                    elif scope == 'SW1' and proxy in groups:
                        stat = measure(pd.Index(groups[proxy]).intersection(eligible), y, past)
                    else:
                        stat = dict(status='missing_group' if pd.isna(key) else 'missing_membership')
                    cached[cache_key] = stat
                out.append(dict(row, **cached[cache_key]))
    return pd.DataFrame(out)


def concentrate(observations):
    rows = []
    original = observations[observations['sample'].eq('E007') & observations.status.eq('ok')]
    for (scope, entry), d in original.groupby(['scope', 'entry']):
        d = d.sort_values('selected', ascending=False).drop_duplicates('group')
        for metric in TARGETS:
            common = d.dropna(subset=[metric])
            top = common[common.selected]
            other = common[~common.selected]
            if len(top) == 2 and len(other) >= 3:
                rows.append(dict(scope=scope, entry=entry, metric=metric, peers=len(other),
                                 selected=top[metric].mean(), baseline=other[metric].mean(),
                                 spread=top[metric].mean()-other[metric].mean(),
                                 same_sample_mean_spread=top['mean'].mean()-other['mean'].mean()))
    return pd.DataFrame(rows)


def association(observations):
    rows = []
    wide = observations[observations['sample'].eq('expanded') & observations.status.eq('ok')]
    fields = ['trailing_breadth', 'A', 'etf_trailing', 'mean', 'median', 'rising']
    for (scope, entry), g in wide.groupby(['scope', 'entry']):
        breadth = g.market_breadth.iloc[0]
        # Archived representative order is not used to break proxy ties.
        g = g.dropna(subset=fields).sort_values('code').groupby('group')[fields].mean()
        if len(g) < 8 or g.trailing_breadth.nunique() < 3:
            continue
        rank = g.rank(pct=True)
        x = rank.trailing_breadth
        controls = np.column_stack([np.ones(len(g)), rank.A, rank.etf_trailing])
        rx = x - controls @ np.linalg.lstsq(controls, x, rcond=None)[0]
        if rx.std() < 1e-10:
            continue
        for metric in ('mean', 'median', 'rising'):
            y = rank[metric]
            ry = y - controls @ np.linalg.lstsq(controls, y, rcond=None)[0]
            single = {}
            for factor in ('A', 'etf_trailing'):
                z = rank[factor]
                if z.std() > 1e-10:
                    sx = x-x.corr(z)*x.std()/z.std()*z
                    sy = y-y.corr(z)*y.std()/z.std()*z
                    single[f'partial_given_{factor}'] = sx.corr(sy) if sx.std() > 1e-10 and sy.std() > 1e-10 else np.nan
            rows.append(dict(scope=scope, entry=entry, metric=metric, groups=len(g),
                             market_breadth=breadth,
                             rank_ic=x.corr(y), partial_ic=rx.corr(ry),
                             extreme_spread=g.loc[x.ge(2/3), metric].mean()-g.loc[x.le(1/3), metric].mean(),
                             **single))
    return pd.DataFrame(rows)


def summarize(d, fields):
    rows = []
    rng = np.random.default_rng(7007)
    for (scope, metric), g in d.groupby(['scope', 'metric']):
        samples = [('all', g), ('pre2026', g[g.entry.dt.year.lt(2026)]),
                   ('2020-2023', g[g.entry.dt.year.le(2023)]), ('2024+', g[g.entry.dt.year.ge(2024)])]
        if 'market_breadth' in g:
            samples += [('high', g[g.market_breadth.ge(.70)]), ('not_high', g[g.market_breadth.lt(.70)]),
                        ('2026-06+', g[g.entry.ge('2026-06-01')])]
        for name, a in samples:
            for field in fields:
                a_field = a.dropna(subset=[field])
                if a_field.empty:
                    continue
                blocks = list(a_field.groupby(a_field.entry.dt.year)[field])
                counts = np.array([len(value) for _, value in blocks])
                sums = np.array([value.sum() for _, value in blocks])
                idx = rng.integers(len(blocks), size=(10000, len(blocks)))
                low, high = np.quantile(sums[idx].sum(axis=1)/counts[idx].sum(axis=1), [.025, .975])
                if len(blocks) < 2:
                    low = high = np.nan
                s = a_field[field]
                rows.append(dict(scope=scope, metric=metric, sample=name, statistic=field, months=len(s),
                                 years=len(blocks), first=a_field.entry.min(), last=a_field.entry.max(),
                                 positive=s.gt(0).sum(), average=s.mean(), low=low, high=high,
                                 ex_best=s.drop(s.idxmax()).mean()))
    return pd.DataFrame(rows)


def main():
    observed = observe(seats(), expanded_seats())
    concentration = concentrate(observed)
    diagnostics = association(observed)
    previous = pd.read_csv(PRIOR / '逐月同行比较.csv', parse_dates=['entry'])
    check = concentration[concentration.metric.eq('mean')].merge(previous, on=['scope', 'entry'], validate='one_to_one')
    assert previous.diff_mean.count() == len(check) and np.allclose(check.spread, check.diff_mean)
    OUT.mkdir(parents=True, exist_ok=True)
    for d, filename in [(observed, '逐月成分观察.csv'), (concentration, 'E007领先来源逐月.csv'),
                        (diagnostics, '行业参与度逐月排序.csv'),
                        (summarize(concentration, ['spread', 'same_sample_mean_spread']), 'E007领先来源汇总.csv'),
                        (summarize(diagnostics, ['rank_ic', 'partial_given_A', 'partial_given_etf_trailing',
                                                 'partial_ic', 'extreme_spread']), '行业参与度汇总.csv')]:
        d.to_csv(OUT / filename, index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
