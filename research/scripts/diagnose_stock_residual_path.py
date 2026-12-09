"""Point-in-time stock residual-strength diagnostics by month and industry."""
import math

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from diagnose_e007_stock_transfer import OUT as TRANSFER, PROXY, ROOT, R, STORE, seats


OUT = R / 'research_stock_residual_path'
FACTORS = ('raw', 'A20', 'prefit', 'scaled', 'clipped', 'two_halves')


def prices():
    calendar = pd.DatetimeIndex(STORE.calendar(start=STORE.manifest()['first'],
                                              end=STORE.manifest()['last']).date.unique())
    columns = ['date', 'ts_code', 'open', 'close', 'adj_factor', 'amount']
    frames = {'close': [], 'open': [], 'amount': []}
    for year in sorted(calendar.year.unique()):
        days = calendar[calendar.year == year]
        q = STORE.bars(start=str(days[0].date()), end=str(days[-1].date()), columns=columns)
        q['adj_factor'] = q.adj_factor.where(q.adj_factor.gt(0))
        for name in ('open', 'close'):
            q[name] = q[name].where(q[name].gt(0)) * q.adj_factor
        for name, parts in frames.items():
            parts.append(q.pivot(index='date', columns='ts_code', values=name).astype('float32'))
    return calendar, {k: pd.concat(v).reindex(calendar) for k, v in frames.items()}


def slopes(y, m, p, width, minimum):
    y, m, p = y[-width:], m[-width:], p[-width:]
    x = np.broadcast_to(m, y.shape)
    valid = np.isfinite(y) & np.isfinite(x) & np.isfinite(p)
    n = valid.sum(axis=0)

    def center(a):
        avg = np.where(valid, a, 0).sum(axis=0) / n.clip(min=1)
        return np.where(valid, a-avg, 0)

    x, p, y = center(x), center(p), center(y)
    xx, pp, xp = np.sum(x*x, axis=0), np.sum(p*p, axis=0), np.sum(x*p, axis=0)
    xy, py = np.sum(x*y, axis=0), np.sum(p*y, axis=0)
    det = xx*pp - xp*xp
    good = (n >= minimum) & (det > np.maximum(1e-8*xx*pp, 1e-18))
    det = np.where(good, det, np.nan)
    return (pp*xy-xp*py)/det, (xx*py-xp*xy)/det


def residual(y, m, p, training):
    b60 = np.array(slopes(y[training], m[training], p[training], 60, 50))
    b252 = np.array(slopes(y[training], m[training], p[training], 252, 200))
    b = (b60+b252)/2
    return y - (m*b[0] + p*b[1])


def scores(y, m):
    finite = np.isfinite(y)
    count = finite.sum(axis=1, keepdims=True)-finite
    total = np.nansum(y, axis=1, keepdims=True) - np.nan_to_num(y)
    industry = total / np.where(count >= 4, count, np.nan) - m
    early = residual(y, m, industry, slice(None, -20))
    current = residual(y, m, industry, slice(-252, None))
    training = early[:-20]
    n = np.isfinite(training).sum(axis=0)
    sigma = np.full(y.shape[1], np.nan)
    enough = n >= 200
    sigma[enough] = np.nanstd(training[:, enough], axis=0, ddof=1)
    unit = early[-20:] / np.where(sigma > 1e-8, sigma, np.nan)
    return pd.DataFrame(dict(raw=y[-20:].sum(axis=0), A20=current[-20:].sum(axis=0),
                             prefit=early[-20:].sum(axis=0), scaled=unit.sum(axis=0)/np.sqrt(20),
                             clipped=np.clip(unit, -2, 2).sum(axis=0)/np.sqrt(20),
                             two_halves=np.minimum(unit[:10].sum(axis=0), unit[10:].sum(axis=0))/np.sqrt(10)))


def observe():
    dates, px = prices()
    index = pd.read_parquet(ROOT / 'data/sector_proxy_2010_20261113/000300.SH.parquet')
    index['date'] = pd.to_datetime(index.trade_date.astype(str), format='%Y%m%d')
    market = np.log(index.set_index('date').close.reindex(dates)).diff()
    close = px['close']
    log = np.log(close).diff()
    pairs = seats()
    high = set(pairs.entry)
    e007 = set(zip(pairs.loc[pairs.selected, 'entry'], pairs.loc[pairs.selected, 'industry'].map(PROXY)))
    months = pd.Series(dates, index=dates).groupby(dates.to_period('M')).agg(['first', 'last'])
    result, audit = [], []
    for i in range(1, len(months)-1):
        entry, end = months.iloc[i]
        signal = months.iloc[i-1]['last']
        at = dates.get_loc(signal)
        if at < 272 or market.iloc[at-271:at+1].isna().any():
            continue
        sw = STORE.industry_members(signal)[['ts_code', 'l1_code']].drop_duplicates()
        ambiguity = sw.ts_code.duplicated(keep=False)
        groups = sw[~ambiguity & sw.ts_code.isin(log.columns)].groupby('l1_code').ts_code.agg(list)
        m = market.iloc[at-271:at+1].to_numpy()[:, None]
        g_return = log.iloc[at-271:at+1]
        recent_amount = px['amount'].iloc[at-19:at+1]
        liquid = recent_amount.mean().ge(20000) & recent_amount.gt(0).sum().ge(18)
        forward = close.loc[end]/px['open'].loc[entry]-1
        for group, members in groups.items():
            members = sorted(members)
            signals = scores(g_return[members].to_numpy(dtype='float64'), m).set_axis(members)
            signals = signals.loc[liquid.reindex(members)].dropna()
            outcome = forward.reindex(signals.index)
            row = dict(signal=signal, entry=entry, end=end, industry=group,
                       e007_high=entry in high, e007_selected=(entry, group) in e007,
                       members=len(members), eligible=len(signals), covered=outcome.count())
            if len(signals) < 15 or outcome.notna().mean() < .90:
                audit.append(dict(row, status='insufficient_coverage'))
                continue
            audit.append(dict(row, status='ok'))
            result.append(signals.assign(**row, forward=outcome).rename_axis('code').reset_index())
    return pd.concat(result, ignore_index=True), pd.DataFrame(audit)


def evaluate(d):
    rows = []
    for (entry, industry), g in d.groupby(['entry', 'industry']):
        k = math.ceil(len(g)/5)
        y = g.forward
        row = dict(entry=entry, industry=industry, eligible=len(g),
                   e007_high=g.e007_high.iloc[0], e007_selected=g.e007_selected.iloc[0])
        common = []
        for factor in FACTORS:
            rank = g.sort_values([factor, 'code'], ascending=[False, True])
            top, bottom = rank.forward.head(k), rank.forward.tail(k)
            if min(top.notna().mean(), bottom.notna().mean()) < .80:
                break
            common.append(dict(row, factor=factor, ic=g[factor].corr(y, method='spearman'),
                               top=top.mean(), equal_mean=y.mean(), excess=top.mean()-y.mean(),
                               spread=top.mean()-bottom.mean(), median_excess=top.median()-y.median()))
        if len(common) == len(FACTORS):
            rows.extend(common)
    return pd.DataFrame(rows)


def exact_index(panel):
    ref = pd.read_csv(TRANSFER/'逐席位成分与覆盖.csv', parse_dates=['entry'])
    ref = ref[ref.scope.eq('index') & ref.selected & ref.status.eq('ok')]
    selected = ref[['entry', 'group', 'pool_members']].rename(columns={'group': 'industry'})
    selected['code'] = selected.pool_members.str.split('|')
    selected = selected.explode('code')[['entry', 'industry', 'code']]
    x = selected.merge(panel.drop(columns='industry'), on=['entry', 'code'], validate='many_to_one')
    capacity = x.groupby(['entry', 'industry']).forward.agg(['size', 'count'])
    eligible = capacity[(capacity['size'] >= 15) & (capacity['count'] >= .90*capacity['size'])].index
    return evaluate(x[x.set_index(['entry', 'industry']).index.isin(eligible)])


def summarize(d, exact):
    rng = np.random.default_rng(7007)
    rows = []
    both = exact.groupby('entry').filter(lambda g: g.industry.nunique() == 2)
    selected = d[d.e007_selected]
    other_high = d[d.e007_high & ~d.e007_selected & d.entry.isin(selected.entry)]
    subsets = {'all': d, '2021-2023': d[d.entry.dt.year.le(2023)],
               '2024+': d[d.entry.dt.year.ge(2024)], '2026-06+': d[d.entry.ge('2026-06-01')],
               'E007_high': d[d.e007_high], 'E007_other': d[~d.e007_high],
               'E007_selected_SW1': selected, 'E007_selected_SW1_pre2026': selected[selected.entry.dt.year.lt(2026)],
               'E007_other_SW1_same_dates': other_high, 'E007_selected_index': exact,
               'E007_selected_index_both': both, 'E007_selected_index_pre2026': exact[exact.entry.dt.year.lt(2026)]}
    metrics = ['ic', 'excess', 'spread', 'median_excess']
    for label, x in subsets.items():
        monthly = x.groupby(['entry', 'factor'])[metrics].mean().unstack('factor')
        if monthly.empty:
            continue
        for factor in FACTORS:
            row = dict(sample=label, factor=factor, months=len(monthly), groups=x.industry.nunique(),
                       first=monthly.index.min(), last=monthly.index.max())
            for metric in metrics:
                s = monthly[(metric, factor)]
                diff = s-monthly[(metric, 'A20')]
                row.update({metric: s.mean(), f'{metric}_positive': s.gt(0).sum(),
                            f'{metric}_ex_best': s.drop(s.idxmax()).mean(),
                            f'{metric}_diff_A20': diff.mean()})
                blocks = list(diff.groupby(diff.index.year))
                if len(blocks) >= 2:
                    idx = rng.integers(len(blocks), size=(10000, len(blocks)))
                    sizes = np.array([len(a) for _, a in blocks])
                    sums = np.array([a.sum() for _, a in blocks])
                    low, high = np.quantile(sums[idx].sum(axis=1)/sizes[idx].sum(axis=1), [.025, .975])
                    row.update({f'{metric}_diff_low': low, f'{metric}_diff_high': high})
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    panel, audit = observe()
    d = evaluate(panel)
    exact = exact_index(panel)
    assert d.groupby(['entry', 'industry']).factor.nunique().eq(len(FACTORS)).all()
    OUT.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(OUT/'个股因子面板.parquet', index=False)
    for frame, filename in [(audit, '行业与行情覆盖.csv'), (d, '同行业排序逐月.csv'),
                            (exact, 'E007指数成分验证.csv'), (summarize(d, exact), '分阶段因子诊断.csv')]:
        frame.to_csv(OUT/filename, index=False, encoding='utf-8-sig')
    print(len(panel), panel.code.nunique(), d.entry.nunique(), d.industry.nunique())


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
