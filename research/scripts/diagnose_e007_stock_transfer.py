"""Compare ordinary constituent returns and stock ranks on archived E007 signal dates."""
import re

import numpy as np
import pandas as pd

from diagnose_etf_stock_transfer import R, ROOT, STORE
from diagnose_etf_earnings_repricing import REF, snapshots
from diagnose_stock_residual_strength import fit
from research_A_industry_participation import MAP


OUT = R / 'research_e007_stock_transfer'
PROXY = MAP | {
    'semiconductor': '801080.SI', 'software': '801750.SI',
    'securities': '801790.SI', 'insurance_finance': '801790.SI',
}
FACTORS = {'A20': ('residual', False), 'low_turn': ('turn20', True), 'raw': ('ret20', False)}


def seats():
    source = R / 'research_e007_selection_gold_holding_results'
    d = pd.read_csv(source / '行业同日全池逐席位.csv', parse_dates=['signal', 'entry', 'stop'])
    d = d[d.status.eq('ok')].copy()
    official = pd.read_csv(REF / 'ETF_index_exact_name_mapping.csv')
    exact = official[official.status.eq('unique_exact_match')].set_index('key').index_codes
    meta = pd.read_parquet(ROOT / 'data/etf_full_history_2010/catalog.parquet')
    names = meta.drop_duplicates('ts_code').set_index('ts_code').benchmark
    d['key'] = d.code.map(names).fillna('').map(
        lambda s: re.sub(r'[\s×*%]|收益率|收益', '', re.sub(r'\s*[×*]\s*100\s*%\s*$', '', s)))
    d['index_code'] = d.key.map(exact)
    archived = pd.read_csv(R / 'research_s002_top2_risk_audit_results/高广度逐月逐席位.csv')
    selected = set(zip(archived.loc[archived['rank'].le(2), 'signal'],
                       archived.loc[archived['rank'].le(2), 'code']))
    assert selected == set(zip(d.loc[d.selected, 'signal'].dt.strftime('%Y-%m-%d'), d.loc[d.selected, 'code']))
    return d


def forward_returns(signal, entry, end, dates):
    previous = dates[dates <= signal][-20:]
    start = previous[0] if len(previous) else entry
    q = STORE.bars(start=str(start.date()), end=str(end.date()),
                   columns=['date', 'ts_code', 'open', 'close', 'adj_factor'])
    buy = q[q.date.eq(entry)].set_index('ts_code')
    sell = q[q.date.eq(end)].set_index('ts_code')
    open_price = buy.open.where(buy.open.gt(0)) * buy.adj_factor.where(buy.adj_factor.gt(0))
    close_price = sell.close.where(sell.close.gt(0)) * sell.adj_factor.where(sell.adj_factor.gt(0))
    count = q[q.date.isin(previous) & q.close.gt(0)].groupby('ts_code').size()
    return (close_price / open_price - 1).dropna(), count[count.ge(15)].index


def describe(row, members, returns, eligible=None):
    members = pd.Index(members).unique()
    if eligible is not None:
        members = members.intersection(eligible)
    r = returns.reindex(members)
    size = len(r)
    observed = int(r.notna().sum())
    row.update(members=size, observed=observed, coverage=observed / size if size else 0,
               pool_members='|'.join(members))
    if size < 8 or row['coverage'] < .90:
        return dict(row, status='insufficient_returns')
    return dict(row, status='ok', mean=r.mean(), median=r.median(), rising=r.dropna().gt(0).mean(),
                members_used='|'.join(r.dropna().index))


def observe(d, panel):
    weights = snapshots()
    dates = pd.DatetimeIndex(STORE.calendar(start='2020-01-02', end=STORE.manifest()['last']).date.unique())
    results, ranks = [], []
    for signal, g in d.groupby('signal'):
        entry = g.entry.iloc[0]
        end = dates[dates.to_period('M') == entry.to_period('M')][-1]
        assert end < g.stop.iloc[0] and entry in dates
        returns, eligible = forward_returns(signal, entry, end, dates)
        sw = STORE.industry_members(signal)
        sw = sw[['ts_code', 'l1_code']].drop_duplicates()
        sw = sw[~sw.ts_code.duplicated(keep=False)]
        groups = sw.groupby('l1_code').ts_code.agg(list)
        narrow = panel[panel.signal.eq(signal) & panel.entry.eq(entry) & panel.exit.eq(end)].set_index('code')
        for seat in g.itertuples():
            row = dict(signal=signal, entry=entry, end=end, code=seat.code, category=seat.industry,
                       selected=seat.selected, raw=seat.raw, ranked_five=seat.ranked_five)
            idx = seat.index_code
            history = weights.get(idx, {})
            snap = max((day for day in history if 31 <= (signal - day).days <= 150), default=None)
            exact = dict(row, scope='index', group=idx, snapshot=snap)
            if snap is None:
                results.append(dict(exact, status='missing_index' if pd.isna(idx) else 'missing_snapshot'))
            else:
                constituents = history[snap].index
                results.append(describe(exact, constituents, returns))
                if seat.selected:
                    same = narrow.reindex(constituents)
                    same = same.dropna(subset=['forward_month', *(col for col, _ in FACTORS.values())])
                    if len(same) >= 8:
                        y = returns.reindex(same.index)
                        assert np.allclose(y, same.forward_month, rtol=1e-3, atol=1e-4)
                        for name, (column, ascending) in FACTORS.items():
                            top = same.sort_values(column, ascending=ascending, kind='stable').head(2)
                            ranks.append(dict(exact, factor=name, n=len(same), baseline=y.mean(),
                                              excess=y.reindex(top.index).mean()-y.mean(),
                                              rank_ic=same[column].mul(-1 if ascending else 1)
                                              .corr(y, method='spearman')))
            proxy = PROXY.get(seat.industry)
            sw_row = dict(row, scope='SW1', group=proxy)
            if proxy in groups:
                results.append(describe(sw_row, groups[proxy], returns, eligible))
            else:
                results.append(dict(sw_row, status='missing_industry_proxy'))
    return pd.DataFrame(results), pd.DataFrame(ranks)


def compare(rows, ranks, paired):
    outputs = []
    for (scope, entry), g in rows.groupby(['scope', 'entry']):
        good = g[g.status.eq('ok')]
        picks = good[good.selected].drop_duplicates('group')
        pools = good.sort_values('selected', ascending=False).drop_duplicates('group')
        peers = pools[~pools.selected]
        row = dict(scope=scope, entry=entry, registered=len(g), available=len(pools),
                   seats=len(good[good.selected]), distinct_selected=len(picks), peers=len(peers))
        if len(picks) == 2 and len(peers) >= 3:
            for m in ('mean', 'median', 'rising'):
                row[f'selected_{m}'] = picks[m].mean()
                row[f'peer_{m}'] = peers[m].mean()
                row[f'diff_{m}'] = picks[m].mean() - peers[m].mean()
            raw = good[good.raw].drop_duplicates('group')
            row['raw_diff_mean'] = picks['mean'].mean() - raw['mean'].mean() if len(raw) == 2 else np.nan
            row['pool_returns'] = '|'.join(map(str, pools['mean']))
        outputs.append(row)
    m = pd.DataFrame(outputs)
    ranks = ranks.assign(month=ranks.entry.dt.to_period('M').astype(str))
    sw = rows[(rows.scope == 'SW1') & rows.selected & rows.status.eq('ok')].copy()
    sw['month'] = sw.entry.dt.to_period('M').astype(str)
    sw = sw.merge(paired[paired.factor.isin(FACTORS)], left_on=['month', 'group'],
                  right_on=['month', 'industry'], how='inner', validate='many_to_many')
    rank_months = pd.concat([ranks, sw]).drop_duplicates(['scope', 'month', 'group', 'factor'])
    with_both = rank_months.groupby(['scope', 'month', 'factor']).filter(lambda x: len(x) == 2)
    return m, rank_months, with_both


def intervals(months):
    rng = np.random.default_rng(7007)
    summaries = []
    for scope, full in months.dropna(subset=['diff_mean']).groupby('scope'):
        for sample, g in [('all', full), ('pre2026', full[full.entry.dt.year.lt(2026)]),
                          ('2020-2023', full[full.entry.dt.year.le(2023)]),
                          ('2024+', full[full.entry.dt.year.ge(2024)]),
                          ('ex_best', full.drop(index=full.diff_mean.idxmax()))]:
            if g.empty:
                continue
            blocks = list(g.groupby(g.entry.dt.year).diff_mean)
            indices = rng.integers(len(blocks), size=(20000, len(blocks)))
            totals = np.array([b.sum() for _, b in blocks])
            sizes = np.array([len(b) for _, b in blocks])
            ci = np.quantile(totals[indices].sum(axis=1) / sizes[indices].sum(axis=1), [.025, .975])
            draws = np.zeros(20000)
            for value in g.pool_returns:
                returns = np.fromstring(value, sep='|')
                i, j = np.triu_indices(len(returns), k=1)
                pair_diff = (returns[i] + returns[j]) / 2 - (returns.sum() - returns[i] - returns[j]) / (len(returns)-2)
                draws += rng.choice(pair_diff, size=len(draws))
            scores = g.diff_mean
            summaries.append(dict(scope=scope, sample=sample, months=len(g), years=len(blocks),
                                  positive=scores.gt(0).sum(), selected=g.selected_mean.mean(),
                                  peers=g.peer_mean.mean(), diff=scores.mean(), low=ci[0], high=ci[1],
                                  median_diff=g.diff_median.mean(), participation_diff=g.diff_rising.mean(),
                                  raw_diff=g.raw_diff_mean.mean(), raw_months=g.raw_diff_mean.count(),
                                  permutation_p=(1+np.count_nonzero(draws >= scores.sum()))/(len(draws)+1)))
    return pd.DataFrame(summaries)


def full_stock_ranks(rows):
    idx = pd.read_parquet(ROOT / 'data/benchmark.parquet')
    market = idx[idx.ts_code.eq('000300.SH')].set_index('date').close.sort_index()
    dates = pd.DatetimeIndex(STORE.calendar(start=STORE.manifest()['first'],
                                           end=STORE.manifest()['last']).date.unique())
    market = np.log(market.reindex(dates)).diff()
    output = []
    for signal, group in rows[rows.selected & rows.status.eq('ok')].groupby('signal'):
        days = dates[dates <= signal][-253:]
        if len(days) < 253 or market.reindex(days[1:]).isna().any():
            continue
        group = group.drop_duplicates(['scope', 'group'])
        codes = sorted({code for cell in group.pool_members for code in cell.split('|')})
        entry, end = group.entry.iloc[0], group.end.iloc[0]
        quotes = STORE.bars(codes=codes, start=str(days[0].date()), end=str(end.date()),
                            columns=['date', 'ts_code', 'open', 'close', 'adj_factor', 'turnover_rate'])
        close = quotes.close.where(quotes.close.gt(0)) * quotes.adj_factor.where(quotes.adj_factor.gt(0))
        op = quotes.open.where(quotes.open.gt(0)) * quotes.adj_factor.where(quotes.adj_factor.gt(0))
        px = quotes.assign(px=close, op=op)
        by_code = px[px.date.eq(end)].set_index('ts_code').px / px[px.date.eq(entry)].set_index('ts_code').op - 1
        history = px[px.date.isin(days)]
        wide = history.pivot(index='date', columns='ts_code', values='px').reindex(days)
        daily = np.log(wide).diff().iloc[1:]
        turn = history[history.date.isin(days[-20:])].groupby('ts_code').turnover_rate.agg(['mean', 'count'])
        for row in group.itertuples():
            members = sorted(set(row.pool_members.split('|')) & set(daily.columns))
            returns = daily[members]
            total, count = returns.sum(axis=1), returns.notna().sum(axis=1)
            ranked = []
            for code in members:
                own = returns[code]
                others = count - own.notna().astype(int)
                peer = ((total - own.fillna(0)) / others).where(others.ge(4))
                data = pd.DataFrame({'market': market.reindex(returns.index),
                                     'industry': peer - market.reindex(returns.index), 'stock': own})
                if data.iloc[-40:].isna().any().any() or turn.at[code, 'count'] < 15:
                    continue
                beta = fit(data)
                if beta is None:
                    continue
                recent = data.iloc[-20:]
                ranked.append(dict(code=code, residual=(recent.stock-recent[['market', 'industry']]@beta).sum(),
                                   ret20=recent.stock.sum(), turn20=turn.at[code, 'mean']))
            if len(ranked) < 8:
                continue
            ranked = pd.DataFrame(ranked).set_index('code')
            outcome = by_code.reindex(ranked.index)
            if outcome.notna().mean() < .90:
                continue
            picks = {name: ranked.sort_values(column, ascending=ascending, kind='stable').head(2).index
                     for name, (column, ascending) in FACTORS.items()}
            if any(outcome.reindex(codes).isna().any() for codes in picks.values()):
                continue
            for name, (column, ascending) in FACTORS.items():
                output.append(dict(scope=row.scope, group=row.group, month=str(entry.to_period('M')),
                                   code=row.code, factor=name, n=len(ranked), covered=outcome.count(),
                                   baseline=outcome.mean(), excess=outcome.loc[picks[name]].mean()-outcome.mean(),
                                   rank_ic=ranked[column].mul(-1 if ascending else 1)
                                   .corr(outcome, method='spearman'),
                                   picks='|'.join(picks[name])))
    return pd.DataFrame(output)


def summarize_stock(full):
    both = full.groupby(['scope', 'month', 'factor']).filter(lambda g: len(g) == 2)
    rows = []
    for sample, d in [('all', full), ('both', both), ('both_pre2026', both[both.month.lt('2026')])]:
        monthly = d.groupby(['scope', 'month', 'factor'])[['excess', 'rank_ic', 'baseline']].mean()
        for (scope, factor), g in monthly.reset_index().groupby(['scope', 'factor']):
            rows.append(dict(sample=sample, scope=scope, factor=factor, months=len(g),
                             positive=g.excess.gt(0).sum(), excess=g.excess.mean(),
                             ex_best=g.excess.drop(g.excess.idxmax()).mean(),
                             rank_ic=g.rank_ic.mean(), baseline=g.baseline.mean()))
    return pd.DataFrame(rows)


def main():
    source = R / 'research_stock_residual_strength'
    panel = pd.read_parquet(source / '个股A因子与覆盖.parquet')
    paired = pd.read_csv(source / '个股A同行业配对.csv')
    rows, ranks = observe(seats(), panel)
    months, rank_months, strict = compare(rows, ranks, paired)
    OUT.mkdir(parents=True, exist_ok=True)
    summaries = intervals(months)
    for data, file in [(rows, '逐席位成分与覆盖.csv'), (months, '逐月同行比较.csv'),
                       (rank_months, '行业内选股逐席位.csv'), (strict, '行业内选股两席齐备.csv'),
                       (summaries, '分段结果.csv')]:
        data.to_csv(OUT / file, index=False, encoding='utf-8-sig')
    print(summaries.round(4).to_string(index=False))
    full = full_stock_ranks(rows)
    full.to_csv(OUT / '全市场行业内选股逐席位.csv', index=False, encoding='utf-8-sig')
    summarize_stock(full).to_csv(OUT / '全市场行业内选股汇总.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
