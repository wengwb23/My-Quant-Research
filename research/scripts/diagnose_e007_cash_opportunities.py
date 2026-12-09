"""Compare continuation and rebound paths on frozen E007 cash dates."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from diagnose_extended_etf_states import CACHE, END, OUT as STATE_OUT, R, STORE, history


OUT = R / 'research_e007_cash_opportunities'
HORIZONS = (5, 10)
BENCHMARK = '510300.SH'


def write(frame, name):
    frame.to_csv(OUT / name, index=False, encoding='utf-8-sig')


def share_history(codes, quote_dates):
    years = sorted(set(quote_dates.year))
    columns = ['date', 'ts_code', 'fd_share', 'adj_factor']
    archive = [pd.read_parquet(STORE / 'daily_by_year' / f'year={y}' / 'prices.parquet',
                               columns=columns).loc[lambda d: d.ts_code.isin(codes)] for y in years]
    last = max(frame.date.max() for frame in archive)
    for day in quote_dates[quote_dates > last]:
        share_file = CACHE / f'{day:%Y%m%d}_shares.parquet'
        price_file = CACHE / f'{day:%Y%m%d}_prices.parquet'
        if share_file.exists() and price_file.exists():
            shares = pd.read_parquet(share_file, columns=['ts_code', 'fd_share'])
            factors = pd.read_parquet(price_file, columns=['ts_code', 'adj_factor'])
            archive.append(shares.merge(factors, on='ts_code', validate='one_to_one')
                           .loc[lambda d: d.ts_code.isin(codes)].assign(date=day))
    data = pd.concat(archive, ignore_index=True)
    return [data.pivot(index='date', columns='ts_code', values=field)
            .reindex(index=quote_dates, columns=codes) for field in columns[2:]]


def periods(dates):
    original = pd.read_csv(R / 'research_s003_top2_accounts_results/逐月信号核对.csv',
                           parse_dates=['signal'])
    original['entry'] = dates[dates.searchsorted(original.signal, side='right')]
    earlier = pd.read_csv(STATE_OUT / '扩展配置月覆盖与排除.csv', parse_dates=['entry'])
    earlier = earlier.loc[earlier.entry.lt('2020-01-01') & earlier.tag.eq('cash')]
    gold = pd.read_csv(R / 'research_s002_equal_gold_shadow_results/黄金事件_shadow.csv',
                       parse_dates=['exit', 'entry', 'signal']).query("mode == 'double_weak'")
    assert len(original) == 31 and len(earlier) == 15 and len(gold) == 9
    assert gold.exit.dt.to_period('M').eq(gold.entry.dt.to_period('M')).all()
    return pd.concat([
        original[['entry']].assign(kind='monthly_cash', start=original.entry),
        earlier[['entry']].assign(kind='older_proxy', start=earlier.entry),
        gold[['entry']].assign(kind='after_gold_exit', start=gold.exit),
    ], ignore_index=True).sort_values('start')


def observe(meta, quotes, dates, episodes):
    px = quotes.pivot(index='date', columns='ts_code', values='adj_close').reindex(dates)
    liquidity = quotes.pivot(index='date', columns='ts_code', values='amount').reindex(dates)
    liquidity = liquidity.where(liquidity.gt(0)).rolling(20, min_periods=20).mean()
    codes = meta.index.intersection(px.columns)
    share_dates = dates[dates >= episodes.start.min() - pd.Timedelta(days=35)]
    shares, factor = share_history(codes, share_dates)
    lagged_shares = shares.shift(2)
    lagged_factor = factor.shift(2)
    comparable = (lagged_factor.gt(0) & lagged_factor.shift(5).gt(0)
                  & np.isclose(lagged_factor, lagged_factor.shift(5), rtol=1e-8, atol=0))
    share_move = (lagged_shares / lagged_shares.shift(5) - 1).where(
        comparable & lagged_shares.gt(0) & lagged_shares.shift(5).gt(0))
    weeks = dates.to_series().groupby(dates.to_period('W')).last()
    details, coverage = [], []
    for episode in episodes.itertuples():
        month = episode.entry.to_period('M')
        checks = weeks[weeks.ge(episode.start) & weeks.dt.to_period('M').eq(month)]
        for day in checks:
            i = dates.get_loc(day)
            current = px.iloc[i][codes]
            previous = px.iloc[i-5][codes]
            older = px.iloc[i-10][codes]
            recent = current / previous - 1
            prior = previous / older - 1
            market = px[BENCHMARK].iloc[i] / px[BENCHMARK].iloc[i-5] - 1
            listed = meta.loc[codes, 'listed'].le(day) & (
                meta.loc[codes, 'delisted'].isna() | meta.loc[codes, 'delisted'].gt(day))
            complete = px[codes].iloc[i-10:i+1].gt(0).all()
            liquid = liquidity.loc[day, codes].ge(5000)
            eligible = meta.loc[codes[listed & complete & liquid]].copy()
            eligible['amount20'] = liquidity.loc[day, eligible.index]
            eligible = (eligible.rename_axis('code').reset_index()
                        .sort_values(['amount20', 'code'], ascending=[False, True])
                        .drop_duplicates('canonical_index').set_index('code'))
            leaders = eligible.index[(recent.loc[eligible.index] > max(0, market))]
            coverage.append(dict(kind=episode.kind, month=str(month), day=day,
                                 catalog=len(meta), quoted=len(codes), listed=int(listed.sum()),
                                 complete=int((listed & complete).sum()), liquid_before_dedup=int((listed & complete & liquid).sum()),
                                 indices=len(eligible), leaders=len(leaders),
                                 categories=eligible.category_proxy.nunique(),
                                 market_prior5=market))
            rows = pd.DataFrame(dict(code=leaders, index=eligible.loc[leaders, 'canonical_index'].to_numpy(),
                                     category=eligible.loc[leaders, 'category_proxy'].to_numpy(),
                                     prior5=prior.loc[leaders].to_numpy(), recent5=recent.loc[leaders].to_numpy(),
                                     share_change=share_move.loc[day, leaders].to_numpy()))
            rows = rows.assign(kind=episode.kind, month=str(month), day=day, market_prior5=market,
                               state=np.where(rows.prior5.gt(0), 'continuation', 'rebound'))
            for h in HORIZONS:
                if i + h + 1 >= len(dates):
                    continue
                marks = px.iloc[i+1:i+h+2][leaders]
                gross = (marks.iloc[-1] / marks.iloc[0] - 1).where(marks.gt(0).all())
                idx = px[BENCHMARK].iloc[i+1:i+h+2]
                rows[f'return{h}'] = gross.to_numpy()
                rows[f'market{h}'] = idx.iloc[-1] / idx.iloc[0] - 1
                rows[f'inside{h}'] = dates[i+h+1].to_period('M') == month
            details.append(rows)
    return pd.concat(details, ignore_index=True), pd.DataFrame(coverage)


def uncertainty(monthly):
    years = [g.to_numpy() for _, g in monthly.groupby(monthly.index.str[:4])]
    if len(years) < 4:
        return np.nan, np.nan
    sums = np.array([group.sum() for group in years])
    counts = np.array([len(group) for group in years])
    indices = np.random.default_rng(7007).integers(len(years), size=(6000, len(years)))
    return np.quantile(sums[indices].sum(axis=1) / counts[indices].sum(axis=1), [.025, .975])


def paired(data, h, grouping, left, right):
    gross = f'return{h}'
    key = ['month', 'day']
    selected = data.dropna(subset=[gross, grouping])
    means = selected.groupby(key + [grouping])[gross].mean().unstack()
    means = means.reindex(columns=[left, right]).dropna()
    if means.empty:
        return {}
    mkt = selected.groupby(key)[f'market{h}'].first().reindex(means.index)
    monthly = means.groupby('month').mean()
    spread = monthly[left] - monthly[right]
    low, high = uncertainty(spread)
    paired_rows = selected.set_index(key).loc[lambda df: df.index.isin(means.index)]
    result = dict(weeks=len(means), months=len(monthly), left_mean=monthly[left].mean(),
                  right_mean=monthly[right].mean(), left_positive_months=monthly[left].gt(0).sum(),
                  right_positive_months=monthly[right].gt(0).sum(),
                  difference=spread.mean(), positive_spread_months=spread.gt(0).sum(), low=low, high=high,
                  market=mkt.groupby('month').mean().mean(), market_down_checks=mkt.lt(0).sum(),
                  left_when_market_down=means.loc[mkt.lt(0), left].groupby('month').mean().mean(),
                  right_when_market_down=means.loc[mkt.lt(0), right].groupby('month').mean().mean())
    for name, side in [('left', left), ('right', right)]:
        g = paired_rows.loc[paired_rows[grouping].eq(side)]
        result.update({f'{name}_observations': len(g), f'{name}_etfs': g.code.nunique(),
                       f'{name}_indices': g['index'].nunique()})
    return result


def summarize(rows):
    main = rows[rows.kind.eq('monthly_cash')]
    samples = {
        'monthly_cash': main,
        'monthly_cash_without_2026_06': main[main.month.ne('2026-06')],
        'monthly_cash_pre_2026': main[main.month.lt('2026')],
        'monthly_cash_since_2026_06': main[main.month.ge('2026-06')],
        'monthly_cash_prior_market_down': main[main.market_prior5.lt(0)],
        'monthly_cash_prior_market_nondown': main[main.market_prior5.ge(0)],
        'older_proxy': rows[rows.kind.eq('older_proxy')],
        'after_gold_exit': rows[rows.kind.eq('after_gold_exit')],
    }
    results = []
    for sample, data in samples.items():
        for h in HORIZONS:
            for inside in (True, False):
                subset = data[data[f'inside{h}'].eq(True)] if inside else data
                values = paired(subset, h, 'state', 'continuation', 'rebound')
                results.append(dict(sample=sample, days=h, same_month=inside, test='price', **values))
                continued = subset[subset.state.eq('continuation')].dropna(subset=['share_change'])
                continued = continued.assign(flow=continued.share_change.gt(0))
                values = paired(continued, h, 'flow', True, False)
                results.append(dict(sample=sample, days=h, same_month=inside, test='lagged_shares', **values))
    return pd.DataFrame(results)


def main():
    _, _, meta, _, quotes, dates = history()
    episodes = periods(dates)
    rows, coverage = observe(meta, quotes, dates, episodes)
    assert rows.day.max() <= END and not rows.duplicated(['kind', 'day', 'index']).any()
    assert rows.recent5.gt(0).all() and rows.recent5.gt(rows.market_prior5).all()
    assert rows.loc[rows.return10.notna(), 'day'].max() < END
    OUT.mkdir(parents=True, exist_ok=True)
    write(episodes, '空档日期.csv')
    write(coverage, '逐周样本覆盖.csv')
    write(rows, '指数逐周观察.csv')
    write(summarize(rows), '同日配对结果.csv')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
