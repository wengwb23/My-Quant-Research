"""Count market episodes before examining E007 cash-period theme outcomes."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from diagnose_e007_cash_opportunities import BENCHMARK, OUT, history, periods, share_history, write


def observations(meta, quotes, dates):
    px = quotes.pivot(index='date', columns='ts_code', values='adj_close').reindex(dates)
    prev5 = px / px.shift(5) - 1
    amount = quotes.pivot(index='date', columns='ts_code', values='amount').reindex(dates)
    amount = amount.where(amount.gt(0)).rolling(20).mean()
    codes = meta.index.intersection(px.columns)
    episodes = periods(dates)
    share_dates = dates[dates >= episodes.start.min() - pd.Timedelta(days=35)]
    shares, factors = share_history(codes, share_dates)
    flow = {}
    for lag in (1, 2, 3):
        s, f = shares.shift(lag), factors.shift(lag)
        ok = s.gt(0) & s.shift(5).gt(0) & f.gt(0) & f.shift(5).gt(0)
        flow[lag] = (s / s.shift(5) - 1).where(ok & np.isclose(f, f.shift(5), rtol=1e-8, atol=0))
    weekly = dates.to_series().groupby(dates.to_period('W')).last()
    coverage, rows = [], []
    for e in episodes.itertuples():
        month = e.entry.to_period('M')
        for day in weekly[weekly.ge(e.start) & weekly.dt.to_period('M').eq(month)]:
            i = dates.get_loc(day)
            now, prior = prev5.at[day, BENCHMARK], prev5.iloc[i-5][BENCHMARK]
            keep = (meta.loc[codes, 'listed'].le(day)
                    & (meta.loc[codes, 'delisted'].isna() | meta.loc[codes, 'delisted'].gt(day))
                    & amount.loc[day, codes].ge(5000) & px[codes].iloc[i-5:i+1].gt(0).all())
            group = meta.loc[codes[keep], ['category_proxy', 'canonical_index']].rename_axis('code').reset_index()
            group['amount'] = amount.loc[day, group.code].to_numpy()
            group = group.sort_values(['amount', 'code'], ascending=[False, True]).drop_duplicates('canonical_index')
            coverage.append(dict(kind=e.kind, month=str(month), day=day, session=i, indices=len(group),
                                 market_prior5=prior, market_recent5=now,
                                 rebound_faded=prior>0 and now<=0))
            for category, peers in group.groupby('category_proxy'):
                if len(peers) < 2:
                    continue
                selected = peers.code.tolist()
                recent = prev5.loc[day, selected]
                row = dict(kind=e.kind, month=str(month), day=day, session=i, theme=category,
                           indices=len(selected), members='|'.join(selected),
                           rebound_faded=prior>0 and now<=0, theme5=recent.median())
                for lag, grid in flow.items():
                    change = grid.loc[day, selected]
                    row[f'known{lag}'] = change.notna().sum()
                    row[f'positive{lag}'] = change.gt(0).sum()
                    row[f'breadth{lag}'] = change.gt(0).sum() / change.notna().sum() if change.notna().any() else np.nan
                for h in (5, 10):
                    for delay in (1, 2):
                        stop = i + delay + h
                        if stop >= len(dates) or dates[stop].to_period('M') != month:
                            continue
                        mark = px.iloc[i+delay:stop+1][selected]
                        # Keep the frozen theme membership intact when an outcome is unavailable.
                        if mark.gt(0).all().all():
                            row[f'gross{delay}_{h}'] = (mark.iloc[-1] / mark.iloc[0] - 1).mean()
                rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(coverage)


def episodes_and_counts(rows, weeks):
    counts, events = [], []
    for kind, data in rows.groupby('kind'):
        for sample, q in [('all', data), ('ex_june', data[data.month.ne('2026-06')])]:
            w = weeks[weeks.kind.eq(kind)]
            if sample == 'ex_june':
                w = w[w.month.ne('2026-06')]
            # Show each filter as a waterfall. Missing share observations are counted separately.
            a = q[q.rebound_faded]
            b = a[a.theme5.gt(0)]
            for stage, selected in [('same_theme', q), ('market', a), ('price', b), *[
                (f'{tag}_{lag}', stage_rows)
                for lag in (1, 2, 3)
                for tag, stage_rows in [('share_observable', b[b[f'known{lag}'].ge(2)]),
                                        ('shares', b[b[f'positive{lag}'].ge(2)])]
            ]]:
                selected = selected.sort_values(['session', 'theme']).copy()
                selected['event'] = selected.session.diff().gt(10).cumsum()
                first = selected.drop_duplicates('event')
                per_year = first.day.dt.year.value_counts().sort_index()
                record = dict(kind=kind, sample=sample, stage=stage, weeks_available=len(w),
                              market_weeks=int(w.rebound_faded.sum()), theme_weeks=len(selected),
                              signal_weeks=selected.day.nunique(), episodes=len(first),
                              years='; '.join(f'{y}={n}' for y,n in per_year.items()))
                if stage in ('price', 'shares_1', 'shares_2', 'shares_3'):
                    onsets = selected[selected.session.eq(selected.groupby('event').session.transform('min'))]
                    events.append(onsets.assign(sample=sample, stage=stage))
                    for start in (1, 2):
                        for h in (5, 10):
                            key = f'gross{start}_{h}'
                            returns = onsets.groupby('event')[key].mean()
                            returns = returns.where(onsets.groupby('event')[key].count().eq(
                                onsets.groupby('event').size())).dropna()
                            record[f'n{start}_{h}'] = len(returns)
                            record[key] = returns.mean()
                            # Analytical hurdle examples only; no execution or notional ETF selection.
                            for cost in (20, 30):
                                record[f'above{cost}bp_{start}_{h}'] = (returns > cost / 10000).sum()
                counts.append(record)
    return pd.DataFrame(counts), pd.concat(events, ignore_index=True)


def main():
    _, _, meta, _, quotes, dates = history()
    rows, weeks = observations(meta, quotes, dates)
    counts, events = episodes_and_counts(rows, weeks)
    assert not rows.duplicated(['kind', 'day', 'theme']).any()
    assert events.loc[events.stage.eq('shares_2'), 'positive2'].ge(2).all()
    assert events.loc[events.stage.eq('shares_2'), 'theme5'].gt(0).all()
    write(rows, '反弹退潮逐主题.csv')
    write(weeks, '反弹退潮逐周覆盖.csv')
    write(counts, '反弹退潮事件漏斗.csv')
    write(events, '反弹退潮事件首周.csv')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
