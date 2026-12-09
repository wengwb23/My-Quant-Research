"""Audit fast/slow phase signals against matched exposure and future horizons."""
from pathlib import Path

import numpy as np
import pandas as pd

from audit_low_breadth_renewal_value import intervals

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/research_low_breadth_phase_results'
EARLY, MATURE, MATCHED = '先弱后强', '快慢都强', '同席位快强'


def account_checks():
    records = []
    rng = np.random.default_rng(20261129)
    for window in ('2020连续', '2020连续关闭事件'):
        for capital in (10000, 100000):
            growth = {}
            for rule in ('基线', EARLY, MATURE, MATCHED):
                path = OUT / 'accounts' / rule / f'{window}_{capital}_1' / 'daily_nav.parquet'
                nav = pd.read_parquet(path).set_index('date').value
                ends = nav.groupby(nav.index.to_period('M')).last()
                growth[rule] = np.log(ends / ends.shift(fill_value=capital))
            for rule, benchmark in [(EARLY, MATCHED), (EARLY, '基线'), (MATURE, '基线')]:
                difference = growth[rule] - growth[benchmark]
                assert difference.notna().all()
                for block, low, high in intervals(difference.to_numpy(), rng):
                    records.append(dict(window=window, capital=capital, rule=rule, benchmark=benchmark,
                                        block_months=block, relative_wealth=np.expm1(difference.sum()),
                                        annual_relative=np.expm1(difference.mean()*12), lower=low, upper=high))
    pd.DataFrame(records).to_csv(OUT / '成对月份区块区间.csv', index=False, encoding='utf-8-sig')


def horizon_checks():
    picks = pd.read_csv(OUT / '空仓月份行业筛选.csv', parse_dates=['signal']).fillna({'codes': ''})
    exact = picks.assign(slots=picks.codes.str.split().str.len()).pivot(index='signal', columns='rule', values='slots')
    assert exact[EARLY].equals(exact[MATCHED])
    columns = ['date', 'ts_code', 'adj_close']
    data = ROOT / 'data/etf_broad_validation'
    paths = [data / 'research_ready.parquet', data / 'coverage_expansion/research_ready.parquet']
    paths.extend(sorted((ROOT / 'data/etf_daily_updates').glob('*_prices.parquet')))
    combined = pd.concat([pd.read_parquet(path, columns=columns) for path in paths], ignore_index=True)
    combined = combined.drop_duplicates(['date', 'ts_code'], keep='last')
    codes = set(' '.join(picks.codes).split()) | {'510300.SH'}
    price = combined[combined.ts_code.isin(codes)].pivot(index='date', columns='ts_code', values='adj_close').sort_index()
    end = pd.Timestamp(pd.read_csv(OUT / '账户指标.csv').end.max())
    price = price.loc[:end]
    events = []
    for row in picks[picks.codes.ne('')].itertuples():
        first = price.index.searchsorted(row.signal, side='right')
        next_month = price.index[first].to_period('M') + 1
        endpoints = {str(days): first + days for days in (5, 10, 20)}
        endpoints['月度'] = price.index.searchsorted(next_month.start_time)
        for horizon, pos in endpoints.items():
            if pos >= len(price):
                continue
            names = row.codes.split()
            first_prices, end_prices = price.iloc[first], price.iloc[pos]
            gross = end_prices[names] / first_prices[names] - 1
            index_return = end_prices['510300.SH'] / first_prices['510300.SH'] - 1
            if gross.notna().all() and pd.notna(index_return):
                events.append(dict(rule=row.rule, signal=row.signal, first=price.index[first],
                                   last=price.index[pos], horizon=horizon, slots=len(names),
                                   basket=gross.mean(), portfolio=gross.sum()/6,
                                   index_return=index_return))
    frame = pd.DataFrame(events)
    frame.to_csv(OUT / '前瞻观察期诊断.csv', index=False, encoding='utf-8-sig')
    print(frame.groupby(['rule', 'horizon']).portfolio.agg(['size', 'mean', 'median']).round(4).to_string())


if __name__ == '__main__':
    accounts = pd.read_csv(OUT / '账户指标.csv')
    assert len(accounts) == 136
    assert accounts.groupby(['rule', 'window', 'multiplier']).capital.nunique().eq(2).all()
    account_checks()
    horizon_checks()
