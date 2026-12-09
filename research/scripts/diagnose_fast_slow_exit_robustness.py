"""Attribute paired exit-overlay wealth, using already independently executed accounts."""
import numpy as np
import pandas as pd
from research_fast_slow_A import OUT, BASE, EXIT, LIVE, FULL


def main():
    nav = pd.read_parquet(OUT / 'nav.parquet')
    nav = nav[nav.pool.isin([LIVE, FULL]) & nav.rule.isin([BASE, EXIT]) &
              nav.account.eq('共同2020起连续') & nav.fee_case.eq('标准费用')]
    years, uncertainty = [], []
    rng = np.random.default_rng(20261128)
    for (pool, capital), group in nav.groupby(['pool', 'capital']):
        values = group.pivot(index='date', columns='rule', values='value').sort_index()
        relative = np.log(values[EXIT] / values[BASE])
        daily = relative.diff()
        daily.iloc[0] = relative.iloc[0]
        yearly = daily.groupby(daily.index.year).sum()
        old = yearly.loc[:2025]
        assert np.isclose(yearly.sum(), relative.iloc[-1])
        for year, effect in yearly.items():
            years.append(dict(pool=pool, capital=capital, year=year,
                              relative_growth=np.expm1(effect),
                              old_relative_growth_without_year=np.expm1(old.drop(year, errors='ignore').sum()) if year <= 2025 else np.nan))
        months = daily[daily.index.year <= 2025].resample('ME').sum().to_numpy()
        for length in (3, 6, 12):
            starts = rng.integers(len(months), size=(4999, int(np.ceil(len(months)/length))))
            index = ((starts[..., None] + np.arange(length)) % len(months)).reshape(4999, -1)[:, :len(months)]
            lower, upper = np.quantile(np.expm1(12 * months[index].mean(axis=1)), [.025, .975])
            uncertainty.append(dict(pool=pool, capital=capital, block_months=length,
                                    estimate=np.expm1(12 * months.mean()), lower=lower, upper=upper))
    pd.DataFrame(years).to_csv(OUT/'exit_year_wealth_attribution.csv', index=False)
    pd.DataFrame(uncertainty).to_csv(OUT/'exit_paired_block_intervals.csv', index=False)


if __name__ == '__main__':
    main()
