"""Paired month-block sensitivity and attribution for low-breadth variants."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / 'research/results'
OUT = ROOT / 'research_low_breadth_renewal_exclusion_results'
RULES = {'S002': '基线', 'S002-A': '双窗A行业', 'S002-N': '只买新入选',
         'S002-W': '周度双弱退出', 'S002-NW': '首次加周退'}


def log_growth(folder, capital):
    values = {}
    for key, name in RULES.items():
        nav = pd.read_parquet(folder / 'accounts' / name /
                              f'2020连续_{capital}_1' / 'daily_nav.parquet').set_index('date').value
        month_end = nav.groupby(nav.index.to_period('M')).last()
        values[key] = np.log(month_end / month_end.shift(fill_value=capital))
    table = pd.DataFrame(values)
    if table.isna().any().any():
        raise ValueError('Monthly NAV coverage differs between rules')
    return table


def intervals(values, rng):
    count = len(values)
    for size in (3, 6, 12):
        starts = rng.integers(count, size=(5000, (count + size - 1) // size))
        blocks = (starts[:, :, None] + np.arange(size)) % count
        indices = blocks.reshape(5000, -1)[:, :count]
        annual = np.expm1(values[indices].mean(axis=1) * 12)
        yield size, *np.quantile(annual, (0.025, 0.975))


def main():
    rng = np.random.default_rng(20261129)
    rows, sources, calendar = [], [], []
    for case, folder in (('完整样本', ROOT / 'research_low_breadth_renewal_results'),
                         ('关闭2026年6–7月行业仓', OUT)):
        for capital in (10000, 100000):
            monthly = log_growth(folder, capital)
            a, n, w, nw = [monthly[key] for key in ('S002-A', 'S002-N', 'S002-W', 'S002-NW')]
            components = {
                '增加低广度仓位': a - monthly['S002'],
                '不续持': ((n-a) + (nw-w)) / 2,
                '周度退出': ((w-a) + (nw-n)) / 2,
            }
            assert np.allclose(sum(components.values()), nw-monthly['S002'])
            sources.extend(dict(case=case, capital=capital, component=key,
                                log_wealth=value.sum(), relative_wealth=np.expm1(value.sum()))
                           for key, value in components.items())
            series = {key: monthly[key]-monthly['S002'] for key in RULES if key != 'S002'}
            series.update(components)
            for key, difference in series.items():
                for size, lower, upper in intervals(difference.to_numpy(), rng):
                    rows.append(dict(case=case, capital=capital, rule=key, months=len(difference),
                                     block_months=size, annual_relative=np.expm1(difference.mean()*12),
                                     lower=lower, upper=upper))
            relative = monthly.subtract(monthly['S002'], axis='index')
            calendar.append(relative.assign(case=case, capital=capital))
    pd.DataFrame(rows).to_csv(OUT / '成对月份区块区间.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(sources).to_csv(OUT / '收益机制归因.csv', index=False, encoding='utf-8-sig')
    pd.concat(calendar).rename_axis('month').to_csv(OUT / '逐月相对财富.csv', encoding='utf-8-sig')


if __name__ == '__main__':
    main()
