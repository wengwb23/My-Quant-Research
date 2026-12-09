"""Compare entry rules at equal slot counts using paired monthly wealth."""
from pathlib import Path

import numpy as np
import pandas as pd

from audit_low_breadth_renewal_value import intervals

OUT = Path(__file__).resolve().parents[2] / 'research/results/research_low_breadth_entry_results'


def main():
    rng = np.random.default_rng(20261129)
    checks = pd.read_csv(OUT / '相关与扩散诊断.csv', parse_dates=['signal'])
    slots = checks.pivot(index='signal', columns='rule', values='slots')
    assert slots['相关去重'].equals(slots['同席位数'])
    accounts = pd.read_csv(OUT / '账户指标.csv')
    assert len(accounts) == 204
    assert accounts.groupby(['rule', 'window', 'multiplier']).capital.nunique().eq(2).all()
    pairs = [
        ('相关去重', '同席位数'), ('同席位数', '双窗A行业'),
        ('短期扩散', '双窗A行业'), ('相关去重', '基线'), ('短期扩散', '基线'),
    ]
    records = []
    for window in ('2020连续', '2020连续关闭事件'):
        for capital in (10000, 100000):
            logs = {}
            for rule in set(person for pair in pairs for person in pair):
                path = OUT / 'accounts' / rule / f'{window}_{capital}_1' / 'daily_nav.parquet'
                nav = pd.read_parquet(path).set_index('date').value
                last = nav.groupby(nav.index.to_period('M')).last()
                logs[rule] = np.log(last / last.shift(fill_value=capital))
            for variant, benchmark in pairs:
                difference = logs[variant] - logs[benchmark]
                assert difference.notna().all()
                for block, low, high in intervals(difference.to_numpy(), rng):
                    records.append(dict(window=window, capital=capital, rule=variant, baseline=benchmark,
                                        block_months=block, months=len(difference),
                                        relative_wealth=np.expm1(difference.sum()),
                                        annual_relative=np.expm1(difference.mean()*12), lower=low, upper=high))
    pd.DataFrame(records).to_csv(OUT / '入场规则成对区间.csv', index=False, encoding='utf-8-sig')
    print(f'已核对 {len(accounts)} 组账户及相同席位数对照')


if __name__ == '__main__':
    main()
