"""Check timing, matched slots and paired wealth for weekly phase signals."""
from pathlib import Path

import numpy as np
import pandas as pd

from audit_low_breadth_renewal_value import intervals

OUT = Path(__file__).resolve().parents[2] / 'research/results/research_low_breadth_weekly_phase_results'
BASE, MONTH, FIRST, WEEK, MATCH = '基线', '先弱后强', '月初首周', '周频先弱后强', '周频同席快强'


def main():
    m = pd.read_csv(OUT / '账户指标.csv')
    assert len(m) == 170
    assert m.groupby(['rule', 'window', 'multiplier']).capital.nunique().eq(2).all()
    decisions = pd.read_csv(OUT / '周度执行计划.csv', parse_dates=['signal','due']).fillna({'codes': ''})
    assert decisions.due.gt(decisions.signal).all()
    assert decisions.due.dt.to_period('M').equals(decisions.signal.dt.to_period('M'))
    assert decisions.due.dt.to_period('W').ne(decisions.signal.dt.to_period('W')).all()
    picks = decisions.pivot(index='signal', columns='rule', values='codes')
    assert picks[WEEK].str.split().str.len().equals(picks[MATCH].str.split().str.len())
    print(f'周内重算节点 {picks[WEEK].notna().sum()}，先弱后强接受 {picks[WEEK].fillna("").ne("").sum()} 次，'
          f'与同席位规则选仓不同 {picks[WEEK].ne(picks[MATCH]).sum()} 次')
    rng = np.random.default_rng(20261129)
    records = []
    contrasts = [(FIRST, MONTH), (WEEK, FIRST), (WEEK, MATCH), (WEEK, BASE)]
    for label in ('2020连续', '2020连续关闭事件'):
        for capital in (10000, 100000):
            monthly = {}
            for name in (BASE, MONTH, FIRST, WEEK, MATCH):
                folder = OUT / 'accounts' / name / f'{label}_{capital}_1'
                nav = pd.read_parquet(folder / 'daily_nav.parquet').set_index('date').value
                end = nav.groupby(nav.index.to_period('M')).last()
                monthly[name] = np.log(end / end.shift(fill_value=capital))
            for rule, benchmark in contrasts:
                difference = monthly[rule] - monthly[benchmark]
                assert difference.notna().all()
                for block, low, high in intervals(difference.to_numpy(), rng):
                    records.append(dict(window=label, capital=capital, rule=rule, benchmark=benchmark,
                                        block_months=block, relative_wealth=np.expm1(difference.sum()),
                                        annual_relative=np.expm1(difference.mean()*12), lower=low, upper=high))
    pd.DataFrame(records).to_csv(OUT / '同月成对区块区间.csv', index=False, encoding='utf-8-sig')
    print(f'已核对 {len(m)} 组账户')


if __name__ == '__main__':
    main()
