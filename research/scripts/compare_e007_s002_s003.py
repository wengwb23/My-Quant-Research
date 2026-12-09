"""Compare the current S002, original S003 and frozen E007 research ledgers."""
from functools import partial
from pathlib import Path
import sys

import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from etf_dividend_backtest import dividend_backtest_inputs
from etf_review_candidate import candidate_target
from research_current_gold_defense import ensure, plt
from research_s003_dividend_diversification import load_data, performance_files
from track_s002_equal_gold_shadow import gold_schedule, weights

RESULTS = ROOT / 'research/results'
OUT = RESULTS / 'research_e007_s002_s003_comparison'
E007 = RESULTS / 'research_s002_equal_gold_shadow_results'
S003 = RESULTS / 'research_s003_weak_style_mechanism_results'
LABELS = {'base': 'S002', 'shadow': 'E007', 's003': 'S003'}
WINDOWS = {'2020起': 'long', '近5年': '5y', '近3年': '3y',
           '近1年': '1y', '2026六月起': 'june'}


def main():
    OUT.mkdir(exist_ok=True)
    _, base, gold, calendar, latest = load_data()
    panel, original = dividend_backtest_inputs(ROOT, base, latest)
    dates = pd.DatetimeIndex(panel.date.unique()).sort_values()
    calendar = calendar.union(dates).sort_values()
    series = {code: frame.set_index('date').sort_index()
              for code, frame in panel[panel.ts_code.isin(gold.index)].groupby('ts_code')}
    windows = pd.read_csv(E007 / '区间与压力账户.csv')
    annual = pd.read_csv(E007 / '逐年独立账户.csv', dtype={'window': str})
    red = pd.read_csv(S003 / '双本金账户与滑点.csv')
    end = str(latest.date())
    windows = windows[windows.strategy.isin(('base', 'shadow')) & windows.end.eq(end) & windows.bps.isin([0, 15])]
    annual = annual[annual.strategy.isin(('base', 'shadow')) & annual.bps.eq(0)]
    red = red[red.strategy.eq('s003') & red.end.eq(end) & red.bps.isin([0, 15])].copy()
    red['window'] = red.window.map(WINDOWS)
    assert len(windows) == 28 and len(red) == 14 and len(annual) == 28
    rows = pd.concat([windows, red, annual], ignore_index=True).to_dict('records')

    cache, signals = {}, {}

    def target(raw, prices, catalog, *, rule):
        key = (raw['signal_date'], rule)
        if key not in cache:
            if rule == 's003':
                cache[key] = original(raw, prices, catalog)
            else:
                current = candidate_target(raw, prices, catalog)
                cache[key] = weights(current) if rule == 'shadow' else current
        return cache[key]

    requests = [('3m', latest - pd.DateOffset(months=3), latest, ('base', 'shadow', 's003'))]
    requests += [(str(year), pd.Timestamp(year, 1, 1),
                  dates.asof(min(latest, pd.Timestamp(year, 12, 31))), ('s003',))
                 for year in range(2020, latest.year + 1)]
    for window, start, stop, rules in requests:
        for rule in rules:
            for capital in (10000, 100000):
                path = OUT / 'ledgers' / f'{window}_{rule}_{capital}'
                add = gold_schedule(series, calendar, stop, start, None, []) if rule == 'shadow' else None
                stats = ensure(panel, stop, gold=gold, calendar=calendar, capital=capital,
                               start=start, signals=signals, research_output=path,
                               target_transform=partial(target, rule=rule), additional_plans=add)
                row, _ = performance_files(window, start, capital, rule, 1, stats, path)
                rows.append(dict(row, bps=0, source=str(path.relative_to(ROOT))))
        print(window, flush=True)

    results = pd.DataFrame(rows)
    results['strategy'] = results.strategy.map(LABELS)
    for _, group in results.groupby(['window', 'capital', 'bps']):
        assert len(group) == 3
        assert group[['requested_start', 'start', 'end', 'observations']].nunique().eq(1).all()
    results.to_csv(OUT / '统一账户指标.csv', index=False, encoding='utf-8-sig')

    monthly = []
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), layout='constrained')
    for i, capital in enumerate((10000, 100000)):
        for label, color in zip(LABELS.values(), ('#0072B2', '#D55E00', '#009E73'), strict=True):
            for window in ('long', 'june'):
                row = results.query('window==@window and strategy==@label and capital==@capital and bps==0').iloc[0]
                nav = pd.read_parquet(ROOT / row.source / 'daily_nav.parquet').set_index('date').value
                if window == 'long':
                    axes[0, i].plot(nav, label=label, color=color)
                    axes[1, i].plot(100*(nav/nav.cummax().clip(lower=capital)-1), color=color)
                else:
                    axes[2, i].plot(nav, color=color)
                    monthly.extend(dict(capital=capital, strategy=label, month=str(m), balance=v)
                                   for m,v in nav.groupby(nav.index.to_period('M')).last().items())
        axes[0, i].set_title(f'CNY {capital:,} initial capital')
        axes[0, i].legend(frameon=False)
        for ax, text in zip(axes[:, i], ('NAV since 2020 (CNY)', 'Drawdown since 2020 (%)',
                                        'NAV since June 2026 (CNY)'), strict=True):
            ax.set_ylabel(text)
            ax.grid(alpha=.15)
    fig.savefig(OUT / '净值与回撤.png', dpi=145)
    plt.close(fig)
    pd.DataFrame(monthly).to_csv(OUT / '六月起逐月余额.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
