"""Compare the frozen S003 leader with a two-index sleeve on the same signals."""
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import research_current_gold_defense as research
from etf_dividend_backtest import dividend_backtest_inputs
from etf_dividend_shadow import exposure, shadow_catalog
from etf_review_candidate import candidate_target


ROOT = research.ROOT
OUT = ROOT / 'research/results/research_s003_dividend_diversification_results'
GOLD, LEADER, PAIR = '黄金防守', '红利接力', '双指数红利'


def load_data():
    daily = research.daily
    store = ROOT / 'data/etf_full_history_2010'
    gold = research.gold_universe(store)
    base = pd.concat([pd.read_parquet(daily.DATA / 'research_ready.parquet'),
                      pd.read_parquet(daily.EXPANSION / 'research_ready.parquet')], ignore_index=True)
    meta = pd.concat([pd.read_parquet(daily.DATA / 'selected_metadata.parquet'),
                      pd.read_parquet(daily.EXPANSION / 'metadata.parquet')]).set_index('ts_code')
    calendar = pd.concat([pd.read_parquet(store / 'trade_calendar.parquet'),
                          pd.read_parquet(research.OUT / '补充交易日历.parquet')])
    calendar = pd.DatetimeIndex(pd.to_datetime(
        calendar.loc[calendar.is_open.astype(int).eq(1), 'cal_date'].astype(str).unique())).sort_values()
    updates = pd.DatetimeIndex([pd.Timestamp(path.name[:8])
                                for path in sorted(daily.CACHE.glob('*_prices.parquet'))])
    updates = updates[updates > base.date.max()]
    latest = updates.max() if len(updates) else base.date.max()
    if not updates.equals(calendar[(calendar > base.date.max()) & (calendar <= latest)]):
        raise ValueError('股票补充行情有断档')
    base = daily.update(None, base, meta, updates)
    bullion = research.gold_history(store, daily.CACHE / 'gold', gold, latest, None)
    base = pd.concat([bullion[bullion.date.isin(base.date)], base], ignore_index=True)
    base = base.drop_duplicates(['date', 'ts_code'], keep='last')
    return store, base, gold, calendar, latest


def build_pair(store, base, latest):
    catalog = pd.read_parquet(store / 'catalog.parquet')
    red = shadow_catalog(catalog)
    fields = ['date', 'ts_code', 'close', 'adj_factor', 'adj_close', 'vol', 'amount']
    cache = research.daily.CACHE
    archive = [store / 'daily' / f'{code}.parquet' for code in red.index]
    updates = [*sorted((cache / 'expanded_cash').glob('*.parquet')),
               *sorted((cache / 'dividend_shadow_quotes').glob('*.parquet'))]
    history = pd.concat([pd.read_parquet(path, columns=fields) for path in archive + updates if path.is_file()],
                        ignore_index=True)
    history = history[history.ts_code.isin(red.index) & history.date.isin(base.date)]
    panel = pd.concat([history, base], ignore_index=True).drop_duplicates(['date', 'ts_code'], keep='last')
    prices, original = dividend_backtest_inputs(ROOT, panel, latest)
    dates = pd.DatetimeIndex(sorted(prices.date.unique()))
    proxies = ['510300.SH', '510500.SH']
    div_prices = prices[prices.ts_code.isin(red.index.union(proxies))]
    close = div_prices.pivot(index='date', columns='ts_code', values='adj_close').reindex(dates)
    amount = div_prices.pivot(index='date', columns='ts_code', values='amount').reindex(dates)
    listed = pd.to_datetime(red.list_date.astype('string'), errors='coerce')
    delisted = pd.to_datetime(red.delist_date.astype('string'), errors='coerce')
    audit = []
    leader_by_date = {}

    def single(target, data, gold):
        day = pd.Timestamp(target['signal_date'])
        if day not in leader_by_date:
            leader_by_date[day] = original(target, data, gold)
        return leader_by_date[day]

    pair_by_date = {}

    def paired(target, data, gold):
        day = pd.Timestamp(target['signal_date'])
        if day in pair_by_date:
            return pair_by_date[day]
        lead = single(target, data, gold)
        if day < pd.Timestamp('2020-01-01') or target['breadth'] >= .7 or lead['branch'] == 'gold':
            return lead
        active = listed.le(day) & (delisted.isna() | delisted.gt(day))
        data_today = close.loc[:day].tail(253)
        complete = data_today.tail(61).gt(0).sum().eq(61).reindex(red.index, fill_value=False)
        amt20 = amount.loc[:day].tail(20).mean().reindex(red.index)
        liquid = amt20.ge(5000)
        pool = red.loc[active & complete & liquid, ['benchmark_key']].assign(amount20=amt20)
        reps = pool.sort_index().sort_values('amount20', ascending=False, kind='stable').drop_duplicates('benchmark_key')
        row = dict(signal=day, listed=int(active.sum()), missing_61=int((active & ~complete).sum()),
                   low_liquidity=int((active & complete & ~liquid).sum()), eligible=len(pool),
                   indexes=len(reps), codes='|'.join(reps.index), leader=None, second=None,
                   leader_index=None, second_index=None, correlation_60=np.nan, status='未触发')
        result = lead
        if lead['branch'] == 'dividend_research':
            top = lead['targets'][0]
            first = top['code']
            index = red.at[first, 'benchmark_key']
            alternatives = reps[reps.benchmark_key.ne(index)]
            row.update(leader=first, leader_index=index, status='缺少第二指数')
            if not alternatives.empty:
                second = alternatives.index[0]
                beta = exposure(data_today, second)
                row.update(second=second, second_index=red.at[second, 'benchmark_key'],
                           status='回归历史不足，沿用龙头')
                if top['weekly_exit_ready'] and beta['weekly_exit_ready']:
                    corr = data_today[[first, second]].tail(61).pct_change(fill_method=None).corr().iloc[0, 1]
                    row.update(status='双指数', correlation_60=corr)
                    result = {**lead, 'targets': [{**top, 'target_weight': .5},
                                                  {**beta, 'code': second, 'target_weight': .5}]}
        audit.append(row)
        pair_by_date[day] = result
        return result

    catalog_summary = dict(catalog=catalog.ts_code.nunique(), dividend_codes=len(red),
                           dividend_indexes=red.benchmark_key.nunique(), archived=sum(p.is_file() for p in archive),
                           unknown_listing=listed.isna().sum())
    return prices, single, paired, audit, catalog_summary


def performance_files(window, start, capital, label, fee_multiplier, stats, folder):
    nav = pd.read_parquet(folder / 'daily_nav.parquet').set_index('date')
    trades = pd.read_parquet(folder / 'trades.parquet')
    holdings = pd.read_parquet(folder / 'holdings.parquet')
    values = np.r_[capital, nav.value.to_numpy()]
    peak = np.maximum.accumulate(values)
    low = int(np.argmin(values / peak))
    high = int(np.flatnonzero(values[:low + 1] == peak[low])[-1])
    healed = np.flatnonzero(values[low + 1:] >= peak[low])
    date = lambda index: str(nav.index[max(index - 1, 0)].date())
    dd = dict(peak_date=date(high) if low else None, trough_date=date(low) if low else None,
              recovery_date=date(low + 1 + healed[0]) if low and len(healed) else None, peak_to_trough=low-high)
    if not trades.empty:
        active_trade_days = trades.date.nunique()
        reload_days = active_trade_days - 1
    else:
        active_trade_days = reload_days = 0
    report = dict(window=window, requested_start=str(start.date()),
                  first_selected_signal=None if holdings.empty else holdings.signal.min(),
                  first_trade=None if trades.empty else trades.date.min(), strategy=label, capital=capital,
                  fee_multiplier=fee_multiplier, actual_trade_days=active_trade_days,
                  rebalance_excluding_first_trade=reload_days, planned_frequency='月初配置、周度检查',
                  avg_cash_weight=(nav.cash / nav.value).mean(), **dd,
                  **{key: value for key, value in stats.items() if key not in ('fingerprint', 'requested_start')})
    return report, nav


def main():
    OUT.mkdir(exist_ok=True)
    store, base, gold, calendar, latest = load_data()
    prices, single, paired, audit, coverage = build_pair(store, base, latest)
    windows = {'2020起': pd.Timestamp('2020-01-01'),
               **{f'近{years}年': latest-pd.DateOffset(years=years) for years in (5, 3, 1)},
               '2026六月起': pd.Timestamp('2026-06-01')}
    signals = {}
    results, continuous, june = [], {}, {}
    for window, start in windows.items():
        for multiplier in ((1, 2) if window in ('2020起', '2026六月起') else (1,)):
            for label, transform in ((GOLD, candidate_target), (LEADER, single), (PAIR, paired)):
                for capital in (10000, 100000):
                    folder = OUT / f'{window}_{multiplier}_{label}_{capital}'
                    stats = research.ensure(prices, latest, gold=gold, calendar=calendar, capital=capital,
                                            start=start, signals=signals, target_transform=transform,
                                            research_output=folder, commission_multiplier=multiplier)
                    row, nav = performance_files(window, start, capital, label, multiplier, stats, folder)
                    results.append(row)
                    if multiplier == 1 and window == '2020起':
                        continuous[capital, label] = nav.value
                    if multiplier == 1 and window == '2026六月起':
                        june[capital, label] = nav.value
                    print(window, multiplier, label, capital, f"{stats['net_return']:+.2%}", flush=True)
    pd.DataFrame(results).to_csv(OUT / '账户指标.csv', index=False, encoding='utf-8-sig')
    audit_path = OUT / '现金月红利池覆盖.csv'
    if audit:
        audited = pd.DataFrame(audit)
        if audit_path.is_file():
            audited = pd.concat([pd.read_csv(audit_path, parse_dates=['signal']), audited])
        audited.drop_duplicates('signal', keep='last').sort_values('signal').to_csv(
            audit_path, index=False, encoding='utf-8-sig')
    coverage.update(stock_gold_base=base.ts_code.nunique(), panel_codes=prices.ts_code.nunique(),
                    latest=latest.date(), common_days=base.date.nunique())
    pd.DataFrame([coverage]).to_csv(OUT / '目录覆盖.csv', index=False, encoding='utf-8-sig')
    annual, june_balance = [], []
    fig, axes = research.plt.subplots(3, 2, figsize=(13, 10), layout='constrained')
    colors = {GOLD: '#a77b26', LEADER: '#267151', PAIR: '#315891'}
    english = {GOLD: 'Gold Defense', LEADER: 'Dividend Relay', PAIR: 'Two Dividend Indexes'}
    for col, capital in enumerate((10000, 100000)):
        months = {}
        for label in (GOLD, LEADER, PAIR):
            nav = continuous[capital, label]
            month_end = nav.groupby(nav.index.to_period('M')).last()
            months[label] = month_end / month_end.shift(fill_value=capital) - 1
            year_end = nav.groupby(nav.index.to_period('Y')).last()
            year_returns = year_end / year_end.shift(fill_value=capital) - 1
            annual.extend(dict(period=str(period), strategy=label, capital=capital, net_return=value)
                          for period, value in year_returns.items())
            recent = june[capital, label]
            june_balance.extend(dict(period=str(period), strategy=label, capital=capital, value=value)
                                for period, value in recent.groupby(recent.index.to_period('M')).last().items())
            drawdown = (nav / nav.cummax().clip(lower=capital) - 1) * 100
            for axis, series in zip(axes[:, col], (nav, drawdown, june[capital, label]), strict=True):
                axis.plot(series, color=colors[label], lw=1.4, label=english[label])
                axis.grid(alpha=.2)
        comparison = pd.DataFrame(months)
        comparison['leader_vs_gold_log'] = np.log1p(comparison[LEADER]) - np.log1p(comparison[GOLD])
        comparison['pair_vs_leader_log'] = np.log1p(comparison[PAIR]) - np.log1p(comparison[LEADER])
        comparison.to_csv(OUT / f'逐月增量_{capital}.csv', encoding='utf-8-sig')
        axes[0, col].set_title(f'CNY {capital:,} | From 2020')
        axes[1, col].set_title('Drawdown (%)')
        axes[2, col].set_title('Cash start | June 2026')
        axes[0, col].legend(frameon=False, fontsize=8)
    pd.DataFrame(annual).to_csv(OUT / '连续账户逐年.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(june_balance).to_csv(OUT / '2026六月起月末资金.csv', index=False, encoding='utf-8-sig')
    fig.savefig(OUT / '净值与回撤.png', dpi=140)
    research.plt.close(fig)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
