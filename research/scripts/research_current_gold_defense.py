"""Compare fixed gold defense rules using the latest daily-review inputs."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import project_paths

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import etf_daily_review as daily
from etf_personal_backtest import ensure
from etf_review_candidate import gold_history, gold_signal, gold_universe

OUT = ROOT / 'research/results/research_current_gold_defense_results'
CAPITALS = (10000, 100000)


def diversified_entry(leaders, target, prices, signal):
    """Use only returns observed by the signal-date close."""
    codes = [row['code'] for row in target['research_representatives']]
    last = prices.loc[prices.date.le(signal), 'date'].drop_duplicates().sort_values().tail(21)
    quotes = prices.loc[prices.date.isin(last) & prices.ts_code.isin(codes)]
    close = quotes.pivot(index='date', columns='ts_code', values='adj_close').reindex(last)
    returns = close.pct_change(fill_method=None).tail(20)
    corr = returns.corr(min_periods=20)
    diversified = []
    for row in leaders:
        if all(pd.notna(corr.at[row['code'], pick['code']]) and corr.at[row['code'], pick['code']] < .50
               for pick in diversified):
            diversified.append(row)
        if len(diversified) == 3:
            break
    recent, earlier = close.iloc[-1]/close.iloc[-6]-1, close.iloc[-6]/close.iloc[-11]-1
    valid = recent.notna() & earlier.notna()
    recent_breadth = recent[valid].gt(0).mean()
    earlier_breadth = earlier[valid].gt(0).mean()
    return diversified, recent_breadth, earlier_breadth


def phase_entry(target, prices, signal):
    rows = {row['code']: row for row in target['research_representatives']}
    if not rows:
        return []
    proxies = ['510300.SH', '510500.SH']
    days = prices.loc[prices.date.le(signal), 'date'].drop_duplicates().sort_values().tail(21)
    filtered = prices.loc[prices.date.isin(days) & prices.ts_code.isin([*rows, *proxies])]
    close = filtered.pivot(index='date', columns='ts_code', values='adj_close').reindex(days)
    log_returns = np.log(close.where(close.gt(0))).diff().iloc[1:]
    market = log_returns[proxies[0]]
    size = log_returns[proxies[1]] - market
    ranked = []
    for code, row in rows.items():
        if code not in close or not close.at[signal, code] > close.iloc[0][code] > 0:
            continue
        residual = log_returns[code] - row['beta_market'] * market - row['beta_size'] * size
        if len(residual) != 20 or not residual.notna().all():
            continue
        slow = residual.iloc[:15].sum()
        fast = residual.iloc[15:].sum()
        if fast > 0:
            ranked.append(dict(row, slow15=slow, fast5=fast))
    return sorted(ranked, key=lambda row: (-row['fast5'], row['vol20'], row['code']))


def run(industry_study=False, renewal_study=False, stress_study=False, entry_study=False, phase_study=False,
        phase_weekly=False):
    output = (OUT.parent / 'research_low_breadth_weekly_phase_results' if phase_weekly else
              OUT.parent / 'research_low_breadth_phase_results' if phase_study else
              OUT.parent / 'research_low_breadth_entry_results' if entry_study else
              OUT.parent / 'research_low_breadth_renewal_exclusion_results' if stress_study else
              OUT.parent / 'research_low_breadth_renewal_results' if renewal_study else
              OUT.parent / 'research_low_breadth_industry_now_results' if industry_study else OUT)
    output.mkdir(parents=True, exist_ok=True)
    store = ROOT / 'data/etf_full_history_2010'
    gold = gold_universe(store)
    panel = pd.read_parquet(daily.DATA / 'research_ready.parquet')
    expansion = pd.read_parquet(daily.EXPANSION / 'research_ready.parquet')
    meta = pd.concat([
        pd.read_parquet(daily.DATA / 'selected_metadata.parquet'),
        pd.read_parquet(daily.EXPANSION / 'metadata.parquet'),
    ]).set_index('ts_code')
    panel = pd.concat([panel, expansion], ignore_index=True)
    prices = sorted(daily.CACHE.glob('*_prices.parquet'))
    pending = pd.DatetimeIndex([pd.Timestamp(path.name[:8]) for path in prices])
    pending = pending[pending > panel.date.max()]
    latest = pending[-1] if len(pending) else panel.date.max()
    calendar_source = pd.read_parquet(store / 'trade_calendar.parquet')
    calendar = pd.DatetimeIndex(pd.to_datetime(calendar_source.loc[calendar_source.is_open.astype(int).eq(1), 'cal_date'].astype(str))).sort_values()
    calendar_cache = OUT / '补充交易日历.parquet'
    if calendar.max() <= latest:
        if calendar_cache.exists():
            extra = pd.read_parquet(calendar_cache)
        else:
            extra = pd.DataFrame()
        through = latest + pd.Timedelta(days=10)
        if extra.empty or pd.to_datetime(extra.cal_date.astype(str)).max() < through:
            from tushare.pro.client import DataApi
            token = os.getenv('TUSHARE_TOKEN') or (ROOT / 'token.txt').read_text(encoding='utf8').strip()
            since = calendar.max() + pd.Timedelta(days=1)
            extra = DataApi(token, timeout=30).query('trade_cal', exchange='SSE',
                     start_date=since.strftime('%Y%m%d'), end_date=through.strftime('%Y%m%d'))
            all_dates = pd.DatetimeIndex(pd.to_datetime(extra.cal_date.astype(str)))
            if not all_dates.sort_values().equals(pd.date_range(since, through)):
                raise ValueError('补充交易日历不完整')
            extra.to_parquet(calendar_cache, index=False)
        extra_days = pd.to_datetime(extra.loc[extra.is_open.astype(int).eq(1), 'cal_date'].astype(str))
        calendar = calendar.union(pd.DatetimeIndex(extra_days))
    expected = calendar[(calendar > panel.date.max()) & (calendar <= latest)]
    if not pending.equals(expected) or calendar.max() <= latest:
        raise ValueError('日历与最新缓存之间有缺口')
    panel = daily.update(None, panel, meta, pending)
    bullion = gold_history(store, daily.CACHE / 'gold', gold, latest, None)
    panel = pd.concat([bullion[bullion.date.isin(panel.date)], panel], ignore_index=True)
    panel = panel.drop_duplicates(['date', 'ts_code'], keep='last')

    starts = {'2020连续': pd.Timestamp('2020-01-01'), '2026六月起': pd.Timestamp('2026-06-01')}
    starts.update({f'近{n}年': latest - pd.DateOffset(years=n) for n in (5, 3, 1)})
    windows = [(name, start, latest) for name, start in starts.items()]
    windows.extend((str(y), pd.Timestamp(y, 1, 1), min(latest, pd.Timestamp(y, 12, 31))) for y in range(2020, latest.year + 1))
    if stress_study or entry_study or phase_study:
        windows.append(('2020至2025', starts['2020连续'], pd.Timestamp('2025-12-31')))
    signals, gold_checks = {}, {}
    records = []
    names = ('基线', '双窗A行业', '双窗价格行业') if industry_study else ('基线', '黄金半仓', '短期转强半仓', '只看20日')
    if renewal_study:
        names = ('基线', '双窗A行业', '只买新入选', '周度双弱退出', '首次加周退')
    if entry_study:
        names = ('基线', '双窗A行业', '单席位', '相关去重', '同席位数', '短期扩散')
    if phase_study:
        names = ('基线', '先弱后强', '快慢都强', '同席位快强')
    if phase_weekly:
        names = ('基线', '先弱后强', '月初首周', '周频先弱后强', '周频同席快强')
    industry_audit = {}
    entry_audit = {}
    entry_signals = {}
    phase_signals = {}
    weekly_signals = {}
    weekly_audit = {}
    for name in names:
        def transform(original, prices, catalog):
            if original['branch'] == 'persistent_strength':
                return {**original, 'branch': 'industry'}
            signal = pd.Timestamp(original['signal_date'])
            if signal not in gold_checks:
                gold_checks[signal] = gold_signal(prices, catalog, signal)
            code, r20, r60 = gold_checks[signal]
            if r20 > 0 and r60 > 0:
                weight = .5 if name == '黄金半仓' else 1.
            elif r20 > 0 and name in ('短期转强半仓', '只看20日'):
                weight = .5 if name == '短期转强半仓' else 1.
            else:
                weight = 0.
            if industry_study and not weight and name != '基线':
                eligible = [row for row in original['research_representatives']
                            if row['return20'] > 0 and (row['prior_return20'] or 0) > 0]
                use_a = name != '双窗价格行业'
                if use_a:
                    eligible = [row for row in eligible if row['persistent'] and row['adjusted20'] > 0
                                and (row['prior_adjusted20'] or 0) > 0]
                score = 'adjusted20' if use_a else 'return20'
                ranked = sorted(eligible, key=lambda row: (-row[score], row['vol20'], row['code']))
                leaders = ranked[:3]
                if phase_study:
                    if signal not in phase_signals:
                        phase_signals[signal] = phase_entry(original, prices, signal)
                    fast_ranked = phase_signals[signal]
                    early = [row for row in fast_ranked if row['slow15'] <= 0]
                    mature = [row for row in fast_ranked if row['slow15'] > 0]
                    if name in ('同席位快强', '周频同席快强'):
                        ranked, leaders = fast_ranked, fast_ranked[:min(3, len(early))]
                    else:
                        ranked = mature if name == '快慢都强' else early
                        leaders = ranked[:3]
                    eligible = ranked
                if entry_study:
                    if signal not in entry_signals:
                        entry_signals[signal] = diversified_entry(ranked, original, prices, signal)
                    spread, b_fast, b_previous = entry_signals[signal]
                    if name == '单席位':
                        leaders = ranked[:1]
                    elif name == '相关去重':
                        leaders = spread
                    elif name == '同席位数':
                        leaders = ranked[:len(spread)]
                    elif name == '短期扩散' and not b_fast > b_previous:
                        leaders = []
                    entry_audit[signal, name] = (b_fast, b_previous, len(spread), len(leaders))
                industry_audit[name, signal] = (len(eligible), ' '.join(row['code'] for row in leaders))
                # Reserve one sixth per slot. Unfilled slots stay in cash.
                targets = [dict(row, target_weight=1/6) for row in leaders]
                return {**original, 'branch': 'weak_market_industry' if targets or phase_weekly else 'cash', 'targets': targets,
                        'research_weekly_exit': name in ('周度双弱退出', '首次加周退'),
                        'research_skip_entry': exclude_episode and signal in (pd.Timestamp('2026-05-29'), pd.Timestamp('2026-06-30'))}
            targets = [{'code': code, 'name': catalog.at[code, 'name'], 'target_weight': weight}] if weight else []
            return {**original, 'branch': 'gold' if targets else 'cash', 'targets': targets}

        def schedule(target, prices, calendar, entry, latest):
            if target['branch'] != 'weak_market_industry':
                return
            month = entry.to_period('M')
            dates = calendar[(calendar >= entry) & (calendar <= latest) & (calendar.to_period('M') == month)]
            for check in dates:
                due = calendar[calendar.searchsorted(check, side='right')]
                if due > latest or due.to_period('M') != month or due.to_period('W') == check.to_period('W'):
                    continue
                leaders = []
                if name != '月初首周':
                    key = target['signal_date'], check
                    if key not in weekly_signals:
                        weekly_signals[key] = phase_entry(target, prices, check)
                    ranked = weekly_signals[key]
                    early = [row for row in ranked if row['slow15'] <= 0][:3]
                    leaders = early if name == '周频先弱后强' else ranked[:len(early)]
                weekly_audit[name, check] = (due, ' '.join(row['code'] for row in leaders))
                yield check, due, [dict(row, target_weight=1/6) for row in leaders]
                if name == '月初首周':
                    break

        cases = [(label, start, end, 1, stress_study) for label, start, end in windows]
        cases.extend((label, starts[label], latest, 2, stress_study) for label in ('2020连续', '2026六月起'))
        if entry_study or phase_study:
            cases.extend((f'{label}关闭事件', starts[label], latest, 1, True) for label in ('2020连续', '2026六月起'))
        for label, start, end, fee, exclude_episode in cases:
            for capital in CAPITALS:
                folder = output / 'accounts' / name / f'{label}_{capital}_{fee}'
                stats = ensure(panel, end, gold=gold, calendar=calendar, capital=capital, start=start,
                               signals=signals, research_output=folder, target_transform=transform,
                               commission_multiplier=fee,
                               exclude_recent_research_targets=name in ('只买新入选', '首次加周退'),
                               additional_plans=schedule if name in ('月初首周', '周频先弱后强', '周频同席快强') else None)
                account_trades = pd.read_parquet(folder / 'trades.parquet')
                first_fill = account_trades.date.min() if not account_trades.empty else pd.NaT
                records.append(dict(rule=name, window=label, capital=capital, multiplier=fee,
                                    first_fill=first_fill, **stats))
        print(f'已完成 {name}', flush=True)
    metrics = pd.DataFrame(records)
    metrics.drop(columns='fingerprint').to_csv(output / '账户指标.csv', index=False, encoding='utf-8-sig')
    audit = []
    for signal, target in sorted(signals.items()):
        code, r20, r60 = gold_checks.get(signal, (None, None, None))
        audit.append(dict(signal=signal, breadth=target['breadth'], representatives=target['representatives'],
                          stock_codes=' '.join(row['code'] for row in target['targets']),
                          gold_code=code, gold20=r20, gold60=r60))
    pd.DataFrame(audit).to_csv(output / '逐月覆盖和信号.csv', index=False, encoding='utf-8-sig')
    if industry_study:
        pd.DataFrame([dict(rule=rule, signal=signal, eligible=n, codes=codes)
                      for (rule, signal), (n, codes) in sorted(industry_audit.items())]).to_csv(
                          output / '空仓月份行业筛选.csv', index=False, encoding='utf-8-sig')
    if entry_study:
        pd.DataFrame([dict(signal=signal, rule=name, breadth5=b, prior_breadth5=prior,
                           diversified_slots=diversified, slots=count)
                      for (signal, name), (b, prior, diversified, count) in sorted(entry_audit.items())]).to_csv(
                          output / '相关与扩散诊断.csv', index=False, encoding='utf-8-sig')
    if phase_study:
        pd.DataFrame([dict(signal=signal, code=row['code'], slow15=row['slow15'], fast5=row['fast5'])
                      for signal, ranked in sorted(phase_signals.items()) for row in ranked]).to_csv(
                          output / '快慢残差明细.csv', index=False, encoding='utf-8-sig')
    if phase_weekly:
        pd.DataFrame([dict(rule=name, signal=signal, due=due, codes=codes)
                      for (name, signal), (due, codes) in sorted(weekly_audit.items())]).to_csv(
                          output / '周度执行计划.csv', index=False, encoding='utf-8-sig')
    for label in ('2020连续', '2026六月起'):
        fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout='constrained', sharex='col')
        balances = {}
        for col, capital in enumerate(CAPITALS):
            axes[0, col].set_title(f'CNY {capital:,}')
            for name in names:
                path = output / 'accounts' / name / f'{label}_{capital}_1' / 'daily_nav.parquet'
                nav = pd.read_parquet(path).set_index('date').value
                axes[0, col].plot(nav, label=names.index(name) + 1)
                drawdown = nav / nav.cummax().clip(lower=capital) - 1
                axes[1, col].plot(drawdown)
                balances[f'{name} {capital}'] = nav.groupby(nav.index.to_period('M')).last()
            axes[0, col].legend(title='Rule')
            for axis in axes[:, col]:
                axis.grid(alpha=.2)
        pd.DataFrame(balances).to_csv(output / f'{label}_月末余额.csv', encoding='utf-8-sig')
        fig.savefig(output / f'{label}_净值回撤.png', dpi=140)
        plt.close(fig)
    print(f'截止 {latest.date()}，目录 {len(meta)}，实际行情 {panel.ts_code.nunique()}，有效月末 {len(signals)}')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        stress = '--stress-renewal' in sys.argv
        renewal = stress or '--renewal' in sys.argv
        entry = '--entry' in sys.argv
        weekly = '--phase-weekly' in sys.argv
        phase = weekly or '--phase' in sys.argv
        run(industry_study=phase or entry or renewal or '--industry' in sys.argv, renewal_study=renewal,
            stress_study=stress, entry_study=entry, phase_study=phase, phase_weekly=weekly)
