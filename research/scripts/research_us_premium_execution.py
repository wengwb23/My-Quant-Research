"""Test a pre-open NAV estimate and closing limit on the US ETF baselines."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from diagnose_crossborder_complement import domestic_calendar
from etf_personal_backtest import HISTORICAL_SPLITS, ensure
from research_crossborder_independent import VERIFIED_SPLITS, archive, catalog, liquidity_picks, market
from research_e007_treasury_budget import load_ledger
from research_us_broad_baselines import (
    ARMS, CAPITALS, case_windows, compare_core, schedule, sparse_execution, unchanged_target,
)
from project_paths import ROOT

OUT = ROOT / 'research/results/research_us_premium_execution'
LIMIT = .015
MODES = ('primary_limit', 'alternate_limit')


def entry_inputs(panel, nav, meta, calendar, picks):
    stocks, fx = market()
    usd = fx.USD.dropna()
    price = panel.pivot(index='date', columns='ts_code', values='close').reindex(calendar)
    adj = panel.pivot(index='date', columns='ts_code', values='adj_close').reindex(calendar)
    amount = panel.pivot(index='date', columns='ts_code', values='amount').reindex(calendar)
    avg = amount.where(amount.gt(0)).rolling(20, min_periods=20).mean()
    listed = pd.to_datetime(meta.list_date.astype(str), format='%Y%m%d', errors='coerce')
    delisted = pd.to_datetime(meta.delist_date.astype(str), format='%Y%m%d', errors='coerce')
    rows = []
    for signal, entry in picks[['signal', 'entry']].drop_duplicates().itertuples(index=False, name=None):
        eligible = listed.le(signal) & (delisted.isna() | delisted.gt(signal)) & avg.loc[signal].ge(5000)
        for code in meta.index[eligible.reindex(meta.index, fill_value=False)]:
            group = meta.at[code, 'group']
            row = dict(entry=entry, signal=signal, code=code, group=group, amount=avg.at[signal, code],
                       prior_close=price.at[signal, code], nav_estimate=np.nan, status='missing_published_nav')
            hist = nav.get(code)
            if hist is not None:
                hist = hist.loc[(hist.index <= signal) & hist.ann_date.lt(entry)]
                if not hist.empty:
                    anchor = hist.index[-1]
                    index = stocks[group].dropna()
                    previous_date = entry - pd.Timedelta(days=1)
                    last_index = index.asof(previous_date)
                    last_usd = usd.asof(previous_date)
                    row.update(anchor=anchor, announced=hist.ann_date.iloc[-1], status='stale_or_action')
                    split = (code, entry.strftime('%Y%m%d')) in VERIFIED_SPLITS
                    if anchor in price.index and not split and 0 <= (entry - anchor).days <= 14:
                        raw, adjusted = price[code], adj[code]
                        if min(raw.at[anchor], raw.at[signal], adjusted.at[anchor], adjusted.at[signal]) > 0:
                            if np.isclose(adjusted.at[anchor] / raw.at[anchor], adjusted.at[signal] / raw.at[signal], rtol=1e-6):
                                estimate = hist.unit_nav.iloc[-1] * last_index / index.asof(anchor) * last_usd / usd.asof(anchor)
                                if np.isfinite(estimate) and estimate > 0:
                                    row.update(nav_estimate=estimate, status='ready')
            rows.append(row)
    data = pd.DataFrame(rows)
    data['limit'] = np.floor(data.nav_estimate * (1 + LIMIT) * 1000) / 1000
    data['prior_price_premium'] = data.prior_close.div(data.nav_estimate).sub(1)
    data['execution_close'] = [price.at[r.entry, r.code] for r in data.itertuples()]
    return data


def build_execution(plans, choices, calendar, mode, code_groups, events):
    by_entry = {}
    for signal, plan in plans.items():
        entry = calendar[calendar.searchsorted(signal, side='right')]
        primary = {r['code']: r['target_weight'] for r in plan['targets']}
        available = choices.get(entry, pd.DataFrame()).to_dict('records')
        by_entry[entry] = primary, available
        if mode == 'alternate_limit':
            extra = {row['code'] for row in available if row['group'] in {code_groups[c] for c in primary}}
            plan['targets'] += [dict(code=c, target_weight=0.) for c in sorted(extra - primary.keys())]

    def execution(day, cash, positions, prices, unused_targets, fees, bps):
        primary, available = by_entry[day]
        limits = {r['code']: r['limit'] for r in available}
        targets = {}
        for code, weight in primary.items():
            group = code_groups[code]
            chosen = code
            if mode == 'alternate_limit':
                incumbent = next((c for c in positions if code_groups[c] == group), None)
                if day.month != 1 and incumbent is not None:
                    chosen = incumbent
                else:
                    acceptable = [r for r in available if r['group'] == group and r['prior_close'] <= r['limit']]
                    if acceptable and not any(r['code'] == code for r in acceptable):
                        chosen = acceptable[0]['code']
            targets[chosen] = weight
        attempted = sparse_execution(day, cash, positions.copy(), prices, targets, fees, bps)
        buys = [order for order in attempted[2] if order['shares'] > 0]
        if not buys:
            return attempted
        blocked = [o for o in buys if not o['price'] <= limits.get(o['code'], np.nan)]
        events.append(dict(date=day, mode=mode, blocked=bool(blocked),
                           proposed='|'.join(o['code'] for o in buys), primary='|'.join(primary),
                           missing_limit=any(not np.isfinite(limits.get(o['code'], np.nan)) for o in buys),
                           used_alternate=any(o['code'] not in primary for o in buys)))
        return (cash, positions, []) if blocked else attempted

    return execution


def research_inputs():
    meta = catalog().loc[lambda x: x.group.isin({'SPX', 'NDX'})]
    panel, nav = archive(meta)
    latest = panel.groupby('ts_code').date.max().min()
    calendar = domestic_calendar(latest)
    if calendar[-1] != latest or panel.ts_code.nunique() != len(meta) + 1:
        raise ValueError('Incomplete common quote coverage')
    picks, _ = liquidity_picks(meta, panel, calendar)
    data = entry_inputs(panel, nav, meta, calendar, picks)
    choices = dict(tuple(data.sort_values(['amount', 'code'], ascending=[False, True]).groupby('entry')))
    return meta, panel, latest, calendar, picks, data, choices, nav


def validate_estimates(data, nav):
    actual = pd.concat({code: ledger.unit_nav for code, ledger in nav.items()}, names=['code', 'entry'])
    paired = data.join(actual.rename('same_date_nav'), on=['code', 'entry']).dropna(subset=['same_date_nav'])
    paired['preopen_premium'] = paired.execution_close.div(paired.nav_estimate).sub(1)
    paired['later_premium'] = paired.execution_close.div(paired.same_date_nav).sub(1)
    paired['absolute_error'] = paired.preopen_premium.sub(paired.later_premium).abs()
    paired['different_limit_side'] = paired.preopen_premium.gt(LIMIT).ne(paired.later_premium.gt(LIMIT))
    usable = paired.dropna(subset=['absolute_error'])
    rows = []
    for sample, subset in [('all', usable), ('since2020', usable[usable.entry.ge('2020-01-01')]),
                           ('june', usable[usable.entry.ge('2026-06-01')])]:
        for group, values in subset.groupby('group'):
            rows.append(dict(sample=sample, group=group, observations=len(values),
                             median_error=values.absolute_error.median(), p90_error=values.absolute_error.quantile(.9),
                             disagreement=values.different_limit_side.sum(),
                             at_or_below_limit=int(values.preopen_premium.le(LIMIT).sum())))
    pd.DataFrame(rows).to_csv(OUT / 'premium_validation.csv', index=False, encoding='utf-8-sig')


def checked_buys(trades, data):
    if trades.empty:
        return pd.DataFrame({'date': pd.Series(dtype='datetime64[ns]')})
    assert trades.signed_shares.mod(100).eq(0).all()
    buys = trades.loc[trades.signed_shares.gt(0)]
    fills = buys.merge(data[['entry', 'code', 'limit']], left_on=['date', 'code'], right_on=['entry', 'code'])
    assert len(fills) == len(buys) and fills.price_or_action_cash.le(fills.limit).all()
    return buys


def main(scope):
    OUT.mkdir(exist_ok=True)
    meta, panel, latest, calendar, picks, data, choices, nav = research_inputs()
    if scope in {'all', 'key'}:
        validate_estimates(data, nav)
    core = {cap: pd.read_parquet(ROOT / f'etf_personal_backtest_results/20200101_e007_{cap}/daily_nav.parquet')
            .set_index('date') for cap in CAPITALS}
    rows, events, conditions, curves = [], [], [], []
    with TemporaryDirectory() as temporary, patch.dict(HISTORICAL_SPLITS, VERIFIED_SPLITS):
        for window, case, start, stop in case_windows(latest):
            if scope == 'key' and window in {'calendar_year', 'rolling_year'}:
                continue
            if scope != 'key' and scope != 'all' and window != scope:
                continue
            end = calendar[calendar <= stop][-1]
            for arm, groups in ARMS.items():
                for mode in MODES:
                    for capital in CAPITALS:
                        for bps in (0, 10):
                            tag = dict(window=window, case=case, arm=arm, mode=mode, capital=capital, bps=bps)
                            plans = schedule(picks, calendar, start, groups)
                            case_events = []
                            execute = build_execution(plans, choices, calendar, mode, meta.group.to_dict(), case_events)
                            folder = Path(temporary) / f'{case}_{arm}_{mode}_{capital}_{bps}'
                            result = ensure(panel, end, gold=pd.DataFrame(), calendar=calendar[calendar <= end],
                                            capital=capital, start=start, signals=plans, research_output=folder,
                                            target_transform=unchanged_target, research_monthly_execution=execute,
                                            slippage_bps=bps)
                            account, trades = load_ledger(folder)
                            assert account.index[-1] == end and account.cash.min() >= -1e-7
                            buys = checked_buys(trades, data)
                            rows.append({**tag, **result, 'first_fill': buys.date.min(),
                                         'blocked_attempts': sum(r['blocked'] for r in case_events),
                                         'attempted_buy_dates': len(case_events),
                                         'alternate_attempts': sum(r['used_alternate'] for r in case_events)})
                            if window in {'since2020', 'june'}:
                                events.extend({**tag, **event} for event in case_events)
                                nav_index = account.value / capital
                                drawdown = nav_index.div(nav_index.cummax().clip(lower=1.)).sub(1)
                                curves.append(account.assign(nav=nav_index, drawdown=drawdown).reset_index().assign(**tag))
                            if window == 'since2020':
                                stats, _ = compare_core(account, core[capital], latest)
                                conditions.extend({**tag, **row} for row in stats)
            print(case, flush=True)
    tables = [(f'accounts_{scope}', pd.DataFrame(rows))]
    if curves:
        daily = pd.concat(curves, ignore_index=True)
        june = daily.loc[daily.window.eq('june')].copy()
        june['month'] = june.date.dt.to_period('M')
        june = june.groupby(['arm', 'mode', 'capital', 'bps', 'month'], sort=False).tail(1)
        tables = [('accounts', pd.DataFrame(rows)), ('entry_inputs', data), ('execution_events', pd.DataFrame(events)),
                  ('core_comparison', pd.DataFrame(conditions)), ('daily_nav', daily), ('june_cash', june)]
    for name, frame in tables:
        frame.to_csv(OUT / f'{name}.csv', index=False, encoding='utf-8-sig')


def budget_comparison():
    """Replace the existing 25% cash reserve with an independently funded US sleeve."""
    OUT.mkdir(exist_ok=True)
    meta, panel, latest, calendar, picks, data, choices, _ = research_inputs()
    controls = ROOT / 'research/results/research_e007_us_budget'
    rows, balances = [], []
    with TemporaryDirectory() as temp, patch.dict(HISTORICAL_SPLITS, VERIFIED_SPLITS):
        for window, start, csv in [('since2020', '2020-01-01', '2020起组合净值.csv'),
                                   ('june', '2026-06-01', '六月起组合资金.csv')]:
            cash_paths = pd.read_csv(controls / csv, parse_dates=['date'])
            for capital in CAPITALS:
                reserve = capital * .25
                for arm, groups in ARMS.items():
                    for mode in MODES:
                        for bps in (0, 10):
                            tag = dict(window=window, arm=arm, mode=mode, capital=capital, bps=bps)
                            control = cash_paths.query("arm == 'E007_75_CASH_25' and capital == @capital and bps == @bps")
                            control = control.set_index('date').balance.sort_index()
                            if control.index[-1] != latest:
                                raise ValueError('Budget control does not share the latest session')
                            plans = schedule(picks, calendar, pd.Timestamp(start), groups)
                            events = []
                            execute = build_execution(plans, choices, calendar, mode, meta.group.to_dict(), events)
                            folder = Path(temp) / f'{window}_{capital}_{arm}_{mode}_{bps}'
                            ensure(panel, latest, gold=pd.DataFrame(), calendar=calendar, capital=reserve,
                                   start=pd.Timestamp(start), signals=plans, research_output=folder,
                                   target_transform=unchanged_target, research_monthly_execution=execute, slippage_bps=bps)
                            account, trades = load_ledger(folder)
                            assert account.cash.min() >= -1e-7 and account.index[-1] == latest
                            checked_buys(trades, data)
                            combined = control.add(account.value.reindex(control.index)).sub(reserve)
                            assert combined.notna().all()
                            summary = dict(**tag, end=latest, final=combined.iloc[-1],
                                           net_return=combined.iloc[-1] / capital - 1, sleeve_orders=len(trades),
                                           control_final=control.iloc[-1])
                            if combined.index.equals(account.index):
                                summary['max_drawdown'] = combined.div(combined.cummax().clip(lower=capital)).sub(1).min()
                                summary['control_drawdown'] = control.div(control.cummax().clip(lower=capital)).sub(1).min()
                            rows.append(summary)
                            if window == 'june':
                                balances.append(combined.rename('balance').reset_index().assign(**tag))
    pd.DataFrame(rows).to_csv(OUT / 'portfolio_cash_control.csv', index=False, encoding='utf-8-sig')
    pd.concat(balances).to_csv(OUT / 'portfolio_june_cash.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget-only', action='store_true')
    parser.add_argument('--valuation-only', action='store_true')
    parser.add_argument('--scope', choices=('all', 'key', 'calendar_year', 'rolling_year'), default='all')
    with threadpool_limits(limits=1):
        arguments = parser.parse_args()
        if arguments.valuation_only:
            OUT.mkdir(exist_ok=True)
            *_, data, choices, nav = research_inputs()
            validate_estimates(data, nav)
        elif arguments.budget_only:
            budget_comparison()
        else:
            main(arguments.scope)
