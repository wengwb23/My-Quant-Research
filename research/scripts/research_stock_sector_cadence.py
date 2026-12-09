"""Compare stock review cadences with a shared, point-in-time sector universe."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import math
import re

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from project_paths import ROOT
from a_share_store import STORE
from build_extended_price_rule_history import choose
from diagnose_e007_stock_participation import expanded_seats, snapshots
from diagnose_extended_etf_states import EXT, SCOPE
from download_etf_full_history import Client, save
from etf_personal_backtest import risk_metrics
import etf_daily_review as etf_daily
from research_us_broad_baselines import case_windows


BASE_OUT = ROOT / 'research/results/research_stock_sector_cadence'
OUT = BASE_OUT
CAPITALS = (10_000, 100_000)
ARMS = {
    'liquid_month': ('month', 'liquid', False, False),
    'lowvol_month': ('month', 'lowvol', False, False),
    'lowvol_week': ('week', 'lowvol', False, False),
    'lowvol_3day': ('3day', 'lowvol', False, False),
    'lowvol_week_risk': ('week', 'lowvol', True, False),
    'lowvol_week_high': ('week', 'lowvol', False, True),
    'lowvol_month_high': ('month', 'lowvol', False, True),
}
MARKETS = ['510300.SH', '510500.SH']
MOMENTUM_ARMS = {
    'matched_lowvol_month': ('month', 'lowvol', False, False),
    'matched_lowvol_week': ('week', 'lowvol', False, False),
    'mom5_month': ('month', 'mom5', False, False),
    'mom5_week': ('week', 'mom5', False, False),
    'mom5_3day': ('3day', 'mom5', False, False),
    'mom20_month': ('month', 'mom20', False, False),
    'mom20_skip5_month': ('month', 'mom20_skip5', False, False),
    'mom75_vol25_month': ('month', 'mom75_vol25', False, False),
    'matched_lowvol_month_high': ('month', 'lowvol', False, True),
    'mom20_month_high': ('month', 'mom20', False, True),
    'mom75_vol25_month_high': ('month', 'mom75_vol25', False, True),
}
# Provider rows can mix totals, special dividends and shareholder categories.
# The implemented issuer notices give the amount applicable to this retail simulation.
VERIFIED_ACTIONS = {
    ('002352.SZ', '2024-11-07'): (1.40, 0.),
    ('600188.SH', '2022-07-14'): (2.00, 0.),
    ('600188.SH', '2023-07-17'): (4.30, .50),
    ('600989.SH', '2024-07-24'): (.3158, 0.),
    ('601966.SH', '2024-06-14'): (.377, 0.),
    ('601966.SH', '2025-07-10'): (.084, 0.),
    ('603259.SH', '2025-05-21'): (1.33169, 0.),
}
DECLINED_RIGHTS = {
    ('600030.SH', pd.Timestamp('2022-01-27')),
    ('002142.SZ', pd.Timestamp('2021-12-02')),
    ('000977.SZ', pd.Timestamp('2020-03-19')),
}


def recent_seats(reps, panel, calendar, dates):
    meta = pd.read_csv(EXT / 'catalog_audit.csv').set_index('ts_code')
    exact = pd.read_csv(ROOT / 'data/etf_index_reference_20261120/ETF_index_exact_name_mapping.csv')
    exact = exact.query("status == 'unique_exact_match'").set_index('key').index_codes
    fields = ['research_candidate', 'original_member', 'original_category', 'full_category', 'corrected_category',
              'extra_excluded', 'benchmark_key', 'canonical_index', 'listed', 'ended']
    meta = meta.loc[meta.research_candidate, fields]
    recent = panel.loc[panel.ts_code.isin(set(meta.index) | set(MARKETS))]
    window = calendar[(calendar <= dates[-1]) & (calendar >= dates[-1] - pd.Timedelta(days=450))]
    close = recent.pivot(index='date', columns='ts_code', values='adj_close').reindex(window)
    amount = recent.pivot(index='date', columns='ts_code', values='amount').reindex_like(close)
    returns = close.pct_change(fill_method=None)
    vol = np.log(close).diff().rolling(20).std()
    market = returns[MARKETS[0]]
    factors = np.column_stack([np.ones(len(window)), market, returns[MARKETS[1]] - market])
    starts = pd.Series(dates, index=dates).groupby(dates.to_period('M')).first()
    records = [reps]
    for entry in starts.loc[starts.gt(reps.entry.max())]:
        at = window.searchsorted(entry) - 1
        if at < 252:
            continue
        i = window[at]
        recent_close = close.iloc[at-251:at+1]
        eligible = recent_close.notna().sum().ge(240) & amount.iloc[at-19:at+1].mean(skipna=False).ge(5000)
        eligible &= vol.iloc[at].notna() & close.iloc[at].gt(0)
        tags = meta.reindex(eligible[eligible].index.intersection(meta.index)).copy()
        tags = tags.loc[pd.to_datetime(tags.listed).le(i) & (tags.ended.isna() | pd.to_datetime(tags.ended).gt(i))]
        rows = []
        x = factors[at-251:at+1]
        for code, tag in tags.iterrows():
            y = returns[code].iloc[at-251:at+1].to_numpy()
            good = np.isfinite(x).all(axis=1) & np.isfinite(y)
            prices = close.iloc[[at-40, at-20, at]][[code, *MARKETS]].to_numpy()
            if good.sum() < 200 or good[-60:].sum() < 50 or not (prices > 0).all():
                continue
            beta = (np.linalg.lstsq(x[good], y[good], rcond=None)[0][1:] +
                    np.linalg.lstsq(x[-60:][good[-60:]], y[-60:][good[-60:]], rcond=None)[0][1:]) / 2
            change = prices[1:] / prices[:-1] - 1
            residual = change[:, 0] - beta[0]*change[:, 1] - beta[1]*(change[:, 2]-change[:, 1])
            row = dict(tag, code=code, signal=i, entry=entry, A20=residual[1], priorA20=residual[0],
                       return20=change[1, 0], vol20=vol.at[i, code], amount20=amount[code].iloc[at-19:at+1].mean())
            rows.append(row)
        if rows:
            selected, audit = choose(pd.DataFrame(rows), SCOPE)
            if selected is not None:
                data = selected[0].copy()
                data['breadth'] = audit['breadth']
                aliases = data.canonical_index.astype('string')
                matched = data.benchmark_key.map(exact).fillna(data.benchmark_key.str.replace(r'100$', '', regex=True).map(exact))
                data['index_code'] = matched.astype('string').fillna(aliases.where(~aliases.str.startswith('text:')))
                records.append(data.rename(columns={'category': 'industry'}))
    return pd.concat(records, ignore_index=True)


def monthly_pools(reps):
    weights = snapshots()
    supplements = sorted((BASE_OUT / 'additional_weights').glob('*.parquet'))
    if supplements:
        archive = pd.concat([pd.read_parquet(path) for path in supplements], ignore_index=True)
        archive['trade_date'] = pd.to_datetime(archive.trade_date.astype(str), format='mixed')
        for (code, day), group in archive.groupby(['index_code','trade_date']):
            current = weights.setdefault(code, {})
            if day in current:
                continue
            w = group[['con_code','weight']].drop_duplicates().set_index('con_code').weight
            if w.index.is_unique and w.gt(0).all() and 98 <= w.sum() <= 102:
                current[day] = w / w.sum()
    pools, coverage = {}, []
    for entry, frame in reps.groupby('entry'):
        # Rank the full ETF pool first; unavailable constituents leave that seat in cash.
        order = frame.sort_values(['persistent', 'A20', 'code'], ascending=[False, False, True])
        top = order.head(2)
        seen = set()
        members = []
        for rank, row in enumerate(top.itertuples(), 1):
            history = weights.get(row.index_code, {})
            stamp = max((d for d in history if 31 <= (row.signal-d).days <= 150), default=pd.NaT)
            stocks = sorted(c for c in history[stamp].index if re.fullmatch(r'(60[0135]\d{3}\.SH|00[0123]\d{3}\.SZ)', c)) if pd.notna(stamp) else []
            stocks = tuple(c for c in stocks if c not in seen)
            stocks = stocks if len(stocks) >= 8 else ()
            seen.update(stocks)
            members.append(stocks)
            coverage.append(dict(entry=entry, signal=row.signal, slot=rank, etf=row.code, industry=row.industry,
                                 index=row.index_code, snapshot=stamp, breadth=row.breadth,
                                 representatives=len(frame), members=len(stocks)))
        pools[entry.to_period('M')] = (float(top.breadth.iloc[0]), members)
    return pools, pd.DataFrame(coverage)


def supplement_weights(coverage):
    folder = OUT / 'additional_weights'
    folder.mkdir(exist_ok=True)
    pending = coverage.loc[coverage['index'].notna() & coverage.snapshot.isna()]
    calls = []
    for code, rows in pending.groupby('index'):
        for signal in rows.signal.sort_values():
            early, late = signal-pd.Timedelta(days=150), signal-pd.Timedelta(days=31)
            calls.append((code, early, late))
    client = Client()

    def fetch(request):
        code, early, late = request
        path = folder / f'{code}_{early:%Y%m%d}_{late:%Y%m%d}.parquet'
        try:
            raw = pd.read_parquet(path) if path.exists() else client.query('index_weight', index_code=code,
                                                                           start_date=f'{early:%Y%m%d}', end_date=f'{late:%Y%m%d}')
            if len(raw) >= 5000:
                raise ValueError('Capped weight response')
            if not path.exists() and not raw.empty:
                save(raw, path)
            return dict(index=code, early=early, late=late, rows=len(raw), status='ok' if len(raw) else 'empty')
        except RuntimeError as exc:
            return dict(index=code, early=early, late=late, rows=0, status=str(exc))

    with ThreadPoolExecutor(max_workers=5) as pool:
        audit = list(pool.map(fetch, sorted(set(calls))))
    pd.DataFrame(audit).to_csv(OUT / 'weight_requests.csv', index=False, encoding='utf-8-sig')


def quotes(codes, dates):
    fields = ['open','close','vol','amount','adj_factor','up_limit','down_limit','pre_close']
    frames = defaultdict(list)
    for year in dates.year.unique():
        span = dates[dates.year == year]
        q = STORE.bars(codes=codes, start=span[0], end=span[-1], columns=['date','ts_code',*fields])
        for field in fields:
            frames[field].append(q.pivot(index='date', columns='ts_code', values=field).astype('float32'))
    return {key: pd.concat(value).reindex(index=dates, columns=codes) for key, value in frames.items()}


def plans(pools, panels, dates, arms=None):
    arms = ARMS if arms is None else arms
    closes = panels['close'] * panels['adj_factor']
    vol = np.log(closes).diff().rolling(20).std()
    ret5 = np.log(closes / closes.shift(5))
    risk = ret5.lt(-2 * np.sqrt(5) * vol.shift(5))
    amount = panels['amount'].rolling(20).mean()
    trading = panels['vol'].gt(0).rolling(20).sum().ge(18)
    ordinary_limit = panels['up_limit'].div(panels['pre_close'])
    eligible = vol.notna() & amount.ge(20_000) & trading & ordinary_limit.ge(1.085) & ordinary_limit.le(1.12)
    bad = pd.read_parquet(ROOT / 'data/weekly_stocks/namechange.parquet')
    bad = bad.loc[bad.name.fillna('').str.contains('ST|退', case=False, regex=True)].copy()
    for field in ['start_date','end_date','ann_date']:
        bad[field] = pd.to_datetime(bad[field], errors='coerce')
    for row in bad.itertuples():
        if row.ts_code in eligible and pd.notna(row.ann_date) and pd.notna(row.start_date):
            earlier = max(row.start_date, row.ann_date + pd.Timedelta(days=1))
            if pd.isna(row.end_date):
                eligible.loc[earlier:, row.ts_code] = False
            else:
                eligible.loc[earlier:row.end_date, row.ts_code] = False
    styles = {'lowvol': vol, 'liquid': -amount}
    if 'mom5_week' in arms:
        slow = np.log(closes.shift(5) / closes.shift(25))
        medium = np.log(closes / closes.shift(20))
        styles.update(mom5=-ret5, mom20=-medium, mom20_skip5=-slow, mom75_vol25=-slow)
        eligible &= slow.notna() & medium.notna() & ret5.notna()
    month = dates.to_period('M')
    week = dates.to_period('W')
    schedules = {arm: {} for arm in arms}
    styles = {style: styles[style] for style in dict.fromkeys(arm[1] for arm in arms.values())}
    possible = set()
    for i in range(1, len(dates)):
        day = dates[i]
        new_month = month[i] != month[i-1]
        new_week = week[i] != week[i-1]
        first = dates.searchsorted(month[i].start_time)
        third = (i-first) % 3 == 0
        breadth, seats = pools.get(month[i], (np.nan, [(), ()]))
        if not (new_month or new_week or third):
            continue
        ranking = {}
        for style, score in styles.items():
            sorted_seats = []
            for codes in seats:
                active = eligible.iloc[i-1].reindex(codes, fill_value=False)
                values = score.iloc[i-1].reindex(codes).where(active).dropna()
                if style == 'mom75_vol25':
                    low = vol.iloc[i-1].reindex(values.index)
                    values = .75*values.rank(pct=True) + .25*low.rank(pct=True)
                sorted_seats.append(tuple(values.sort_values(kind='stable').head(4).index))
            ranking[style] = sorted_seats
        for arm, (clock, style, _, high) in arms.items():
            if new_month or clock == 'week' and new_week or clock == '3day' and third:
                chosen = ranking[style] if not high or breadth >= .7 else [(), ()]
                schedules[arm][day] = chosen
                possible.update(code for seat in chosen for code in seat[:2])
    return schedules, risk, possible


def issuer_actions(codes, first, last):
    folder = OUT / 'dividend_cache'
    folder.mkdir(parents=True, exist_ok=True)
    client = Client()

    def download(code):
        path = folder / f'{code}.parquet'
        shared = BASE_OUT / 'dividend_cache' / path.name
        if shared.exists():
            return pd.read_parquet(shared)
        if not path.exists():
            save(client.query('dividend', ts_code=code), path)
        return pd.read_parquet(path)

    with ThreadPoolExecutor(max_workers=5) as pool:
        parts = list(pool.map(download, sorted(codes)))
    fields = ['ts_code','record_date','ex_date','pay_date','div_listdate','cash_div_tax','stk_div']
    d = pd.concat([x for x in parts if not x.empty], ignore_index=True)
    d = d.loc[d.div_proc.eq('实施'), fields].copy()
    for field in fields[1:5]:
        d[field] = pd.to_datetime(d[field], errors='coerce')
    d = d[d.ex_date.between(first, last)].drop_duplicates()
    d[['cash_div_tax','stk_div']] = d[['cash_div_tax','stk_div']].fillna(0).astype(float)
    d = d[(d.cash_div_tax > 0) | (d.stk_div > 0)]
    for (code, day), (gross, shares) in VERIFIED_ACTIONS.items():
        matches = d.ts_code.eq(code) & d.ex_date.eq(pd.Timestamp(day))
        if not matches.any():
            continue
        basis = d.loc[matches].sort_values('stk_div', ascending=False).head(1)
        replacement = basis.assign(cash_div_tax=gross, stk_div=shares)
        d = pd.concat([d.loc[~matches], replacement], ignore_index=True)
    ambiguous = d.loc[d[['ts_code','ex_date']].duplicated(keep=False) | d.record_date.isna()]
    if not ambiguous.empty:
        ambiguous.to_csv(OUT / 'issuer_conflicts.csv', index=False, encoding='utf-8-sig')
        raise ValueError('Ambiguous issuer actions')
    return d


def prepare(arms=None):
    OUT.mkdir(exist_ok=True)
    store = STORE.manifest()
    dates = pd.DatetimeIndex(STORE.calendar(start=store['first'], end=store['last']).date.unique())
    columns = ['date', 'ts_code', 'adj_close', 'amount']
    etfs = pd.concat([pd.read_parquet(folder / 'research_ready.parquet', columns=columns)
                      for folder in [etf_daily.DATA, etf_daily.EXPANSION]], ignore_index=True)
    updates = {pd.Timestamp(path.name[:8]): path for path in etf_daily.CACHE.glob('????????_prices.parquet')}
    refresh = []
    for day in dates[dates > etfs.date.max()]:
        if day not in updates:
            break
        refresh.append(pd.read_parquet(updates[day], columns=columns))
    etfs = pd.concat([etfs, *refresh], ignore_index=True).drop_duplicates(['date', 'ts_code'], keep='last')
    marks = etfs.loc[etfs.ts_code.isin(MARKETS)].dropna(subset=['adj_close']).groupby('date').ts_code.nunique()
    latest = marks[marks.eq(len(MARKETS))].index.max()
    dates = dates[dates <= latest]
    reps = expanded_seats()
    reps = reps[reps.entry.between(dates[0], dates[-1])]
    reps = recent_seats(reps, etfs, dates, dates)
    pools, coverage = monthly_pools(reps)
    codes = sorted({code for _, seats in pools.values() for seat in seats for code in seat})
    coverage.to_csv(OUT / 'monthly_pools.csv', index=False, encoding='utf-8-sig')
    data = quotes(codes, dates)
    schedules, risk, potential = plans(pools, data, dates, arms)
    ranked = [dict(arm=arm, entry=day, slot=slot, rank=rank, code=code)
              for arm, schedule in schedules.items() for day, seats in schedule.items()
              for slot, seat in enumerate(seats, 1) for rank, code in enumerate(seat, 1)]
    pd.DataFrame(ranked).to_csv(OUT / 'signal_rankings.csv', index=False, encoding='utf-8-sig')
    print('POINT_IN_TIME_INPUTS', len(dates), dates[-1], len(codes), len(potential), flush=True)
    return dates, etfs, data, schedules, risk, potential


def action_book(actions):
    result = defaultdict(list)
    for row in actions.itertuples():
        result[row.record_date].append(row)
    return result


def choose_targets(seats, positions):
    targets = {}
    for slot, ranked in enumerate(seats):
        retained = [code for code in ranked if code in positions][:2]
        entrants = [code for code in ranked[:2] if code not in retained]
        for code in (retained + entrants)[:2]:
            targets[code] = slot
    return targets


def simulate(dates, data, lookup, schedule, risk, actions, start, end, capital, bps, rapid_exit, fees, dividend_haircut=0.):
    raw, opening, volume, upper, lower, marks, changed = data
    positions, slots, targets = {}, {}, {}
    reserved, cash_due = defaultdict(list), defaultdict(float)
    pending_shares = []
    orders, nav, deferred, missing_actions = [], [], [], []
    cash, receivable = float(capital), 0.
    i0, stop = dates.searchsorted(start), dates.searchsorted(end, side='right')
    # Match recorded corporate actions to held factor movements independently of price returns.
    known_ex = {(lookup[r.ts_code], r.ex_date) for rows in actions.values() for r in rows}
    known_ex.update((lookup[code], date) for code, date in DECLINED_RIGHTS if code in lookup)
    rights = {(lookup[code], date) for code, date in DECLINED_RIGHTS if code in lookup}
    rights_not_taken = 0
    commission, minimum = fees['commission_rate_each_side'], fees['minimum_commission_cny_per_order']
    for i in range(i0, stop):
        day = dates[i]
        tax_rate = fees['a_share_sell_stamp_duty_rate_since_2023_08_28'] if day >= pd.Timestamp('2023-08-28') else .001
        transfer_rate = .00001 if day >= pd.Timestamp('2022-04-29') else .00002
        for code in positions:
            rights_not_taken += (code, day) in rights
            if changed[i, code] and (code, day) not in known_ex:
                missing_actions.append((day, code))
        for code, amount, pay, shares, listed, slot in reserved.pop(i, []):
            if amount:
                receivable += amount
                cash_due[pay] += amount
            if shares:
                pending_shares.append((listed, code, shares, slot))
        payment = cash_due.pop(i, 0.)
        cash += payment
        receivable -= payment
        unlisted = []
        for listed, code, shares, slot in pending_shares:
            if listed <= i:
                positions[code] = positions.get(code, 0) + shares
                slots.setdefault(code, slot)
            else:
                unlisted.append((listed, code, shares, slot))
        pending_shares = unlisted
        reviewing = day in schedule
        if reviewing:
            targets = choose_targets(schedule[day], positions)
            slots.update({code: slot for code, slot in targets.items() if code in positions})
        elif rapid_exit and i > i0 and (i - dates.searchsorted(day.to_period('M').start_time)) % 3 == 0:
            for code in list(positions):
                if risk[i-1, code]:
                    targets.pop(code, None)
        for code in list(positions):
            if code in targets:
                continue
            op = opening[i, code]
            if not (op > lower[i, code] + .0001 and volume[i, code] > 0):
                deferred.append((day, code, 'sell_blocked'))
                continue
            price = max(lower[i, code], op*(1-bps/10_000))
            shares = positions.pop(code)
            slots.pop(code)
            value = shares * price
            fee = max(minimum, commission*value) + (tax_rate+transfer_rate)*value
            cash += value-fee
            orders.append((day, code, -shares, price, fee))
        if reviewing:
            mark_at_open = cash + receivable + sum(n * (opening[i, c] if opening[i, c] > 0 else marks[i-1, c]) for c, n in positions.items())
            mark_at_open += sum(n*marks[i-1, c] for _, c, n, _ in pending_shares)
            for code, slot in targets.items():
                if code in positions or sum(v == slot for v in slots.values()) >= 2:
                    continue
                op = opening[i, code]
                if not (op > 0 and op < upper[i, code]-.0001 and volume[i, code] > 0):
                    deferred.append((day, code, 'buy_blocked'))
                    continue
                price = min(upper[i, code], op*(1+bps/10_000))
                cap = min(cash, mark_at_open/4)
                shares = math.floor(cap / (100*price))*100
                while shares > 0:
                    value = shares * price
                    charge = max(minimum, commission*value) + transfer_rate*value
                    if value + charge <= cap + 1e-8:
                        break
                    shares -= 100
                if shares <= 0:
                    deferred.append((day, code, 'lot_unaffordable'))
                    continue
                cash -= value+charge
                positions[code] = shares
                slots[code] = slot
                orders.append((day, code, shares, price, charge))
        for event in actions.get(day, []):
            code = lookup[event.ts_code]
            shares = positions.get(code, 0)
            if shares and event.ex_date > day:
                ex = dates.searchsorted(event.ex_date)
                pay = dates.searchsorted(event.pay_date) if pd.notna(event.pay_date) else len(dates)
                listed = dates.searchsorted(event.div_listdate) if pd.notna(event.div_listdate) else ex
                reserved[ex].append((code, shares*event.cash_div_tax*(1-dividend_haircut), max(ex, pay),
                                     round(shares*event.stk_div), max(ex, listed), slots[code]))
        invested = sum(n*marks[i, c] for c, n in positions.items())
        invested += sum(n*marks[i, c] for _, c, n, _ in pending_shares)
        assert cash >= -1e-7 and receivable >= -1e-6
        nav.append((day, cash, receivable, invested, cash+receivable+invested, len(positions),
                    sum(not np.isfinite(raw[i, c]) for c in positions)))
    account = pd.DataFrame(nav, columns=['date','cash','receivable','invested','value','holdings','stale_holdings']).set_index('date')
    fills = pd.DataFrame(orders, columns=['date','code_id','shares','price','fee'])
    blocks = pd.DataFrame(deferred, columns=['date','code_id','reason'])
    account.attrs['rights_not_taken'] = rights_not_taken
    return account, fills, blocks, missing_actions


def account_metrics(account, fills, rf, benchmark, capital):
    dates = account.index
    notional = fills.shares.abs().mul(fills.price).sum()
    trade_days = fills.date.nunique()
    total = account.value.to_numpy()
    row = risk_metrics(total[None,:], [fills.fee.sum()], [notional], [len(fills)], [max(trade_days-1, 0)],
                       dates, [len(dates)-1], rf.reindex(dates).to_numpy(), benchmark.reindex(dates).to_numpy(),
                       initial=capital).iloc[0].to_dict()
    curve = np.r_[capital, total]
    trough = int((curve / np.maximum.accumulate(curve)-1).argmin())
    peak = int(np.flatnonzero(curve[:trough+1] == curve[:trough+1].max())[-1])
    repair = np.flatnonzero(curve[trough+1:] >= curve[peak])
    row.update(peak_date=dates[max(peak-1, 0)], trough_date=dates[max(trough-1, 0)],
               repair_date=dates[trough+repair[0]] if len(repair) else pd.NaT,
               peak_to_trough=trough-peak, average_exposure=account.invested.div(account.value).mean(),
               first_fill=fills.date.min(), pnl=row['final']-capital)
    return row


def main(arms=None):
    arms = ARMS if arms is None else arms
    dates, etfs, panels, schedules, risk, potential = prepare(arms)
    actions = issuer_actions(potential, dates[0], dates[-1])
    actions.to_csv(OUT / 'issuer_actions.csv', index=False, encoding='utf-8-sig')
    actions = action_book(actions)
    columns = panels['close'].columns
    lookup = {c: i for i, c in enumerate(columns)}
    schedules = {arm: {day: [tuple(lookup[c] for c in seat) for seat in seats] for day, seats in schedule.items()}
                 for arm, schedule in schedules.items()}
    rates = pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),
                       pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date', keep='last')
    known = pd.merge_asof(pd.DataFrame({'date':dates}), rates.sort_values('date'), on='date', direction='backward',
                          tolerance=pd.Timedelta(days=14)).set_index('date').yield_pct
    rf = (1+known.shift()/100)**(1/252)-1
    benchmark = etfs.loc[etfs.ts_code.eq(MARKETS[0])].set_index('date').adj_close.sort_index().reindex(dates).pct_change(fill_method=None)
    fees = json.loads((ROOT/'etf_fee_policy.json').read_text(encoding='utf-8'))
    factor = panels['adj_factor'].ffill().to_numpy()
    moved = ~np.isclose(factor[1:], factor[:-1], rtol=1e-6, equal_nan=True)
    mark_difference = panels['pre_close'].to_numpy()[1:] - panels['close'].ffill().to_numpy()[:-1]
    small = np.isclose(factor[1:], factor[:-1], rtol=.001, equal_nan=True)
    rounded = np.isclose(mark_difference, 0, atol=.005, rtol=0)
    noisy = moved & small & rounded
    audit_date, audit_code = np.nonzero(noisy)
    pd.DataFrame({'date': dates[audit_date+1], 'code': columns[audit_code],
                  'factor_delta': factor[audit_date+1, audit_code]/factor[audit_date, audit_code]-1,
                  'reference_delta': mark_difference[audit_date, audit_code]}).to_csv(
                      OUT/'immaterial_factor_changes.csv', index=False, encoding='utf-8-sig')
    moved &= ~noisy
    changed = np.vstack([np.zeros(len(columns), dtype=bool), moved])
    raw = tuple(panels[col].to_numpy() for col in ['close','open','vol','up_limit','down_limit'])
    data = (*raw, panels['close'].ffill().to_numpy(), changed)
    rows, main_nav, main_orders, main_blocks, audit = [], [], [], [], []
    risk = risk.to_numpy()
    for window, case, start, end in case_windows(dates[-1]):
        for arm, (_, _, rapid, _) in arms.items():
            schedule = schedules[arm]
            for capital in CAPITALS:
                for bps, dividend_haircut in ((0, 0.), (10, 0.), (10, .20)):
                    tag = dict(window=window, case=case, arm=arm, capital=capital, bps=bps, dividend_haircut=dividend_haircut)
                    nav, fills, blocks, missing = simulate(dates, data, lookup, schedule, risk, actions, start, end,
                                                           capital, bps, rapid, fees, dividend_haircut)
                    assert fills.loc[fills.shares.gt(0), 'shares'].mod(100).eq(0).all()
                    assert nav.index[-1] == dates[dates <= end][-1]
                    first_schedule = next((day for day, seats in schedule.items() if start <= day <= end and any(seats)), pd.NaT)
                    rows.append(dict(**tag, **account_metrics(nav, fills, rf, benchmark, capital),
                                     requested_start=start, first_scheduled_entry=first_schedule,
                                     first_signal=dates[dates.get_loc(first_schedule)-1] if pd.notna(first_schedule) else pd.NaT,
                                     blocked_buys=blocks.reason.eq('buy_blocked').sum(),
                                     blocked_sales=blocks.reason.eq('sell_blocked').sum(),
                                     unaffordable=blocks.reason.eq('lot_unaffordable').sum(),
                                     terminal_stale=int(nav.stale_holdings.iloc[-1]), unverified_actions=len(missing),
                                     rights_not_taken=nav.attrs['rights_not_taken']))
                    audit.extend(dict(**tag, date=day, code=columns[code]) for day, code in missing)
                    if window in {'since2020','june'}:
                        n = nav.value/capital
                        main_nav.append(nav.assign(nav=n, drawdown=n.div(n.cummax().clip(lower=1)).sub(1)).reset_index().assign(**tag))
                        main_orders.append(fills.assign(code=fills.code_id.map(dict(enumerate(columns))), **tag))
                        main_blocks.append(blocks.assign(code=blocks.code_id.map(dict(enumerate(columns))), **tag))
        print('ACCOUNT_CASE', case, flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(OUT/'accounts.csv', index=False, encoding='utf-8-sig')
    path = pd.concat(main_nav, ignore_index=True)
    path.to_parquet(OUT/'daily_nav.parquet', index=False)
    june = path.loc[path.window.eq('june')].copy()
    june['month'] = june.date.dt.to_period('M')
    june.groupby(['arm','capital','bps','dividend_haircut','month'], sort=False).tail(1).to_csv(OUT/'june_cash.csv', index=False, encoding='utf-8-sig')
    pd.concat(main_orders, ignore_index=True).to_csv(OUT/'trades.csv', index=False, encoding='utf-8-sig')
    pd.concat(main_blocks, ignore_index=True).to_csv(OUT/'deferred.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(audit, columns=['window','case','arm','capital','bps','dividend_haircut','date','code']).to_csv(OUT/'unverified_actions.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--momentum', action='store_true')
    args = parser.parse_args()
    if args.momentum:
        OUT = BASE_OUT.parent / 'research_stock_sector_momentum'
    with threadpool_limits(limits=1):
        main(MOMENTUM_ARMS if args.momentum else ARMS)
