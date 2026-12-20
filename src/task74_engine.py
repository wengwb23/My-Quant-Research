"""Task 74 custom long-only A-share account engine (revision 2).

Fixed rules: two 50% slots, weekly natural-week review, minimum 20 trading-day
hold, raw prices for shares/cash, adjustment-factor ratio for corporate actions,
historical fees, opening limit-up/down blocks, daily sell retries, no overdraft.

Execution modes:
- base:            review/execute on original natural-week first trading day r.
- delay_clock:     shift the whole weekly signal clock by one trading day:
                   plan at r (signal close), execute at e=next_td(r); due check
                   at e uses actual entry index (e-entry_i>=20), sell & buy at e.
- delay_composite: named legacy composite stress: buy at e, due check at r using
                   actual entry, then delay the sale to e; holding is longer.
"""
import numpy as np
import pandas as pd


def lot_rule(code, star_step=1):
    """Return (step, minimum). Task27/51: STAR 200 minimum, then step 1;
    main/ChiNext 100 step. star_step=200 is the initial limitation control."""
    return (int(star_step), 200) if str(code).startswith(('688', '689')) else (100, 100)


def rates(date):
    d = pd.Timestamp(date)
    stamp = 0.001 if d < pd.Timestamp('2023-08-28') else 0.0005
    transfer = 0.00002 if d < pd.Timestamp('2022-04-29') else 0.00001
    return stamp, transfer


def run_account(signals, dates, q, account, capital, start, end, slip_bps=10,
                mode='base', star_step=1, scenario=None, window='', collect_holdings=False):
    dates = pd.DatetimeIndex(dates)
    op, cl, up, dn, v, fac = [q[k].astype(float) for k in ('op', 'cl', 'up', 'dn', 'v', 'fac')]
    marks = np.where(np.isfinite(cl) & np.isfinite(fac) & (cl > 0) & (fac > 0), cl * fac, np.nan)
    marks_ff = pd.DataFrame(marks).ffill().to_numpy()
    start = pd.Timestamp(start); end = pd.Timestamp(end)
    si = int(dates.searchsorted(start, 'left')); ei = int(dates.searchsorted(end, 'right') - 1)
    if si > ei:
        raise ValueError('empty window')
    slip = slip_bps / 10000.0
    if scenario is None:
        if mode == 'base':
            scenario = f'{slip_bps}bp_d0'
        elif mode == 'delay_clock':
            scenario = f'{slip_bps}bp_d1'
        else:
            scenario = f'{slip_bps}bp_d1c'
    sig = signals[signals.account == account].sort_values(['date', 'rank'])
    sig_by_date = {dt: g for dt, g in sig.groupby('date', sort=True)}
    # Natural-week review calendar (first trading day of every week).
    review_dates = sorted(dates.to_series().groupby(dates.to_period('W-FRI')).min().tolist())
    review_set = set(review_dates)
    # next trading day after a date (used by delay modes)
    def next_td(d):
        pos = int(dates.searchsorted(pd.Timestamp(d), 'right'))
        return dates[pos] if pos < len(dates) else None
    cash = float(capital)
    pos = {}
    sell_queue = {}          # code -> earliest execution day index (never overwritten by a later week)
    pending_buys = {}        # exec day index -> list of planned orders
    ledger, trades, orders, attempts, holdings, plan_stats = [], [], [], [], [], []
    plan_seq = 0

    def sell_fees(val, d):
        stamp, transfer = rates(d)
        comm = max(5.0, val * 0.0005)
        tr = val * transfer
        return comm, tr, val * stamp

    def buy_fees(amt, d):
        _, transfer = rates(d)
        comm = max(5.0, amt * 0.0005)
        return comm, amt * transfer

    def max_qty(budget, price, code, d, sstep):
        step, minimum = lot_rule(code, sstep)
        qty = int(budget / (price * step)) * step
        while qty >= minimum:
            amt = qty * price; bcomm, btr = buy_fees(amt, d)
            if amt + bcomm + btr <= budget + 1e-9:
                break
            qty -= step
        return qty if qty >= minimum else 0

    for i in range(si, ei + 1):
        day = dates[i]
        is_review = day in review_set
        # ---- review: plan, schedule due sells, schedule buys at execution day ----
        if is_review:
            r = i
            shift = mode in ('delay_clock', 'delay_composite')
            e_day = next_td(day) if shift else day
            e = int(dates.searchsorted(e_day)) if e_day is not None else None
            within = e is not None and e <= ei
            # due check: delay_composite checks at original review r; others at execution day e
            due_day_i = r if mode == 'delay_composite' else (e if e is not None else r)
            due = {c for c, p in pos.items() if due_day_i - p['entry_i'] >= 20}
            if within:
                for c in sorted(due):
                    # preserve an earlier retry date; never push a pending retry into next week
                    sell_queue.setdefault(c, e)
            prev = r - 1
            equity_prior = cash + sum(p['qty'] * marks_ff[prev, p['j']] / p['base']
                                      for _, p in sorted(pos.items()))
            target = equity_prior / 2.0
            est_sale = 0.0
            if within:
                for c in sorted(due):
                    p = pos[c]; raw = cl[prev, p['j']] * fac[prev, p['j']] / p['base']
                    if np.isfinite(raw) and raw > 0:
                        val = p['qty'] * raw * (1 - slip)
                        comm, tr, st = sell_fees(val, dates[e])
                        est_sale += val - comm - tr - st
            plan_budget = min(target, cash + est_sale)
            n_empty = max(0, 2 - (len(pos) - len(due)))
            plans = []
            skip_unaff = 0; skip_unavail = 0; top_skip = []; skipped_rows = []
            if within and day in sig_by_date and n_empty > 0:
                g = sig_by_date[day]
                for rr in g.itertuples():
                    if len(plans) >= n_empty:
                        break
                    if rr.code in pos:
                        continue
                    j = int(rr.j); prev_close = cl[prev, j]; prev_v = v[prev, j]; prev_fac = fac[prev, j]
                    if not (np.isfinite(prev_close) and prev_close > 0 and np.isfinite(prev_v) and prev_v > 0
                            and np.isfinite(prev_fac) and prev_fac > 0):
                        skip_unavail += 1
                        if len(top_skip) < 5:
                            top_skip.append(f'{int(rr.rank)}:{rr.code}:unavailable')
                        if skip_unavail <= 2:
                            skipped_rows.append(dict(account=account, capital=capital, window=window, scenario=scenario,
                                                     signal_date=day, rank=int(rr.rank), code=rr.code, j=j,
                                                     status='skip_pre_unavailable', target=target, plan_budget=plan_budget,
                                                     est_price=np.nan, minlot_cost=np.nan, planned_qty=0))
                        continue
                    est_price = prev_close * (1 + slip)
                    # Signal-close budget estimate: do NOT cap at prior-day up, which is not
                    # the execution day's limit and would understate planned quantity.
                    step, minimum = lot_rule(rr.code, star_step)
                    need = minimum * est_price
                    bcomm, btr = buy_fees(need, dates[e])
                    need += bcomm + btr
                    if need > plan_budget + 1e-9:
                        skip_unaff += 1
                        if len(top_skip) < 5:
                            top_skip.append(f'{int(rr.rank)}:{rr.code}:unaffordable')
                        if skip_unaff <= 2:
                            skipped_rows.append(dict(account=account, capital=capital, window=window, scenario=scenario,
                                                     signal_date=day, rank=int(rr.rank), code=rr.code, j=j,
                                                     status='skip_pre_unaffordable', target=target, plan_budget=plan_budget,
                                                     est_price=est_price, minlot_cost=need, planned_qty=0))
                        continue
                    planned_qty = max_qty(plan_budget, est_price, rr.code, dates[e], star_step)
                    if planned_qty < minimum:
                        skip_unaff += 1
                        if len(top_skip) < 5:
                            top_skip.append(f'{int(rr.rank)}:{rr.code}:unaffordable')
                        continue
                    plan_seq += 1
                    p = dict(plan_id=plan_seq, account=account, capital=capital, window=window,
                             scenario=scenario, signal_date=day, rank=int(rr.rank), code=rr.code, j=j,
                             target=target, plan_budget=plan_budget, est_price=est_price, minlot_cost=need,
                             planned_qty=int(planned_qty), status='planned', exec_i=e)
                    plans.append(p); orders.append(p)
            orders.extend(skipped_rows)
            plan_stats.append(dict(account=account, capital=capital, window=window, scenario=scenario,
                                   signal_date=day, n_empty=n_empty, target=target, plan_budget=plan_budget,
                                   n_planned=len(plans), planned_qty_total=int(sum(p['planned_qty'] for p in plans)),
                                   skipped_unaffordable=skip_unaff, skipped_unavailable=skip_unavail,
                                   planned_ranks=';'.join(f"{p['rank']}:{p['code']}:{p['planned_qty']}" for p in plans),
                                   top_skipped=','.join(top_skip), due_count=len(due)))
            if within:
                for p in plans:
                    pending_buys.setdefault(e, []).append(p)
        # ---- sell first (including all daily retries) ----
        for c in sorted(list(sell_queue.keys())):
            if sell_queue[c] > i:
                continue
            p = pos[c]; j = p['j']
            ok = (np.isfinite(op[i, j]) and op[i, j] > 0 and np.isfinite(v[i, j]) and v[i, j] > 0
                  and np.isfinite(fac[i, j]) and fac[i, j] > 0 and np.isfinite(dn[i, j]) and dn[i, j] > 0
                  and op[i, j] > dn[i, j] + 0.0001)
            if not ok:
                attempts.append(dict(account=account, capital=capital, window=window, scenario=scenario,
                                     date=day, code=c, side='sell', status='blocked_limit_down_or_suspended',
                                     shares=p['qty'], retry_from_day=int(sell_queue[c])))
                continue
            price = max(dn[i, j], op[i, j] * (1 - slip))
            ratio = fac[i, j] / p['base']
            val = p['qty'] * price * ratio
            comm, tr, st = sell_fees(val, day)
            net = val - comm - tr - st
            cash += net
            pnl = net - p['buy_cost']
            holding_days = int(i - p['entry_i'])
            trades.append(dict(account=account, capital=capital, window=window, scenario=scenario,
                               date=day, code=c, j=j, side='sell', shares=p['qty'], price=price, ratio=ratio,
                               amount=val, commission=comm, transfer=tr, stamp=st, fee=comm + tr + st,
                               cash_after=cash, rank=p['rank'], pnl=pnl, entry_date=p['entry_date'],
                               entry_i=int(p['entry_i']), exit_i=int(i), holding_days=holding_days,
                               extra_days_vs_20=holding_days - 20, buy_plan_id=p['buy_plan_id'],
                               open_price=op[i, j], slip_cost=p['qty'] * max(op[i, j] - price, 0.0) * ratio))
            del pos[c]; del sell_queue[c]
        # ---- buys at execution day (after sells) ----
        for p in pending_buys.pop(i, []):
            if p.get('status') != 'planned':
                continue
            c = p['code']; j = p['j']
            if c in pos:
                p['status'] = 'cancelled_already_held'; continue
            if len(pos) >= 2:
                p['status'] = 'cancelled_no_free_slot'; continue
            ok = (np.isfinite(op[i, j]) and op[i, j] > 0 and np.isfinite(v[i, j]) and v[i, j] > 0
                  and np.isfinite(fac[i, j]) and fac[i, j] > 0 and np.isfinite(up[i, j]) and up[i, j] > 0
                  and op[i, j] < up[i, j] - 0.0001)
            if not ok:
                p['status'] = 'cancelled_open_limit_up_or_suspended'; continue
            price = min(up[i, j], op[i, j] * (1 + slip))
            budget = min(p['target'], cash)
            qty_open = max_qty(budget, price, c, day, star_step)
            # planned at signal close; gaps may only shrink, never increase the order quantity
            qty = min(qty_open, int(p['planned_qty']))
            step, minimum = lot_rule(c, star_step)
            qty = int(qty // step) * step
            if qty < minimum:
                p['status'] = 'cancelled_unaffordable_at_open'; continue
            amt = qty * price; bcomm, btr = buy_fees(amt, day); fee = bcomm + btr
            cash -= amt + fee
            assert cash >= -1e-6
            p['status'] = 'filled'; p['fill_qty'] = qty; p['fill_price'] = price
            pos[c] = dict(qty=qty, base=fac[i, j], entry_i=i, entry_date=day, j=j, rank=p['rank'],
                          buy_cost=amt + fee, buy_price=price, buy_plan_id=p['plan_id'])
            trades.append(dict(account=account, capital=capital, window=window, scenario=scenario,
                               date=day, code=c, j=j, side='buy', shares=qty, price=price, ratio=1.0,
                               amount=amt, commission=bcomm, transfer=btr, stamp=0.0, fee=fee,
                               cash_after=cash, rank=p['rank'], pnl=np.nan, entry_date=day,
                               entry_i=int(i), exit_i=np.nan, holding_days=np.nan, extra_days_vs_20=np.nan,
                               buy_plan_id=p['plan_id'], open_price=op[i, j],
                               slip_cost=qty * max(price - op[i, j], 0.0)))
        # ---- close valuation ----
        invested = 0.0; stale = 0; stale_val = 0.0
        for c, p in sorted(pos.items()):
            j = p['j']; mv = p['qty'] * marks_ff[i, j] / p['base'] if np.isfinite(marks_ff[i, j]) else 0.0
            invested += mv
            if not np.isfinite(marks[i, j]):
                stale += 1; stale_val += mv
            if collect_holdings:
                holdings.append(dict(account=account, capital=capital, window=window, scenario=scenario,
                                     date=day, code=c, shares=p['qty'], base_fac=p['base'], value=mv,
                                     weight=np.nan, entry_date=p['entry_date'], rank=p['rank']))
        eq = cash + invested
        ledger.append(dict(account=account, capital=capital, window=window, scenario=scenario,
                           date=day, value=eq, cash=cash, invested=invested, n_pos=len(pos),
                           cash_weight=(cash / eq) if eq > 0 else np.nan,
                           stale_count=stale, stale_value=stale_val))
    final_pos = [dict(account=account, capital=capital, window=window, scenario=scenario,
                      code=c, j=p['j'], shares=p['qty'], base_fac=p['base'], entry_date=p['entry_date'],
                      buy_cost=p['buy_cost'], rank=p['rank'], buy_plan_id=p['buy_plan_id'],
                      market_value=p['qty'] * marks_ff[ei, p['j']] / p['base'] if np.isfinite(marks_ff[ei, p['j']]) else 0.0)
                 for c, p in sorted(pos.items())]
    return (pd.DataFrame(ledger), pd.DataFrame(trades), pd.DataFrame(orders), pd.DataFrame(attempts),
            pd.DataFrame(final_pos), pd.DataFrame(holdings), pd.DataFrame(plan_stats))
