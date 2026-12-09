"""Independent monthly paper accounts for a saved red-dividend signal."""
from pathlib import Path

import numpy as np
import pandas as pd

from etf_dividend_shadow import PROXIES
from etf_frozen_tracking import rebalance
from etf_review_candidate import weekly_exits

FEES = {'commission': .0005, 'minimum_commission': 5.}
QUOTE_COLUMNS = ['date', 'ts_code', 'close', 'adj_close', 'adj_factor']


def evaluate_month(snapshot, quotes, calendar, latest, dividends):
    entry = pd.Timestamp(snapshot['planned_entry'])
    if latest < entry:
        return {'status': '等待计划入场日的完整收盘价', 'date': str(latest.date())}
    stop = next(day for day in calendar if day.to_period('M') > entry.to_period('M'))
    end = min(stop, latest)
    days = calendar[(calendar >= entry) & (calendar <= end)]
    if not len(days) or days[0] != entry or days[-1] != end:
        raise ValueError('影子账户缺少应有的成交交易日')
    adjusted = quotes.pivot(index='date', columns='ts_code', values='adj_close')
    close = quotes.pivot(index='date', columns='ts_code', values='close')
    factor = quotes.pivot(index='date', columns='ts_code', values='adj_factor')
    rows = []
    for version, tracks in snapshot['tracks'].items():
        for track, model in tracks.items():
            code = None if model == 'CASH' else model['code']
            exit_day = stop
            if code and model['weekly_exit_ready']:
                target = {**model, 'target_weight': 1.}
                exits = weekly_exits({'branch': 'industry', 'targets': [target]}, adjusted,
                                     calendar, entry, stop, latest)
                exit_day = min([stop, *exits])
            for initial in (10000, 100000):
                cash = float(initial)
                positions = {}
                pending = []
                trades = []
                nav = []
                for day in days:
                    if positions:
                        ex = dividends[dividends.ts_code.eq(code) & dividends.ex.eq(day)]
                        index = factor.index.get_loc(day)
                        previous = factor.iloc[index-1][code]
                        current = factor.at[day, code]
                        if not (np.isfinite(previous) and np.isfinite(current)):
                            raise ValueError(f'{code} 缺少连续复权因子，暂缓记账')
                        if not np.isclose(previous, current, rtol=0, atol=1e-9) and len(ex) != 1:
                            raise ValueError(f'{code} {day.date()} 复权变化待核对')
                        if len(ex) > 1:
                            raise ValueError(f'{code} {day.date()} 分红记录待核对')
                        pending.extend((x.pay, float(x.div_cash)*positions[code]) for x in ex.itertuples())
                    cash += sum(value for due, value in pending if due <= day)
                    pending = [(due, value) for due, value in pending if due > day]
                    if code and day in (entry, exit_day):
                        cash, positions, filled = rebalance(cash, positions, close.loc[day].to_dict(),
                                                            {code: 1.} if day == entry else {}, FEES)
                        trades.extend(dict(date=str(day.date()), **fill) for fill in filled)
                    value = cash + sum(value for _, value in pending)
                    if positions:
                        price = close.at[day, code]
                        if not np.isfinite(price) or price <= 0:
                            raise ValueError(f'{code} {day.date()} 缺少真实收盘价')
                        value += price * positions[code]
                    nav.append(dict(date=str(day.date()), value=float(value), cash=float(cash)))
                buy = next((x for x in trades if x['shares'] > 0), None)
                rows.append(dict(version=version, track=track, capital=initial, code=code or 'CASH',
                                 shares=positions.get(code, 0), final=nav[-1]['value'], cash=nav[-1]['cash'],
                                 net_return=nav[-1]['value']/initial-1,
                                 planned_exit=str(exit_day.date()) if code and positions else None,
                                 entry_utilization=buy['shares']*buy['price']/initial if buy else 0.,
                                 trades=trades, nav=nav))
    return {'status': '模拟记账', 'date': str(end.date()), 'closed': end == stop, 'accounts': rows}


def load_quotes(root: Path, snapshot, calendar, latest, panel, fetch_day):
    entry = pd.Timestamp(snapshot['planned_entry'])
    if latest < entry:
        return pd.DataFrame(columns=QUOTE_COLUMNS)
    stop = next(day for day in calendar if day.to_period('M') > entry.to_period('M'))
    codes = {value['code'] for tracks in snapshot['tracks'].values() for value in tracks.values() if value != 'CASH'}
    if not codes:
        return pd.DataFrame(columns=QUOTE_COLUMNS)
    store = root / 'data/etf_full_history_2010/daily'
    cache = root / 'data/etf_daily_updates'
    required = codes | set(PROXIES)
    through = min(stop, latest)
    frames = [pd.read_parquet(store/f'{code}.parquet', columns=QUOTE_COLUMNS)
              for code in required if (store/f'{code}.parquet').exists()]
    outer = cache/'expanded_cash'
    frames.extend(pd.read_parquet(path, columns=QUOTE_COLUMNS)
                  for path in sorted(outer.glob('*.parquet')))
    frames.append(panel[QUOTE_COLUMNS])
    combined = pd.concat(frames, ignore_index=True)
    combined = combined[combined.ts_code.isin(required) & combined.date.le(through)]
    combined = combined.drop_duplicates(['date', 'ts_code'], keep='last')
    for day in calendar[(calendar >= entry) & (calendar <= through)]:
        existing = combined.loc[combined.date.eq(day), 'ts_code']
        missing = required - set(existing)
        if missing:
            official = fetch_day(day)
            add = official.loc[official.ts_code.isin(missing), QUOTE_COLUMNS]
            if not missing.issubset(add.ts_code):
                raise ValueError(f'{day.date()} 红利影子行情未齐')
            combined = pd.concat([combined, add], ignore_index=True)
    return combined


def load_dividends(root):
    table = pd.read_parquet(root/'data/etf_full_history_2010/dividends.parquet')
    for raw, field in [('ex_date', 'ex'), ('pay_date', 'pay')]:
        table[field] = pd.to_datetime(table[raw].astype(str).str[:8], format='%Y%m%d', errors='coerce')
    return table[['ts_code','ex','pay','div_cash']].dropna().drop_duplicates()
