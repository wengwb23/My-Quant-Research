"""Gold/cash defense and weekly double-weak exits for the review dashboard."""
import numpy as np
import pandas as pd


def gold_universe(store):
    catalog = pd.read_parquet(store / 'catalog.parquet').set_index('ts_code')
    return catalog[catalog.name.str.contains('黄金ETF|上海金ETF', na=False)]


def gold_history(store, cache, gold, latest, api):
    """Keep a separate price cache so gold data cannot modify the S001 universe."""
    history = []
    for code, record in gold.iterrows():
        path = store / 'daily' / f'{code}.parquet'
        listed = pd.to_datetime(str(record.list_date), errors='coerce')
        ended = pd.to_datetime(str(record.delist_date), errors='coerce')
        if pd.isna(listed) or listed > latest:
            continue
        old = pd.read_parquet(path) if path.exists() else pd.DataFrame()
        cached = cache / f'{code}.parquet'
        if cached.exists():
            old = pd.concat([old, pd.read_parquet(cached)], ignore_index=True)
        through = min(latest, ended) if pd.notna(ended) else latest
        start = listed if old.empty else pd.Timestamp(old.date.max()) + pd.Timedelta(days=1)
        if start <= through and api is not None:
            query = dict(ts_code=code, start_date=start.strftime('%Y%m%d'), end_date=through.strftime('%Y%m%d'))
            try:
                prices = api.query('fund_daily', **query)
                adj = api.query('fund_adj', **query) if not prices.empty else None
            except Exception as exc:
                raise RuntimeError(f'{code} 黄金行情更新失败：{exc}') from exc
            if not prices.empty:
                new = prices.merge(adj[['trade_date', 'adj_factor']], on='trade_date', validate='one_to_one')
                if len(new) != len(prices) or not (new.close.gt(0) & new.adj_factor.gt(0)).all():
                    raise ValueError(f'{code} 黄金复权行情缺失')
                new['date'] = pd.to_datetime(new.trade_date, format='%Y%m%d')
                new['adj_close'] = new.close * new.adj_factor
                old = pd.concat([old, new], ignore_index=True).drop_duplicates('date', keep='last')
                cache.mkdir(parents=True, exist_ok=True)
                temporary = cached.with_suffix('.tmp')
                old.to_parquet(temporary, index=False)
                temporary.replace(cached)
        if not old.empty:
            old['date'] = pd.to_datetime(old.date)
            history.append(old[old.date.le(latest)].drop_duplicates('date', keep='last'))
    if not history:
        raise ValueError('黄金ETF历史行情不可用')
    return pd.concat(history, ignore_index=True)


def candidate_target(original, panel, gold):
    if original['branch'] == 'persistent_strength':
        return {**original, 'branch': 'industry'}
    signal = pd.Timestamp(original['signal_date'])
    code, return20, return60 = gold_signal(panel, gold, signal)
    active = return20 > 0 and return60 > 0
    return {**original, 'branch': 'gold' if active else 'cash',
            'targets': [{'code': code, 'name': gold.at[code, 'name'], 'target_weight': 1.0}] if active else []}


def e007_weights(candidate):
    if candidate['branch'] != 'industry':
        return candidate
    return {**candidate, 'targets': [dict(row, target_weight=.5) for row in candidate['targets'][:2]]}


def e007_target(original, panel, gold):
    return e007_weights(candidate_target(original, panel, gold))


def e007_gold_exit(close, calendar, entry, latest):
    """Return the first confirmed gold exit's signal and execution dates, if any."""
    for i in range(calendar.searchsorted(entry), len(calendar)-1):
        day, due = calendar[i:i+2]
        if day > latest or due.to_period('M') != entry.to_period('M'):
            break
        if due.to_period('W') == day.to_period('W') or i < 20:
            continue
        recent = close.reindex(calendar[i-20:i+1])
        if not recent.gt(0).all():
            continue
        changes = np.log(recent).diff().dropna()
        if changes.iloc[:15].sum() < 0 and changes.iloc[-5:].sum() < 0:
            return day, due
    return None


def e007_gold_plans(model, panel, calendar, entry, latest):
    if model['branch'] == 'gold':
        code = model['targets'][0]['code']
        close = panel.loc[panel.ts_code.eq(code)].set_index('date').adj_close
        exit_dates = e007_gold_exit(close, calendar, entry, latest)
        if exit_dates:
            yield *exit_dates, []


def gold_signal(panel, gold, signal):
    dates = pd.DatetimeIndex(panel.loc[panel.date.le(signal), 'date'].unique()).sort_values()[-61:]
    eligible = []
    for code, quotes in panel.loc[panel.ts_code.isin(gold.index) & panel.date.isin(dates)].groupby('ts_code'):
        listed = pd.to_datetime(str(gold.at[code, 'list_date']), errors='coerce')
        ended = pd.to_datetime(str(gold.at[code, 'delist_date']), errors='coerce')
        if pd.isna(listed) or listed > signal or (pd.notna(ended) and ended <= signal):
            continue
        window = quotes.set_index('date').reindex(dates)
        recent = window.tail(20)
        if len(window) == 61 and (recent.close.gt(0) & recent.vol.gt(0) & recent.amount.notna()).all():
            eligible.append((float(recent.amount.mean()), code, window.adj_close))
    if not eligible:
        raise ValueError('黄金ETF缺少完整行情，无法确认黄金或现金分支')
    _, code, prices = min(eligible, key=lambda row: (-row[0], row[1]))
    if not prices.iloc[[0, 40, 60]].gt(0).all():
        raise ValueError(f'{code} 缺少黄金趋势所需报价')
    return code, prices.iloc[-1] / prices.iloc[40] - 1, prices.iloc[-1] / prices.iloc[0] - 1


def weekly_exits(target, adj, calendar, entry, stop, latest):
    """Map execution sessions to confirmed exit signals, including the next published session."""
    if target['branch'] != 'industry' and not target.get('research_weekly_exit',False):
        return {}
    calendar = pd.DatetimeIndex(calendar)
    checkpoints = calendar[(calendar >= entry) & (calendar <= latest) & (calendar < stop)]
    exits = {}
    active = {row['code']: row for row in target['targets']}
    for signal in checkpoints:
        next_index = calendar.searchsorted(signal, side='right')
        if next_index == len(calendar):
            continue
        due = calendar[next_index]
        if due.to_period('W') == signal.to_period('W') or due >= stop:
            continue
        prices = adj.reindex(calendar[calendar <= signal][-61:])
        log_returns = np.log(prices.where(prices.gt(0))).diff().iloc[1:]
        market = log_returns['510300.SH']
        size = log_returns['510500.SH'] - market
        for code, row in list(active.items()):
            residual = log_returns[code] - row['beta_market'] * market - row['beta_size'] * size
            recent = residual.tail(20)
            if residual.count() >= 50 and residual.std() > 0 and recent.notna().sum() == 20:
                if recent.iloc[:15].sum() < 0 and recent.iloc[15:].sum() < 0:
                    exits.setdefault(due, []).append(code)
                    del active[code]
    return exits
