"""Prospective paired comparison of the two frozen ETF weighting schedules."""

# Shared project locations and imports, independent of the script folder.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_root = getattr(_layout_sys.modules.get('project_paths'), 'ROOT', None)
if _layout_root is None:
    _layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '_generated.py')).resolve()
    _layout_root = next(p for p in _layout_file.parents if (p / 'project_paths.py').is_file())
if str(_layout_root) not in _layout_sys.path:
    _layout_sys.path.insert(0, str(_layout_root))
from project_paths import ROOT as PROJECT_ROOT, source_path

import json
import math
from pathlib import Path
import pandas as pd
from etf_strategy_weights import RANK_WEIGHTS, RANK_WEIGHTS_5

CAPITAL = 100_000
FROZEN_ON = pd.Timestamp('2026-11-10')
WEIGHTS = {'2.5': RANK_WEIGHTS, '5': RANK_WEIGHTS_5}
POLICY = (PROJECT_ROOT / 'etf_fee_policy.json')


def track(target, panel, opens, latest, output, atomic_json, observed_at):
    """Register a live signal before entry. Settle only when both close quotes exist."""
    folder = output / 'tilt_shadow'
    signal = pd.Timestamp(target['signal_date'])
    entry = pd.Timestamp(target['entry_date'])
    future = opens[opens.to_period('M') == entry.to_period('M') + 1]
    path = folder / f'{signal:%Y%m%d}.json'
    if (signal > FROZEN_ON and latest < entry and observed_at < entry + pd.Timedelta(hours=15) and len(future)
            and target['branch'] == 'persistent_strength'
            and target.get('coverage_expansion', {}).get('active_for_signal') and not path.exists()):
        policy = json.loads(POLICY.read_text(encoding='utf-8-sig'))
        atomic_json(path, dict(signal_date=str(signal.date()), entry_date=str(entry.date()),
                              exit_date=str(future[0].date()), codes=[x['code'] for x in target['targets']],
                              weights=WEIGHTS, breadth=target['breadth'], capital=CAPITAL,
                              commission=policy['commission_rate_each_side'],
                              minimum=policy['minimum_commission_cny_per_order'],
                              sell_tax=policy['strategy_simulated_sell_stamp_duty_rate'],
                              status='pending'))
    records = []
    for path in sorted(folder.glob('*.json')):
        row = json.loads(path.read_text(encoding='utf8'))
        start, end = pd.Timestamp(row['entry_date']), pd.Timestamp(row['exit_date'])
        if row['status'] == 'pending' and end <= latest:
            q = panel[panel.date.isin([start,end]) & panel.ts_code.isin(row['codes'])]
            px = q.pivot(index='date',columns='ts_code',values=['close','adj_close'])
            px = px.reindex(index=[start,end],columns=pd.MultiIndex.from_product([['close','adj_close'],row['codes']]))
            if px.gt(0).all().all():
                row['net_returns'] = {key: net_return(row, px, weights, start, end)
                                      for key,weights in row['weights'].items()}
                row['net_difference'] = row['net_returns']['5'] - row['net_returns']['2.5']
                row['status'] = 'settled'
                atomic_json(path,row)
        records.append(row)
    return records


def net_return(row, px, weights, start, end):
    cash = row['capital']
    proceeds = 0.
    def fee(amount):
        return max(row['minimum'], amount*row['commission']) if amount else 0.
    for code,weight in zip(row['codes'],weights,strict=True):
        price = px.at[start,('close',code)]
        lots = math.floor(row['capital']*weight/price/100)
        while lots and lots*100*price+fee(lots*100*price)>cash:
            lots -= 1
        amount = lots*100*price
        cash -= amount+fee(amount)
        # Total-return equivalent proceeds. Corporate actions are reflected in adjusted prices.
        value = amount*px.at[end,('adj_close',code)]/px.at[start,('adj_close',code)]
        proceeds += value-fee(value)-value*row['sell_tax']
    return (cash+proceeds)/row['capital']-1
