"""Check whether the proposed shock and fee claims match the archived evidence."""
from pathlib import Path
import json
import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT/'research/results'
OUT = RESULTS/'audit_gemini_defense_and_cost_results'
RUNS = RESULTS/'research_gold_weak_sizing_results'


def main():
    OUT.mkdir(exist_ok=True)
    fees = json.loads((ROOT/'etf_fee_policy.json').read_text())
    rate, minimum = (fees[key] for key in ('commission_rate_each_side', 'minimum_commission_cny_per_order'))
    floor = minimum/rate
    ledger = []
    for name in ('黄金防守', '红利接力'):
        for window in ('2020起', '2026年初', '2026六月起'):
            for capital in (10000,100000):
                folder = RUNS/f'{name}_{window}_1_原仓位_{capital}'
                t = pd.read_parquet(folder/'trades.parquet')
                if t.empty:
                    ledger.append(dict(strategy=name,window=window,capital=capital,orders=0,
                                       under_10000=0,under_33333=0,amount_total=0,fees=0,floor_extra=0))
                    continue
                amount = t.signed_shares.abs()*t.price_or_action_cash
                assert np.allclose(t.fee, np.maximum(minimum, amount*rate))
                ledger.append(dict(strategy=name,window=window,capital=capital,orders=len(t),
                                   under_10000=int(amount.lt(floor).sum()),under_33333=int(amount.lt(33333.33).sum()),
                                   order_median=amount.median(), amount_total=amount.sum(),fees=t.fee.sum(),
                                   floor_extra=(t.fee-amount*rate).sum(),effective_bp=t.fee.sum()/amount.sum()*10000))
    pd.DataFrame(ledger).to_csv(OUT/'实际成交最低佣金审计.csv',index=False,encoding='utf-8-sig')
    e = pd.read_csv(RESULTS/'audit_flow_confirmation_timing_results/events.csv',parse_dates=['shock'])
    assert len(e)==49
    hold = pd.read_parquet(RUNS/'黄金防守_2020起_1_原仓位_10000'/'holdings.parquet')
    month = hold.entry.dt.to_period('M')
    baskets = hold.groupby(month).code.agg(set)
    e['gold_defense_basket_month'] = e.shock.dt.to_period('M').map(baskets.map(len)).ge(2)
    assert np.allclose(e.confirmed-e.early,e.delay_effect+e.selection_effect)
    pairs = pd.read_csv(RESULTS/'diagnose_archived_exit_shapes_results/paired_events.csv',parse_dates=['signal'])
    month_baskets = pairs.signal.dt.to_period('M').map(baskets)
    pairs['both_in_gold_defense'] = [
        isinstance(group, set) and first in group and second in group
        for group, first, second in zip(month_baskets,pairs.first_code,pairs.second_code,strict=True)]
    pairs = pairs[pairs.high_breadth_month].copy()
    stats = []
    for kind, subset in pairs.groupby('kind'):
        for label,g in [('归档高广度代表',subset),('两只均在黄金防守当月目标',subset[subset.both_in_gold_defense])]:
            weekly = g.groupby('signal').difference.mean()
            stats.append(dict(kind=kind,scope=label,pairs=len(g),weeks=len(weekly),
                              weekly_mean=weekly.mean(),positive_weeks=int(weekly.gt(0).sum())))
    pd.DataFrame(stats).to_csv(OUT/'高广度配对迁移审计.csv',index=False,encoding='utf-8-sig')
    e.groupby('gold_defense_basket_month').agg(events=('shock','size'), first=('shock','min'),
                                              last=('shock','max'), delay=('delay_effect','mean'),
                                              selection=('selection_effect','mean')).to_csv(
        OUT/'49次反弹事件与黄金防守行业月份交集.csv',encoding='utf-8-sig')


if __name__=='__main__':
    main()
