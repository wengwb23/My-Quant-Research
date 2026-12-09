"""Change E007 weights only, and size execution savings from frozen order notionals."""
import json

import pandas as pd
from threadpoolctl import threadpool_limits

from research_s003_dividend_diversification import ROOT, load_data
from etf_personal_backtest import ensure
from etf_review_candidate import e007_gold_plans, e007_target


OUT = ROOT / 'research/results/research_e007_execution_weights'


def inverse_vol(raw, panel, gold):
    model = e007_target(raw, panel, gold)
    if model['branch'] != 'industry':
        return model
    first, second = model['targets']
    a, b = first['vol20'], second['vol20']
    if min(a, b) <= 0:
        raise ValueError('已选行业缺少正的20日波动率')
    return {**model, 'targets': [dict(first, target_weight=b/(a+b)),
                                 dict(second, target_weight=a/(a+b))]}


def save(rows, name):
    pd.DataFrame(rows).to_csv(OUT/name, index=False, encoding='utf-8-sig')


def run():
    _, panel, gold, calendar, latest = load_data()
    calendar = calendar[calendar >= panel.date.min()]
    OUT.mkdir(parents=True, exist_ok=True)
    windows = {'long': pd.Timestamp('2020-01-01'),
               **{f'{n}y': latest-pd.DateOffset(years=n) for n in (5, 3, 1)},
               'june': pd.Timestamp('2026-06-01')}
    rows, execution, year, september, weight_rows = [], [], [], [], []
    signals = {}
    for window, start in windows.items():
        for capital in (10000, 100000):
            for name, transform in [('equal', e007_target), ('inverse_vol', inverse_vol)]:
                folder = OUT/'ledgers'/f'{window}_{capital}_{name}'
                stats = ensure(panel, latest, gold=gold, calendar=calendar, capital=capital, start=start,
                               signals=signals, research_output=folder, target_transform=transform,
                               additional_plans=e007_gold_plans)
                rows.append(dict(window=window, sizing=name, **stats))
                save(rows, '双本金回测.csv')
                if window == 'long':
                    nav = pd.read_parquet(folder/'daily_nav.parquet').set_index('date').value
                    annual = nav.groupby(nav.index.year).last()
                    for y, value in (annual/annual.shift(fill_value=capital)-1).items():
                        year.append(dict(capital=capital, sizing=name, year=y, net_return=value))
                    month = nav.loc['2025-09']
                    september.append(dict(capital=capital, sizing=name,
                                          month_return=month.iloc[-1]/nav.loc[:'2025-08'].iloc[-1]-1,
                                          month_drawdown=(month/month.cummax()-1).min(),
                                          worst_5_sessions=(nav/nav.shift(5)-1).loc['2025-09'].min()))
                    if name == 'equal':
                        fills = pd.read_parquet(folder/'trades.parquet')
                        fills = fills[fills.event.eq('trade')].copy()
                        notional = (fills.signed_shares.abs()*fills.price_or_action_cash).sum()
                        execution.append(dict(capital=capital, trades=len(fills), notional=notional,
                                              total_5bp=notional*.0005, total_10bp=notional*.001))
    for date, signal in sorted(signals.items()):
        if signal['branch'] == 'persistent_strength':
            picks = inverse_vol(signal, panel, gold)['targets']
            weight_rows.append(dict(signal=date, first=picks[0]['code'], second=picks[1]['code'],
                                    first_vol=picks[0]['vol20'], second_vol=picks[1]['vol20'],
                                    first_weight=picks[0]['target_weight']))
    save(execution, '成交额与滑点敏感度.csv')
    save(year, '连续账户逐年净收益.csv')
    save(september, '2025年9月检验.csv')
    save(weight_rows, '高广度权重.csv')
    (OUT/'coverage.json').write_text(json.dumps(dict(latest=str(latest.date()), quotes=panel.ts_code.nunique(),
                                                     industry_signals=len(weight_rows))), encoding='utf-8')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
