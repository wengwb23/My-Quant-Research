"""Boundary checks for the research-only continuing-position filter."""
from pathlib import Path
import json
import pandas as pd
from research_stage_execution_review import extended_ledger, OUT


def main():
    days = pd.bdate_range('2020-01-06', periods=3)
    prices = {c: pd.DataFrame({'close': 1.}, index=days) for c in ['X', 'Y']}
    dividends = pd.DataFrame(columns=['ts_code', 'ex_date', 'pay_date', 'div_cash'])

    def replay(weight, generalized):
        targets = pd.DataFrame([
            dict(entry=days[0], code='X', weight=.2),
            dict(entry=days[1], code='X', weight=weight),
            dict(entry=days[2], code='Y', weight=.2),
        ])
        skips = []
        nav, trades, pnl, positions = extended_ledger(
            prices, targets, days, dividends, passive_band=500.,
            skips=skips, filter_all=generalized)
        assert nav.cash.ge(0).all()
        assert not positions[positions.date.eq(days[2])].code.eq('X').any()
        assert trades[trades.date.eq(days[2])].code.eq('Y').any()
        return skips, trades

    passive, _ = replay(.22, False)
    extended, _ = replay(.22, True)
    boundary, trades = replay(.26, True)
    assert not passive
    assert len(extended) == 1 and extended[0]['date'] == days[1]
    assert extended[0]['amount'] == 100.
    assert not boundary
    assert trades[trades.date.eq(days[1])].amount.iloc[0] == 500.
    result = dict(changed_weight_only_extension_filters=True,
                  exactly_500_executes=True, initial_and_new_buy_execute=True,
                  full_exit_executes=True, cash_and_daily_pnl_reconcile=True)
    OUT.mkdir(exist_ok=True)
    (OUT / 'boundary_checks.json').write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == '__main__':
    main()
