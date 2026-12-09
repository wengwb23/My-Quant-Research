"""Adverse fill prices for research accounts with close-valued target sizing."""
from math import isfinite


def rebalance_with_slippage(cash, positions, prices, targets, fees, bps, *, free_codes=()):
    positions = positions.copy()
    codes = positions.keys() | targets.keys()
    if any(not isfinite(prices.get(code, float('nan'))) or prices[code] <= 0 for code in codes):
        raise ValueError('Missing genuine execution close; slippage test blocked')
    equity = cash + sum(shares * prices[code] for code, shares in positions.items())
    desired = {code: int(equity * weight / prices[code] / 100 + 1e-10) * 100
               for code, weight in targets.items()}
    fills = []
    slip = bps / 10000

    def commission(code, value):
        return 0. if code in free_codes else max(fees['minimum_commission'], value * fees['commission'])

    def fill(code, shares, price):
        nonlocal cash
        fee = commission(code, abs(shares) * price)
        cash -= shares * price + fee
        positions[code] = positions.get(code, 0) + shares
        fills.append(dict(code=code, shares=shares, price=price, commission=fee, stamp_duty=0.))

    for code in sorted(positions):
        change = desired.get(code, 0) - positions[code]
        if change < 0:
            fill(code, change, float(prices[code] * (1 - slip)))
    for code in sorted(targets):
        price = float(prices[code] * (1 + slip))
        shares = ((desired[code] - positions.get(code, 0)) // 100) * 100
        while shares > 0 and shares * price + commission(code, shares * price) > cash + 1e-8:
            shares -= 100
        if shares > 0:
            fill(code, shares, price)
    if cash < -1e-6:
        raise ValueError('Slippage simulation produced negative cash')
    return cash, {code: shares for code, shares in positions.items() if shares}, fills
