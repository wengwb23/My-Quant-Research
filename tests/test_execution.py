"""Synthetic prices only. Run from the repository root."""
import unittest

import numpy as np
import pandas as pd

from src.task74_engine import run_account


def simulate(prices, code="000001.SZ", delay="base"):
    dates = pd.bdate_range("2024-01-05", periods=31)
    flat = np.full((len(dates), 1), 10.)
    opening = flat.copy()
    opening[1, 0] = prices
    quotes = dict(op=opening, cl=flat, up=flat * 1.1, dn=flat * .9,
                  fac=flat / 10, v=flat, codes=[code])
    signal = pd.DataFrame([dict(account="D", date=dates[1], code=code, j=0, rank=1)])
    return run_account(signal, dates, quotes, "D", 10000, dates[1], dates[-1], mode=delay)


class ExecutionTest(unittest.TestCase):
    def test_limit_up(self):
        ledger, trades, *_ = simulate(11.)
        self.assertTrue(trades.empty)
        self.assertTrue((ledger.value == 10000).all())

    def test_no_upsize_and_minimum_fee(self):
        _, trades, *_ = simulate(9.1)
        self.assertEqual(trades.iloc[0].shares, 400)
        self.assertEqual(trades.iloc[0].commission, 5)
        self.assertEqual(trades.iloc[-1].holding_days, 20)

    def test_shifted_clock(self):
        _, trades, *_ = simulate(10., delay="delay_clock")
        self.assertEqual(trades.iloc[-1].holding_days, 20)

    def test_star_step(self):
        _, trades, *_ = simulate(10., code="688001.SH")
        self.assertEqual(trades.iloc[0].shares, 498)
