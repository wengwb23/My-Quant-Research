"""Compare same-capital E007, cash reserve and US ETF sleeves."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from etf_personal_backtest import HISTORICAL_SPLITS, ensure
from etf_review_candidate import e007_gold_plans, e007_target
from project_paths import ROOT
from research_crossborder_independent import VERIFIED_SPLITS, archive, catalog, liquidity_picks
from research_e007_treasury_budget import load_ledger, metrics
from research_s003_dividend_diversification import load_data
from research_us_broad_baselines import ARMS, CAPITALS, case_windows, run_case


OUT = ROOT / "research/results/research_e007_us_budget"
SLEEVE_WEIGHT = .25
SLIPPAGE = (0, 10)


def replay_core(panel, dates, gold, signals, start, end, capital, bps, folder):
    ensure(
        panel, end, calendar=dates, gold=gold, capital=capital, start=start,
        signals=signals, research_output=folder, target_transform=e007_target,
        additional_plans=e007_gold_plans, slippage_bps=bps,
    )
    return load_ledger(folder)


def benchmarks(core_panel, dates):
    rates = pd.concat([
        pd.read_parquet(ROOT / "data/china_cgb_1y.parquet"),
        pd.read_parquet(ROOT / "etf_dashboard_backtest_results/rates.parquet"),
    ]).drop_duplicates("date", keep="last")
    known = pd.merge_asof(
        pd.DataFrame({"date": dates}), rates.sort_values("date"), on="date",
        direction="backward", tolerance=pd.Timedelta(days=14),
    ).set_index("date").yield_pct
    rf = (1 + known.shift() / 100) ** (1 / 252) - 1
    market = core_panel.loc[core_panel.ts_code.eq("510300.SH")].set_index("date")
    return rf, market.adj_close.sort_index().pct_change(fill_method=None)


def portfolio_metrics(nav, trades, capital, rf, market):
    stat = metrics(nav, trades, capital, rf, market)
    values = np.r_[capital, nav.to_numpy()]
    path = values / np.maximum.accumulate(values) - 1
    trough = int(path.argmin())
    peak = int(np.flatnonzero(values[:trough + 1] == values[:trough + 1].max())[-1])
    repair = np.flatnonzero(values[trough + 1:] >= values[peak])
    stat.update(
        peak_date=str(nav.index[max(0, peak - 1)].date()), trough_date=str(nav.index[max(0, trough - 1)].date()),
        repair_date=str(nav.index[trough + repair[0]].date()) if len(repair) else None,
        peak_to_trough_sessions=trough - peak,
    )
    if not trades.empty:
        first_fill = trades.date.min()
        stat.update(first_fill=str(first_fill.date()), rebalances=int(trades.date.nunique() - 1))
    return stat


def validate_core(capital, latest, account):
    path = ROOT / f"etf_personal_backtest_results/20200101_e007_{capital}/daily_nav.parquet"
    cached = pd.read_parquet(path).set_index("date").loc[:latest]
    if not account.index.equals(cached.index) or not np.allclose(account.value, cached.value, atol=.01, rtol=0):
        raise ValueError(f"Independent E007 replay differs from the frozen dashboard account for {capital}")


def portfolio_set(full, core, cash_budget, us_accounts):
    portfolios = {"E007_100": (full[0].value, full[1]), "E007_75_CASH_25": (core[0].value + cash_budget, core[1])}
    for arm, (nav, trades) in us_accounts.items():
        if not core[0].index.equals(nav.index) or nav.cash.min() < -1e-7:
            raise ValueError("Sleeves have different sessions or an invalid cash balance")
        portfolios[f"E007_75_{arm}_25"] = (core[0].value + nav.value, pd.concat([core[1], trades], ignore_index=True))
    if not full[0].index.equals(core[0].index):
        raise ValueError("Core control and comparison have different sessions")
    return portfolios


def main():
    OUT.mkdir(exist_ok=True)
    _, full_panel, gold, dates, core_latest = load_data()
    universe = catalog().loc[lambda x: x.group.isin({"NDX", "SPX"})]
    us_panel, _ = archive(universe)
    reports = us_panel.groupby("ts_code").date.max()
    latest = min(core_latest, reports.min())
    core_start = pd.Timestamp("2020-01-01")
    shared = dates[(dates >= us_panel.date.min()) & (dates <= latest)]
    assert shared[-1] == latest and len(reports) == len(universe) + 1
    picks, _ = liquidity_picks(universe, us_panel, shared)
    rf, market = benchmarks(full_panel, dates)
    rows, detailed, june, allocations = [], [], [], []
    with TemporaryDirectory() as temporary, patch.dict(HISTORICAL_SPLITS, VERIFIED_SPLITS):
        temp = Path(temporary)
        signals = {}
        replay_core(full_panel, dates, gold, signals, core_start, latest, CAPITALS[0], 0, temp / "prime")
        codes = {
            target["code"] for signal in signals.values() if signal["branch"] == "persistent_strength"
            for target in signal["targets"][:2]
        }
        panel = full_panel.loc[full_panel.ts_code.isin(codes | set(gold.index) | {"510300.SH", "510500.SH"})].copy()
        for kind, label, start, end_limit in case_windows(latest):
            # Frozen E007 research and stored daily ledger begin in 2020.
            if kind == "long":
                continue
            end = shared[shared <= end_limit][-1]
            for capital in CAPITALS:
                cash_budget = capital * SLEEVE_WEIGHT
                for bps in SLIPPAGE:
                    tag = dict(window=kind, case=label, capital=capital, bps=bps)
                    path = temp / f"{label}_{capital}_{bps}"
                    full = replay_core(panel, dates, gold, signals, start, end, capital, bps, path / "full")
                    core = replay_core(panel, dates, gold, signals, start, end, capital - cash_budget, bps, path / "core")
                    if kind == "since2020" and bps == 0:
                        validate_core(capital, latest, full[0])
                    us_accounts = {}
                    for arm in ARMS:
                        _, nav, trades = run_case(us_panel, shared, picks, arm, start, end, cash_budget, bps, path / arm)
                        us_accounts[arm] = nav, trades
                        exposure = nav.value - nav.cash - nav.receivable
                        combined = core[0].value + nav.value
                        allocations.append({
                            **tag, "arm": arm, "us_budget": cash_budget,
                            "mean_us_total_exposure": exposure.div(combined).mean(),
                            "terminal_us_budget_share": nav.value.iloc[-1] / combined.iloc[-1],
                            "mean_us_sleeve_cash_share": nav.cash.div(nav.value).mean(),
                        })
                    portfolios = portfolio_set(full, core, cash_budget, us_accounts)
                    for arm, (nav, trades) in portfolios.items():
                        stat = portfolio_metrics(nav, trades, capital, rf, market)
                        rows.append({**tag, "arm": arm, "requested_start": str(start.date()), **stat})
                        if kind == "since2020":
                            detailed.append(nav.rename("balance").reset_index().assign(arm=arm, **tag))
                        elif kind == "june":
                            marked = nav.groupby(nav.index.to_period("M")).tail(1)
                            june.append(marked.rename("balance").reset_index().assign(arm=arm, **tag))
            print(label, flush=True)
    for name, frame in (
        ("组合双本金指标", pd.DataFrame(rows)), ("美股预算使用", pd.DataFrame(allocations)),
        ("2020起组合净值", pd.concat(detailed, ignore_index=True)), ("六月起组合资金", pd.concat(june, ignore_index=True)),
    ):
        frame.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
