"""Run low-turnover US equity ETF baselines as independent cash accounts."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from diagnose_crossborder_complement import domestic_calendar
from etf_personal_backtest import HISTORICAL_SPLITS, ensure
from research_crossborder_independent import archive, catalog, liquidity_picks, VERIFIED_SPLITS
from research_e007_treasury_budget import bond_execution, load_ledger
from project_paths import ROOT


OUT = ROOT / "research/results/research_us_broad_baselines"
ARMS = {"SPX": ("SPX",), "SPX_NDX": ("SPX", "NDX")}
CAPITALS = (10_000, 100_000)


def unchanged_target(model, panel, gold):
    return model


def schedule(picks, calendar, start, groups):
    books = {}
    available = picks.pivot(index="signal", columns="group", values="code")
    signals = calendar.to_series().groupby(calendar.to_period("M")).last().iloc[:-1]
    selected = {}
    for day in signals:
        entry = calendar[calendar.searchsorted(day, side="right")]
        if entry < start:
            continue
        choices = available.loc[day].dropna().to_dict() if day in available.index else {}
        for group in groups:
            if entry.month == 1 or group not in selected:
                if group in choices:
                    selected[group] = choices[group]
        books[day] = {
            "branch": "crossborder_research",
            "targets": [{"code": code, "target_weight": 1 / len(groups)} for code in selected.values()],
        }
    return books


def sparse_execution(day, cash, positions, prices, targets, fees, bps):
    if day.month != 1 and positions.keys() == targets.keys():
        return cash, positions, []
    return bond_execution(day, cash, positions, prices, targets, fees, bps)


def case_windows(latest):
    cases = [
        ("long", "long", pd.Timestamp("2010-01-01"), latest),
        ("since2020", "since2020", pd.Timestamp("2020-01-01"), latest),
        ("june", "june", pd.Timestamp("2026-06-01"), latest),
    ]
    cases.extend((f"{years}y", f"{years}y", latest - pd.DateOffset(years=years), latest) for years in (5, 3, 1))
    for year in range(2020, latest.year + 1):
        cases.append(("calendar_year", str(year), pd.Timestamp(year, 1, 1), min(pd.Timestamp(year, 12, 31), latest)))
    for start in pd.date_range("2020-01-01", latest - pd.DateOffset(years=1), freq="QS"):
        cases.append(("rolling_year", str(start.date()), start, start + pd.DateOffset(years=1) - pd.Timedelta(days=1)))
    return cases


def compare_core(candidate, core, latest):
    joint = pd.DataFrame({
        "candidate": candidate.value, "e007": core.value,
        "e007_exposure": core.value.sub(core.cash + core.receivable).gt(.01),
    }).dropna()
    months = joint.index.to_period("M")
    month_end = joint[["candidate", "e007"]].groupby(months).last().pct_change(fill_method=None).dropna()
    # The first month is retained only if a prior month-end exists in both accounts.
    month_end["e007_exposure"] = joint.e007_exposure.groupby(months).any()
    month_end = month_end.loc[month_end.index < latest.to_period("M")]
    daily = joint[["candidate", "e007"]].pct_change(fill_method=None).dropna()
    daily_active = joint.e007_exposure | joint.e007_exposure.shift(fill_value=False)
    rows = []
    for name, frame in (
        ("all_months", month_end), ("active_months", month_end.loc[month_end.e007_exposure]),
        ("active_months_2020_2023", month_end.loc[month_end.e007_exposure].loc[:"2023"]),
        ("active_months_2024_on", month_end.loc[month_end.e007_exposure].loc["2024":]),
        ("active_days", daily.loc[daily_active]),
    ):
        losses = frame.loc[frame.e007 < 0]
        deep = frame.loc[frame.e007 <= frame.e007.quantile(.1)]
        rows.append({
            "sample": name, "observations": len(frame), "correlation": frame.candidate.corr(frame.e007),
            "e007_loss_observations": len(losses), "candidate_positive_when_e007_negative": int(losses.candidate.gt(0).sum()),
            "candidate_mean_when_e007_negative": losses.candidate.mean(),
            "both_negative": int(losses.candidate.lt(0).sum()),
            "candidate_mean_in_worst_e007_decile": deep.candidate.mean(),
        })
    drawdown = joint[["candidate", "e007"]].div(joint[["candidate", "e007"]].cummax()).sub(1)
    trough = drawdown.e007.idxmin()
    peak_value = joint.loc[:trough, "e007"].max()
    peak = joint.loc[:trough].index[joint.loc[:trough, "e007"].eq(peak_value)][-1]
    rows.append({
        "sample": "e007_max_drawdown_day", "date": str(trough.date()), "e007_peak_date": str(peak.date()),
        "e007_own_drawdown": drawdown.at[trough, "e007"],
        "candidate_own_drawdown": drawdown.at[trough, "candidate"],
        "candidate_return_during_e007_drawdown": joint.at[trough, "candidate"] / joint.at[peak, "candidate"] - 1,
    })
    return rows, month_end.rename_axis("month").reset_index()


def run_case(panel, calendar, picks, arm, start, end, cap, bps, folder):
    plans = schedule(picks, calendar, start, ARMS[arm])
    stats = ensure(
        panel, end, gold=pd.DataFrame(), calendar=calendar[calendar <= end],
        capital=cap, start=start, signals=plans, research_output=folder,
        target_transform=unchanged_target, research_monthly_execution=sparse_execution,
        slippage_bps=bps,
    )
    nav, trades = load_ledger(folder)
    if not trades.empty:
        if not trades.signed_shares.mod(100).eq(0).all():
            raise ValueError("Non-lot transaction")
        stats["first_fill"] = str(trades.date.min().date())
        stats["trading_days_ex_initial_fill"] = int(trades.date.nunique() - 1)
    stats["mean_securities_exposure"] = nav.value.sub(nav.cash + nav.receivable).div(nav.value).mean()
    values = np.r_[cap, nav.value.to_numpy()]
    drawdown = values / np.maximum.accumulate(values) - 1
    trough = int(drawdown.argmin())
    peak = int(np.flatnonzero(values[:trough + 1] == values[:trough + 1].max())[-1])
    repair = np.flatnonzero(values[trough + 1:] >= values[peak])
    stats["drawdown_trough"] = str(nav.index[max(0, trough - 1)].date())
    stats["drawdown_peak"] = str(nav.index[max(0, peak - 1)].date())
    stats["drawdown_repair"] = str(nav.index[trough + repair[0]].date()) if len(repair) else None
    stats["drawdown_peak_to_trough_trading_days"] = trough - peak
    if nav.index[-1] != end or nav.cash.min() < -1e-7:
        raise ValueError("Account end date or cash cannot be reconciled")
    return stats, nav, trades


def main(detail_only=False):
    OUT.mkdir(exist_ok=True)
    ranked_assets = catalog().loc[lambda x: x.group.isin({"SPX", "NDX"})]
    panel, _ = archive(ranked_assets)
    last_quote = panel.groupby("ts_code").date.max()
    latest = min(last_quote.min(), pd.Timestamp.today().normalize())
    calendar = domestic_calendar(latest)
    if calendar[-1] != latest or len(last_quote) != len(ranked_assets) + 1:
        raise ValueError("Incomplete common quote coverage")
    picks, _ = liquidity_picks(ranked_assets, panel, calendar)
    picks.to_csv(OUT / "历史月末代表.csv", index=False, encoding="utf-8-sig")
    ranked_assets[["name", "group", "list_date", "delist_date"]].assign(
        latest_quote=last_quote
    ).to_csv(OUT / "标的目录.csv", encoding="utf-8-sig")
    core = {
        cap: pd.read_parquet(ROOT / f"etf_personal_backtest_results/20200101_e007_{cap}/daily_nav.parquet").set_index("date")
        for cap in CAPITALS
    }
    results, conditions, month_paths, june_cash, primary_trades, curves = [], [], [], [], [], []
    with TemporaryDirectory() as temporary, patch.dict(HISTORICAL_SPLITS, VERIFIED_SPLITS):
        for kind, label, start, end_limit in case_windows(latest):
            if detail_only and kind != "since2020":
                continue
            end = calendar[calendar <= end_limit][-1]
            for arm in ARMS:
                for cap in CAPITALS:
                    for bps in (0, 10):
                        tag = dict(window=kind, case=label, arm=arm, capital=cap, bps=bps)
                        folder = Path(temporary) / f"{label}_{arm}_{cap}_{bps}"
                        stats, nav, trades = run_case(panel, calendar, picks, arm, start, end, cap, bps, folder)
                        results.append({**tag, "day_start": str(nav.index[0].date()), "day_end": str(end.date()), **stats})
                        if kind == "since2020":
                            rows, months = compare_core(nav, core[cap], latest)
                            conditions.extend({**tag, **row} for row in rows)
                            month_paths.append(months.assign(**tag))
                            primary_trades.append(trades.assign(**tag))
                            index = nav.value.div(cap)
                            drawdown = index.div(index.cummax().clip(lower=1)).sub(1)
                            curves.append(nav.assign(nav=index, drawdown=drawdown, **tag).reset_index())
                        if kind == "june":
                            month_end = nav.groupby(nav.index.to_period("M")).tail(1)
                            june_cash.append(month_end.reset_index().assign(**tag))
            print(label, flush=True)
    detail_tables = (
        ("E007同期条件", pd.DataFrame(conditions)),
        ("2020起同期月收益", pd.concat(month_paths, ignore_index=True)),
        ("2020起逐笔成交", pd.concat(primary_trades, ignore_index=True)),
        ("2020起逐日净值", pd.concat(curves, ignore_index=True)),
    )
    tables = detail_tables if detail_only else (
        *detail_tables, ("独立双本金指标", pd.DataFrame(results)),
        ("六月起月末资金", pd.concat(june_cash, ignore_index=True)),
    )
    for name, frame in tables:
        frame.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detail-only", action="store_true")
    with threadpool_limits(limits=1):
        main(parser.parse_args().detail_only)
