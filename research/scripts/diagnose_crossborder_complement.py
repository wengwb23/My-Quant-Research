"""Diagnose regional exposures and prior-information premium estimates."""
import argparse
import json

import numpy as np
import pandas as pd

from research_crossborder_independent import FIELDS, ROOT, STORE, LATEST, archive, catalog, liquidity_picks, market, refresh


OUT = ROOT / "research/results/research_crossborder_complement"
CORE = {"NDX": "US", "SPX": "US", "HSI": "HK", "HKTECH": "HK", "N225": "JP"}
EXTRA = {
    "DAX": ("EU", r"德国.*DAX指数"), "CAC40": ("EU", r"法国CAC40指数"),
    "DJI": ("US", r"道琼斯工业平均指数"), "US50": ("US", r"MSCI美国50指数"),
    "HSCEI": ("HK", r"^恒生中国企业指数"), "HK50": ("HK", r"中证港股通50指数"),
    "HSHK50": ("HK", r"恒生港股通50指数"), "HK100": ("HK", r"中华交易服务港股通精选100指数"),
    "SAUDI": ("SA", r"富时沙特阿拉伯指数"), "BRAZIL": ("BR", r"巴西(?:伊博维斯帕|IBOVESPA)指数"),
}
CURRENCY = {"NDX": "USD", "SPX": "USD", "HSI": "HKD", "HKTECH": "HKD", "N225": "JPY"}
REGIONS = CORE | {group: region for group, (region, _) in EXTRA.items()}


def universe():
    all_products = pd.read_parquet(STORE / "catalog.parquet").set_index("ts_code")
    equity = all_products.loc[all_products.fund_type.eq("股票型")]
    added = [
        equity.loc[equity.benchmark.str.contains(pattern, na=False, case=False)].assign(group=group)
        for group, (_, pattern) in EXTRA.items()
    ]
    chosen = pd.concat([catalog(), *added])
    if not chosen.index.is_unique:
        raise ValueError("Repeated ETF assignment")
    return chosen, len(all_products)


def domestic_calendar(latest_date):
    supplemental = ROOT / "research/results/research_current_gold_defense_results/补充交易日历.parquet"
    raw = pd.concat([pd.read_parquet(STORE / "trade_calendar.parquet"), pd.read_parquet(supplemental)])
    trading_days = raw.loc[raw.is_open.astype(int).eq(1), "cal_date"].astype(str)
    dates = pd.DatetimeIndex(pd.to_datetime(trading_days).unique()).sort_values()
    return dates[(dates >= "2010-01-01") & (dates <= latest_date)]


def supplement_local_quotes(panel, codes):
    directory = ROOT / "data/etf_daily_updates/cross_asset"
    files = [directory / f"{code}.parquet" for code in codes]
    extra = [pd.read_parquet(file, columns=FIELDS) for file in files if file.exists()]
    return pd.concat([*extra, panel], ignore_index=True).drop_duplicates(["date", "ts_code"], keep="last").loc[lambda x: x.date <= LATEST]


def e007_windows(calendar):
    path = ROOT / "etf_personal_backtest_results/20200101_e007_100000/daily_nav.parquet"
    ledger = pd.read_parquet(path).set_index("date").reindex(calendar)
    invested = ledger.value.sub(ledger.cash + ledger.receivable).gt(.01)
    windows = pd.DataFrame({"value": ledger.value, "invested": invested})
    grouped = windows.groupby(windows.index.to_period("M"))
    return pd.DataFrame({
        "e007": grouped.value.last().div(grouped.value.first()).sub(1),
        "active": grouped.invested.any(),
    })


def price_windows(picks, panel, calendar, stocks):
    adj = panel.pivot(index="date", columns="ts_code", values="adj_close").reindex(calendar)
    ends = calendar.to_series().groupby(calendar.to_period("M")).last()
    rows = []
    for pick in picks.itertuples(index=False):
        month = pick.entry.to_period("M")
        if month >= LATEST.to_period("M"):
            continue
        end = ends[month]
        entry, exit_price = adj.loc[[pick.entry, end], pick.code]
        known = stocks[pick.group].loc[lambda x: x.index < pick.signal] if pick.group in stocks else pd.Series(dtype=float)
        trend = bool(len(known) >= 61 and known.iloc[-1] > max(known.iloc[-21], known.iloc[-61]))
        rows.append({
            **pick._asdict(), "month": month, "end": end, "region": REGIONS[pick.group],
            "return": exit_price / entry - 1 if entry > 0 and exit_price > 0 else np.nan,
            "trend": trend if pick.group in stocks else None,
        })
    return pd.DataFrame(rows)


def describe(case, values, core):
    joined = core.join(values.rename("candidate"), how="inner").dropna()
    active = joined.loc[joined.active]
    loss = active.loc[active.e007 < 0]
    return {
        "case": case, "months": len(joined), "active_months": len(active),
        "loss_months": len(loss), "loss_months_positive": loss.candidate.gt(0).sum(),
        "loss_month_mean": loss.candidate.mean(), "mean": joined.candidate.mean(),
        "active_correlation": active.candidate.corr(active.e007) if active.candidate.nunique() > 1 else np.nan,
        "both_down_share_of_active": (active.candidate.lt(0) & active.e007.lt(0)).mean(),
    }


def region_diagnostics(windows, core):
    returns = windows.pivot(index="month", columns="group", values="return").loc["2020-01":]
    core_panel = returns[list(CORE)].dropna()
    flags = windows.loc[windows.group.isin(CORE)].pivot(index="month", columns="group", values="trend")
    active = flags.reindex_like(core_panel).astype(bool)
    exposure = active.mean(axis=1)
    regions = pd.DataFrame({
        region: core_panel[[group for group, mapped in CORE.items() if mapped == region]].mean(axis=1)
        for region in set(CORE.values())
    }).sort_index(axis=1)
    combined = regions.assign(
        index_equal=core_panel.mean(axis=1), region_equal=regions.mean(axis=1),
        trend=core_panel.where(active, 0.).mean(axis=1),
        static_at_trend_exposure=core_panel.mean(axis=1) * exposure,
        trend_exposure=exposure,
    )
    paired = core.join(combined, how="inner").rename_axis("month")
    row_sets = []
    for period, frame in [("full", paired), ("2021-2023", paired.loc["2021":"2023"]), ("2024-2026", paired.loc["2024":])]:
        for case in combined.columns.drop("trend_exposure"):
            row_sets.append({"sample": period, **describe(case, frame[case], core)})
        diff = frame.trend.sub(frame.static_at_trend_exposure)
        row_sets.append({"sample": period, **describe("trend_minus_same_exposure", diff, core)})
    for group, values in returns.items():
        row_sets.append({"sample": "each_index_available", **describe(group, values, core)})
    us_europe = returns[["NDX", "SPX", "DAX"]].dropna()
    us_europe["US"] = us_europe[["NDX", "SPX"]].mean(axis=1)
    us_europe["US_DAX_equal"] = us_europe[["US", "DAX"]].mean(axis=1)
    for period, frame in [("all", us_europe), ("through_2023", us_europe.loc[:"2023"]), ("from_2024", us_europe.loc["2024":])]:
        for case in ("US", "DAX", "US_DAX_equal"):
            row_sets.append({"sample": f"matched_US_DAX_{period}", **describe(case, frame[case], core)})
    return paired, pd.DataFrame(row_sets)


def premium_diagnostic(picks, raw_close, nav, stocks, fx, panel):
    adjusted = panel.pivot(index="date", columns="ts_code", values="adj_close")
    rows = []
    for pick in picks.loc[picks.group.isin(CORE)].itertuples(index=False):
        if pick.code not in nav:
            continue
        ledger = nav[pick.code]
        known = ledger.loc[(ledger.ann_date < pick.signal) & (ledger.index < pick.signal)]
        if known.empty or pick.signal not in ledger.index:
            continue
        anchor, signal = known.index[-1], pick.signal
        local = stocks[pick.group].dropna()
        foreign_exchange = fx[CURRENCY[pick.group]].dropna()
        index_start, index_end = local.asof(anchor), local.loc[local.index < signal].asof(signal)
        fx_start, fx_end = foreign_exchange.asof(anchor), foreign_exchange.loc[foreign_exchange.index < signal].asof(signal)
        px = raw_close[pick.code]
        if anchor not in px.index:
            continue
        raw_anchor, raw_signal = px.loc[[anchor, signal]]
        adj_anchor, adj_signal = adjusted[pick.code].reindex([anchor, signal])
        if not all(value > 0 for value in (raw_anchor, raw_signal, adj_anchor, adj_signal, index_start, index_end, fx_start, fx_end)):
            continue
        if not np.isclose(adj_anchor / raw_anchor, adj_signal / raw_signal, rtol=1e-6):
            continue
        stale = known.iloc[-1].unit_nav
        proxy = stale * index_end / index_start * fx_end / fx_start
        rows.append({
            **pick._asdict(), "nav_date": anchor, "nav_ann_date": known.iloc[-1].ann_date,
            "nav_age_days": (signal - anchor).days,
            "stale_premium": raw_signal / stale - 1, "updated_premium": raw_signal / proxy - 1,
            "ex_post_same_date_premium": raw_signal / ledger.at[signal, "unit_nav"] - 1,
        })
    return pd.DataFrame(rows)


def premium_errors(diagnostics):
    rows = []
    for group, grouped in diagnostics.groupby("group"):
        for sample, frame in [("all", grouped), ("2020+", grouped.loc[grouped.signal >= "2020-01-01"])]:
            for estimate in ("stale_premium", "updated_premium"):
                actual = frame.ex_post_same_date_premium
                error = frame[estimate].sub(actual).abs()
                if len(frame):
                    rows.append({
                        "group": group, "sample": sample, "estimate": estimate, "observations": len(frame),
                        "median_nav_age": frame.nav_age_days.median(), "median_abs_error": error.median(),
                        "p90_abs_error": error.quantile(.9),
                        "above_1_5pct_disagree": frame[estimate].gt(.015).ne(actual.gt(.015)).mean(),
                    })
    return pd.DataFrame(rows)


def main(refresh_prices):
    OUT.mkdir(exist_ok=True)
    universe_data, catalog_count = universe()
    if refresh_prices:
        added = universe_data.loc[~universe_data.group.isin(CORE)]
        delisted = pd.to_datetime(added.delist_date, format="%Y%m%d", errors="coerce")
        codes = added.index[delisted.isna() | delisted.ge("2026-11-10")]
        refresh(codes, OUT / "补充覆盖.csv")
    panel, nav = archive(universe_data)
    panel = supplement_local_quotes(panel, universe_data.index)
    stocks, fx = market()
    calendar = domestic_calendar(LATEST)
    assert calendar[-1] == LATEST
    picks, raw_close = liquidity_picks(universe_data, panel, calendar)
    windows = price_windows(picks, panel, calendar, stocks)
    regions, comparisons = region_diagnostics(windows, e007_windows(calendar))
    premium = premium_diagnostic(picks, raw_close, nav, stocks, fx, panel)
    quality = premium_errors(premium)
    coverage = universe_data[["name", "group", "list_date", "delist_date"]].copy()
    coverage["latest_quote"] = panel.groupby("ts_code").date.max()
    coverage["nav_available"] = coverage.index.isin(nav)
    coverage["selected_windows"] = picks.groupby("code").size().reindex(coverage.index, fill_value=0)
    coverage.to_csv(OUT / "目录覆盖.csv", encoding="utf-8-sig")
    for name, frame in [
        ("逐月指数代表", windows), ("同池逐月对照", regions.reset_index()),
        ("地域与同敞口汇总", comparisons), ("事前估值代理", premium), ("估值误差汇总", quality),
    ]:
        frame.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    (OUT / "coverage.json").write_text(json.dumps({
        "catalog_count": catalog_count, "listed_candidates": len(universe_data),
        "last_domestic_session": str(LATEST.date()), "priced_candidates": int(coverage.latest_quote.notna().sum()),
        "candidates_quoted_on_cutoff": int(coverage.latest_quote.eq(LATEST).sum()),
        "valid_price_windows": int(windows["return"].notna().sum()),
        "valid_representative_etfs": int(windows.loc[windows["return"].notna(), "code"].nunique()),
        "main_common_months": len(regions), "premium_pairs": len(premium),
    }, indent=2), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    main(parser.parse_args().refresh)
