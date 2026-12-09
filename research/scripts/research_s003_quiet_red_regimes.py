"""Describe future leader P&L by prior price structure in no-trigger months."""
from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "research/results"
HISTORY = RESULTS / "research_s003_long_timer_results"
OUT = RESULTS / "research_s003_quiet_red_regimes_results"
STORE = ROOT / "data/etf_full_history_2010/daily"
CACHE = ROOT / "data/etf_daily_updates"


def price_features(pool):
    codes = set(pool.code) | {"510300.SH"}
    fields = ["date", "ts_code", "adj_close"]
    files = [STORE / f"{code}.parquet" for code in sorted(codes)]
    files += sorted((CACHE / "expanded_cash").glob("*.parquet"))
    files += sorted(CACHE.glob("*_prices.parquet"))
    files += [HISTORY / "20261202_ETF核验行情.parquet"]
    files += sorted((CACHE / "dividend_shadow_quotes").glob("*.parquet"))
    data = pd.concat([pd.read_parquet(path, columns=fields).loc[lambda d: d.ts_code.isin(codes)]
                      for path in files], ignore_index=True)
    prices = data.drop_duplicates(["date", "ts_code"], keep="last").pivot(
        index="date", columns="ts_code", values="adj_close").sort_index()
    prices = prices.loc[prices["510300.SH"].gt(0)]
    returns = prices.pct_change(20, fill_method=None)
    rows = []
    for (scope, signal), group in pool.groupby(["scope", "signal"]):
        red = returns.loc[signal, group.code]
        market = returns.at[signal, "510300.SH"]
        rows.append(dict(scope=scope, signal=signal, representatives=len(red),
                         coverage=int(red.notna().sum()), market20=market,
                         red_median20=red.median(), red_breadth20=red.dropna().gt(0).mean(),
                         fraction_beating_market=red.dropna().gt(market).mean()))
    return pd.DataFrame(rows)


def main():
    monthly = pd.read_csv(RESULTS / "research_s003_top2_price_control_results/逐月价格与触发来源.csv",
                          parse_dates=["signal", "entry", "stop"])
    monthly = monthly.loc[~monthly.trigger].copy()
    pool = pd.read_csv(HISTORY / "逐月红利指数代表.csv", parse_dates=["signal"])
    pool = pool.merge(monthly[["scope", "signal"]].drop_duplicates(), validate="many_to_one")
    features = price_features(pool)
    data = monthly.merge(features, validate="many_to_one")
    assert len(data) == len(monthly)
    assert data.representatives.eq(data.coverage).all() and data.representatives.eq(data.n).all()
    data["leader_relative20"] = data.ret20 - data.market20
    data["group_relative20"] = data.red_median20 - data.market20
    rows = []
    for (scope, capital), group in data.groupby(["scope", "capital"]):
        for sample, frame in {
            "全部": group,
            "2020年前": group.loc[group.entry.dt.year.lt(2020)],
            "2020年至2025年": group.loc[group.entry.dt.year.between(2020, 2025)],
            "不含2026年9月和10月": group.loc[~group.entry.dt.strftime("%Y-%m").isin(
                ["2026-09", "2026-10"])],
            "不含2024年7月": group.loc[~group.entry.dt.strftime("%Y-%m").eq("2024-07")],
            "至少三个红利指数": group.loc[group.representatives.ge(3)],
            "2026年6月以来": group.loc[group.entry.ge("2026-06-01")],
        }.items():
            for name, value, threshold in [
                ("龙头自身上涨", frame.ret20, 0.),
                ("龙头跑赢沪深300", frame.leader_relative20, 0.),
                ("多数红利指数上涨", frame.red_breadth20, .5),
                ("多数红利指数跑赢沪深300", frame.fraction_beating_market, .5),
            ]:
                for passes, result in frame.groupby(value.gt(threshold)):
                    pnl = result.reference_net
                    rows.append(dict(scope=scope, capital=capital, sample=sample, signal=name,
                                     passes=passes, months=len(pnl), wins=int(pnl.gt(0).sum()),
                                     mean_pp=100*pnl.mean(), sum_pp=100*pnl.sum()))
    OUT.mkdir(exist_ok=True)
    data.to_csv(OUT / "未触发月逐项归因.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rows).to_csv(OUT / "共同月份分组.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
