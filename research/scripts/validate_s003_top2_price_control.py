"""Check whether observable dividend trends account for the frozen gate's advantage."""
from pathlib import Path
import sys

import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT), str(PROJECT / "src")]

from research_s003_long_timer import OUT as HISTORY, market_inputs
from validate_s003_top2_within_year import ORIGIN, ROOT, compare


OUT = ROOT / "research_s003_top2_price_control_results"


def main():
    panel, _, calendar, _, _, _ = market_inputs()
    verified = pd.read_parquet(HISTORY / "20261202_ETF核验行情.parquet")
    ledger = pd.read_csv(ORIGIN, parse_dates=["signal", "entry"])
    ledger = ledger.loc[ledger.error.isna() & ledger.reference_net.notna()].copy()
    quotes = pd.concat([panel, verified], ignore_index=True)
    quotes = quotes.loc[quotes.ts_code.isin(ledger.code)].drop_duplicates(
        ["date", "ts_code"], keep="last"
    )
    prices = quotes.pivot(index="date", columns="ts_code", values="adj_close").reindex(calendar)
    for window in [20, 60]:
        returns = prices.pct_change(window, fill_method=None).stack().rename(f"ret{window}")
        ledger = ledger.merge(returns, left_on=["signal", "code"], right_index=True, how="left")
    if ledger[["ret20", "ret60"]].isna().any().any():
        raise ValueError("Missing price history for completed periods")
    ledger["top2"] = ledger["同期前两名"]
    ledger["trend"] = ("20d " + ledger.ret20.gt(0).map({True: "+", False: "-"})
                       + " / 60d " + ledger.ret60.gt(0).map({True: "+", False: "-"}))
    checks, price_controls = [], []
    for (scope, capital), group in ledger.groupby(["scope", "capital"]):
        active = group.loc[group["全池"] & group.n.gt(2)].copy()
        positive20, positive60 = active.ret20.gt(0), active.ret60.gt(0)
        for rule, mask in {
            "all": active["全池"], "20d": positive20, "60d": positive60,
            "both": positive20 & positive60, "top2": active.top2,
        }.items():
            price_controls.append(dict(scope=scope, capital=capital, rule=rule,
                                       months=int(mask.sum()),
                                       net_pp=100 * active.loc[mask, "reference_net"].sum()))
        for sample, frame in [
            ("全部", active),
            ("剔除2026年6月和7月", active.loc[~active.entry.dt.strftime("%Y-%m").isin(
                ["2026-06", "2026-07"])]),
        ]:
            # Reuse the exact enumeration, substituting the sign of past returns for year.
            frame = frame.assign(year=frame.trend)
            checks.append(dict(scope=scope, capital=capital, sample=sample,
                               match="同趋势同标的", **compare(frame)))
            frame = frame.assign(year=frame.entry.dt.year.astype(str) + " " + frame.trend)
            checks.append(dict(scope=scope, capital=capital, sample=sample,
                               match="同年同趋势同标的", **compare(frame)))
    OUT.mkdir(exist_ok=True)
    ledger.to_csv(OUT / "逐月价格与触发来源.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(checks).to_csv(OUT / "同趋势同标的对照.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(price_controls).to_csv(OUT / "price_only_controls.csv", index=False,
                                       encoding="utf-8-sig")
    groups = ledger.groupby(["scope", "capital", "trend", "source"]).reference_net
    groups.agg(["size", "mean", "sum"]).to_csv(OUT / "趋势及信号分组.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
