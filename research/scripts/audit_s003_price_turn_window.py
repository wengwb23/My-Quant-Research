"""Attribute price breadth changes and replay the same leader across eligible weeks."""
import pandas as pd

from research_s003_idle_capital import ROOT, market_inputs, weekly_schedule
from etf_dividend_paper import QUOTE_COLUMNS, evaluate_month, load_dividends
from etf_dividend_shadow import PROXIES, exposure


OUT = ROOT / "research/results/research_s003_price_turn_window_results"


def main():
    OUT.mkdir(exist_ok=True)
    panel, _, calendar, latest, _, audit = market_inputs()
    _, checks, adjusted = weekly_schedule(panel, calendar, latest, audit, include_price_turn=True)
    dividends = load_dividends(ROOT)
    quotes = {c: q[QUOTE_COLUMNS] for c, q in panel.groupby("ts_code")
              if c in (set(checks.code.dropna()) | set(PROXIES))}
    cases = []
    for row in checks.itertuples(index=False):
        if not row.code:
            continue
        model = dict(code=row.code, **exposure(adjusted.loc[:row.check].tail(253),row.code))
        prices = pd.concat([quotes[c] for c in [row.code,*PROXIES]], ignore_index=True)
        prices = prices.loc[prices.date.between(row.check-pd.Timedelta(days=100),
                                              row.entry+pd.offsets.MonthEnd()+pd.Timedelta(days=14))]
        snapshot = dict(planned_entry=row.entry, tracks={"weekly": {"leader": model}})
        result = evaluate_month(snapshot, prices, calendar, latest, dividends)
        for leg in result["accounts"]:
            cases.append(dict(row._asdict(), capital=leg["capital"], net_return=leg["net_return"],
                              closed=result["closed"], exit=leg["trades"][-1]["date"],
                              fee=sum(fill["commission"] for fill in leg["trades"])))
    outcomes = pd.DataFrame(cases)
    assert len(outcomes) == 2*len(checks) and outcomes.closed.all()
    outcomes.to_csv(OUT / "每周窗口归因与独立账本.csv", index=False, encoding="utf-8-sig")
    # The weekly comparisons count each month once, even when it has several non-signal weeks.
    for label, keys in [("同月", ["capital", "signal"]),
                        ("同月同标的", ["capital", "signal", "code"])]:
        matching = outcomes.groupby([*keys, "price_turn"]).net_return.mean().unstack()
        matching = matching.dropna().rename(columns={False:"其他周均值", True:"转强周均值"})
        matching["转强周优势"] = matching["转强周均值"]-matching["其他周均值"]
        matching.to_csv(OUT / f"{label}周度对照.csv", encoding="utf-8-sig")
        print(label, matching.groupby(level="capital").agg(["size", "mean"]).to_string(), flush=True)
    print(outcomes[outcomes.price_turn][["entry","capital","new_only_breadth","roll_only_breadth",
                                        "leader_week_return","net_return"]].to_string(index=False))


if __name__ == "__main__":
    main()
