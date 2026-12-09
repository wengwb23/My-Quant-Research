"""Test one predeclared price-breadth crossover in archived S003 cash months."""
import pandas as pd
from matplotlib import pyplot as plt
from threadpoolctl import threadpool_limits

from research_s003_idle_capital import (
    BASE, EARLY, PRICE_TURN, ROOT, dividend_backtest_inputs, ensure, market_inputs,
    performance_files, weekly_schedule,
)


OUT = ROOT / "research/results/research_s003_weekly_price_turn_results"


def main():
    OUT.mkdir(exist_ok=True)
    panel, gold, calendar, latest, _, audit = market_inputs()
    panel, original = dividend_backtest_inputs(ROOT, panel, latest)
    choices, checks, _ = weekly_schedule(panel, calendar, latest, audit, include_price_turn=True)
    checks.to_csv(OUT / "周度转强与可用池.csv", index=False, encoding="utf-8-sig")
    print(checks[checks.price_turn].to_string(index=False), flush=True)
    plans = choices[PRICE_TURN]
    pd.DataFrame([dict(signal=signal, check=plan[0][0], entry=plan[0][1],
                       code=plan[0][2][0]["code"], early_exit=plan[1][1] if len(plan)>1 else pd.NaT)
                  for signal,plan in plans.items()]).to_csv(
                      OUT / "首次补入计划.csv", index=False, encoding="utf-8-sig")

    def schedule_for(rule):
        def schedule(target, prices, dates, entry, end):
            if target["branch"] == "cash":
                return choices[rule].get(pd.Timestamp(target["signal_date"]), [])
            return []
        return schedule

    windows = {"2020起": pd.Timestamp("2020-01-01"),
               **{f"近{n}年": latest-pd.DateOffset(years=n) for n in (5, 3, 1)},
               "2026六月起": pd.Timestamp("2026-06-01"),
               "近三个月": latest-pd.DateOffset(months=3)}
    prior_root = ROOT / "research/results/research_s003_idle_capital_results"
    prior = pd.read_csv(prior_root / "账户指标.csv")
    metrics, june, signals, curves = [], [], {}, {}
    for rule in [PRICE_TURN, BASE, EARLY]:
        for window, start in windows.items():
            for bps in ((0, 10) if window in ("2020起", "2026六月起", "近三个月") else (0,)):
                for capital in (10000, 100000):
                    name = f"{window}_{rule}_{capital}_{bps}bp"
                    match = prior.loc[prior.window.eq(window) & prior.capital.eq(capital)
                                      & prior.bps.eq(bps) & prior.strategy.eq(rule)
                                      & prior.end.eq(str(latest.date()))
                                      & prior.requested_start.eq(str(start.date()))]
                    if len(match) == 1:
                        record = match.iloc[0].to_dict()
                        nav = pd.read_parquet(prior_root / name / "daily_nav.parquet").set_index("date")
                    else:
                        folder = OUT / name
                        result = ensure(panel, latest, gold=gold, calendar=calendar, capital=capital,
                                        start=start, signals=signals, research_output=folder,
                                        target_transform=original, slippage_bps=bps,
                                        additional_plans=schedule_for(rule) if rule in choices else None)
                        record,nav = performance_files(window,start,capital,rule,1,result,folder)
                    metrics.append(dict(record,bps=bps))
                    if bps == 0 and window in ("2020起", "2026六月起"):
                        curves[rule, window, capital] = nav.value
                    if window == "2026六月起" and bps == 0:
                        june.extend(dict(rule=rule, capital=capital, month=str(month), value=value)
                                    for month,value in nav.value.groupby(nav.index.to_period("M")).last().items())
                    print(rule,window,capital,bps,round(record["net_return"],6),flush=True)
    table = pd.DataFrame(metrics)
    assert len(table) == 54 and table.rf_complete.all()
    table.to_csv(OUT / "共同账户指标.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(june).to_csv(OUT / "六月起月末资金.csv", index=False, encoding="utf-8-sig")
    figure, axes = plt.subplots(3, 2, figsize=(12, 9), layout="constrained")
    for i, capital in enumerate((10000, 100000)):
        for rule, label in [(PRICE_TURN, "Price breadth crossover"),
                            (BASE, "Original S003"), (EARLY, "First eligible week")]:
            long = curves[rule, "2020起", capital]
            recent = curves[rule, "2026六月起", capital]
            drawdown = 100 * (long / long.cummax().clip(lower=capital) - 1)
            for ax, series in zip(axes[:, i], [long, recent, drawdown], strict=True):
                ax.plot(series.index, series, label=label)
                ax.grid(alpha=.2)
        axes[0, i].set_title(f"Since 2020 | CNY {capital:,}")
        axes[1, i].set_title("Since June 2026")
        axes[2, i].set_title("Drawdown since 2020 (%)")
    axes[0, 0].legend(frameon=False)
    figure.savefig(OUT / "净值与回撤.png", dpi=145)
    plt.close(figure)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
