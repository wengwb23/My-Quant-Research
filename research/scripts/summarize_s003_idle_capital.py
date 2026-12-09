"""Render the completed common-account comparison."""
from pathlib import Path
import pandas as pd
from matplotlib import pyplot as plt


OUT = Path(__file__).resolve().parents[1] / "results/research_s003_idle_capital_results"


def main():
    metrics = pd.read_csv(OUT / "账户指标.csv")
    assert len(metrics) == 90 and metrics.rf_complete.all() and metrics.end.nunique() == 1
    base = metrics.loc[metrics.strategy.eq("原红利接力"),
                       ["window", "capital", "bps", "net_return", "final", "orders"]]
    comparison = metrics.merge(base, on=["window", "capital", "bps"], suffixes=("", "_base"))
    for metric in ("net_return", "final", "orders"):
        comparison[metric + "_difference"] = comparison[metric] - comparison[metric + "_base"]
    comparison.to_csv(OUT / "同账户增量.csv", index=False, encoding="utf-8-sig")
    figure, axes = plt.subplots(3, 2, figsize=(12, 9), layout="constrained")
    labels = {
        "原红利接力": "Monthly S003", "月中前两名触发": "Weekly top-two trigger",
        "首个可补入周直接买": "First weekly entry", "现金月月初买龙头": "Monthly leader",
        "短久期利率债": "Short government bonds",
    }
    annual = []
    for col, cap in enumerate((10000, 100000)):
        for window, ax in zip(("2020起", "2026六月起"), axes[:2, col], strict=True):
            sample = metrics.loc[metrics.capital.eq(cap) & metrics.window.eq(window) & metrics.bps.eq(0)]
            for rule in sample.strategy:
                path = OUT / f"{window}_{rule}_{cap}_0bp"
                nav = pd.read_parquet(path / "daily_nav.parquet").set_index("date").value
                ax.plot(nav.index, nav / cap, label=labels[rule])
                if window == "2020起":
                    drawdown = 100 * (nav / nav.cummax().clip(lower=cap) - 1)
                    axes[2, col].plot(drawdown.index, drawdown, label=labels[rule])
                    end = nav.groupby(nav.index.year).last()
                    annual.extend(dict(rule=rule, capital=cap, year=year, end=value,
                                       net_return=value / previous - 1)
                                  for ((year, value), previous) in zip(
                                      end.items(), end.shift(fill_value=cap), strict=True))
            ax.set_title(f"{'Since 2020' if window == '2020起' else 'Since June 2026'} | CNY {cap:,}")
            ax.set_ylabel("NAV / initial capital")
            ax.grid(alpha=.18)
        axes[2, col].set_title(f"Since 2020 | CNY {cap:,} | Drawdown")
        axes[2, col].set_ylabel("Drawdown (%)")
        axes[2, col].grid(alpha=.18)
    axes[0, 0].legend(frameon=False, fontsize=8)
    figure.savefig(OUT / "共同账户净值.png", dpi=150)
    plt.close(figure)
    pd.DataFrame(annual).to_csv(OUT / "连续账户年度收益.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
