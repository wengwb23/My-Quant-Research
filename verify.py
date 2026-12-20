"""Recompute published results from derived data. No network or credentials."""
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent / "evidence"


def read(name):
    return pd.read_csv(BASE / (name + ".csv"))


def joint_ci(frame, block, seed, reps=4000):
    """Circular blocks with shared dates. Preserve missing weeks until averaging."""
    n = len(frame)
    rng = np.random.default_rng(seed)
    starts = rng.integers(n, size=(reps, (n + block - 1) // block))
    ix = (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n] % n
    boot = np.column_stack([np.nanmean(col[ix], axis=1) for col in frame.to_numpy().T])
    mean = frame.mean().to_numpy()
    se = boot.std(axis=0, ddof=1)
    if not np.all(np.isfinite(se) & (se > 0)):
        raise ValueError("Empty resample or degenerate comparison")
    critical = np.quantile(np.max(np.abs((boot - mean) / se), axis=1), .95)
    return np.column_stack([mean, mean - critical * se, mean + critical * se])


def check_ci(frame, study):
    expected = read(f"ci{study}")
    for block in (8, 24):
        ref = expected[expected.block == block].set_index("comparison").loc[frame.columns]
        calc = joint_ci(frame, block, study)
        np.testing.assert_allclose(calc, ref[["point", "joint_lo", "joint_hi"]],
                                   rtol=0, atol=1e-9)
    print(f"{study}: {len(frame.columns)} contrasts, both joint bands verified")


def check_equity():
    equity = read("equity").set_index("date")
    equity.index = pd.to_datetime(equity.index)
    metrics = read("accounts").query("window=='long' and scenario=='10bp_d0'")
    if len(metrics) != 8 or not equity.index.is_monotonic_increasing or not equity.index.is_unique:
        raise ValueError("Account count or trading calendar mismatch")
    weekly = equity.resample("W-FRI").last().ffill()
    returns = weekly.pct_change()
    for row in metrics.itertuples():
        col = f"{row.account}_{row.capital}"
        values = np.r_[row.capital, equity[col]]
        drawdown = (values / np.maximum.accumulate(values) - 1).min()
        returns.loc[weekly.index[0], col] = weekly[col].iloc[0] / row.capital - 1
        compounded = np.prod(1 + returns[col]) - 1
        np.testing.assert_allclose([values[-1], compounded, drawdown],
                                   [row.final, row.net_return, row.max_drawdown],
                                   atol=1e-8, rtol=0)
        print(f"{col:15s}  net {compounded:8.2%}  drawdown {drawdown:8.2%}")
    diff = {k: returns[f"D_{k}"] - returns[f"A_{k}"] for k in (10000, 100000)}
    check_ci(pd.DataFrame(diff), 74)


def main():
    etf = read("e007")
    np.testing.assert_allclose(etf.final / etf.capital - 1, etf.net_return, atol=1e-9)
    print("E007: terminal values reconciled; ETF trades are not reconstructed")
    a = read("week72")
    check_ci(pd.DataFrame({"H1": -a.P20 - a.N20, "H2": a.P5 - a.P20, "H3": -a.N20}), 72)
    b = read("week73")
    contrasts = {}
    for h in ("5", "20"):
        u = b["P_m" + h] - b["P_s" + h]
        v = b["N_m" + h] - b["N_s" + h]
        contrasts.update({"U" + h: u, "V" + h: v, "J" + h: u - v})
    check_ci(pd.DataFrame(contrasts), 73)
    check_equity()


if __name__ == "__main__":
    main()
