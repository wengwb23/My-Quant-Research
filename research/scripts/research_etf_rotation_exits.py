"""Compare exits for a fixed one-slot entry signal, including round-trip cost stress."""

# Shared project locations and imports, independent of the script folder.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_root = getattr(_layout_sys.modules.get('project_paths'), 'ROOT', None)
if _layout_root is None:
    _layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '_generated.py')).resolve()
    _layout_root = next(p for p in _layout_file.parents if (p / 'project_paths.py').is_file())
if str(_layout_root) not in _layout_sys.path:
    _layout_sys.path.insert(0, str(_layout_root))
from project_paths import ROOT as PROJECT_ROOT, source_path

import numpy as np
import pandas as pd
from research_etf_rotation_flow import ROOT, DATA, OUT
from research_etf_extended_history import OUT as HISTORY


def main():
    signals = pd.read_parquet(OUT / "monthly.parquet").dropna(subset=["code"])
    dates = pd.read_parquet(HISTORY / "monthly.parquet").set_index("entry").exit
    px = pd.read_parquet(DATA / "research_ready.parquet", columns=["date", "ts_code", "adj_close"])
    px = px.pivot(index="date", columns="ts_code", values="adj_close").sort_index()
    rows = []
    for row in signals.itertuples():
        entry = px.index.get_loc(row.entry)
        end = dates.at[row.entry]
        dates_to_check = [row.entry, px.index[entry+5], px.index[entry+10], end]
        quotes = px.loc[dates_to_check, [row.code, row.displaced]]
        assert quotes.gt(0).all().all()
        prices = quotes.div(quotes.iloc[0])
        # The decision uses the day-five close; fill only at the next session's close.
        confirm = prices.iloc[1,0] > prices.iloc[1,1]
        next_close = px.iloc[entry+6][[row.code,row.displaced]] / quotes.iloc[0]
        assert next_close.gt(0).all()
        growth = {
            "exit5": prices.iloc[1,0] / prices.iloc[1,1] * prices.iloc[-1,1],
            "exit10": prices.iloc[2,0] / prices.iloc[2,1] * prices.iloc[-1,1],
            "confirm5": prices.iloc[-1,0] if confirm else next_close.iloc[0] / next_close.iloc[1] * prices.iloc[-1,1],
            "full_month": prices.iloc[-1,0],
        }
        for label, result in growth.items():
            for stress in (0, 15, 30, 60):
                net = .2 * (result * (1-stress/10000) - prices.iloc[-1,1])
                rows.append(dict(entry=row.entry, signal_rule=row.rule, exit_rule=label, cost_bp=stress,
                                 confirm=confirm, active=net, code=row.code, displaced=row.displaced))
    result = pd.DataFrame(rows)
    result.to_parquet(OUT / "exit_comparison.parquet",index=False)
    summary = result.groupby(["signal_rule","exit_rule","cost_bp"]).active.agg(
        months="size", mean="mean", wins=lambda x: x.gt(0).sum(), worst="min").reset_index()
    summary.to_parquet(OUT / "exit_summary.parquet",index=False)
    print(summary[summary.cost_bp.isin([0,30])].round(5).to_string(index=False))
    print(result.query("signal_rule=='flow' and cost_bp==30").pivot(
        index="entry",columns="exit_rule",values="active").round(5).to_string())
    print(result.query("cost_bp==30").groupby("signal_rule").entry.agg(["min","max"]))


if __name__=="__main__":
    main()
