"""Track industry leadership after the original monthly signal, without using future data to select."""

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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from research_etf_extended_history import ROOT, DATA, OUT as HISTORY, CATEGORIES

OUT = ROOT / "research/results/research_etf_leader_duration_results"
HORIZONS = [5, 10, 20, 40, 60]


def main():
    OUT.mkdir(exist_ok=True)
    panel = pd.read_parquet(ROOT / "research/results/research_etf_broad_validation_results/feature_panel.parquet")
    meta = pd.read_parquet(DATA / "selected_metadata.parquet").set_index("ts_code")
    foreign = (meta.name.fillna("") + " " + meta.benchmark.fillna("")).str.contains(
        "QDII|中韩|韩国|韩交所|沪港深|恒生|香港|港股|跨境", case=False
    )
    panel = panel[panel.category.isin(CATEGORIES) & ~panel.code.isin(meta.index[foreign])]
    prices = pd.read_parquet(DATA / "research_ready.parquet", columns=["date", "ts_code", "adj_close"])
    px = prices.pivot(index="date", columns="ts_code", values="adj_close").sort_index()
    history = pd.read_parquet(HISTORY / "monthly.parquet").query("status == 'ok'")
    groups = dict(iter(panel.groupby("signal")))
    rows, recovery = [], []
    for month in history.itertuples():
        tab = groups[month.signal].sort_values(["amount20", "code"], ascending=[False, True])
        tab = tab.drop_duplicates("category").set_index("code")
        assert len(tab) == month.categories
        i, entry = px.index.get_loc(month.signal), px.index.get_loc(month.entry)
        proxy = ["510300.SH", "510500.SH"]
        codes = [*tab.index, *proxy]
        old = px.iloc[i-20][codes] / px.iloc[i-40][codes] - 1
        prior = old[tab.index] - tab.beta_market*old[proxy[0]] - tab.beta_size*(old[proxy[1]]-old[proxy[0]])
        leaders = tab.resid_ret20.gt(tab.resid_ret20.median()) & prior.gt(prior.median())
        dropped = tab.resid_ret5.lt(tab.resid_ret5.median())
        low = month.lowvol_codes.split(",")
        forward = px.loc[:, codes].iloc[entry:entry+61]
        returns = forward.div(forward.iloc[0]).sub(1).iloc[1:]
        for horizon, (_, r) in enumerate(returns.iterrows(), 1):
            # Keep the signal-date universe fixed and require all endpoints for ranking.
            if r.isna().any():
                continue
            adj = r[tab.index] - tab.beta_market*r[proxy[0]] - tab.beta_size*(r[proxy[1]]-r[proxy[0]])
            for name, mask in {"all": leaders, "held": leaders & ~dropped, "dropped": leaders & dropped}.items():
                if not mask.any():
                    continue
                rows.append(dict(signal=month.signal, entry=month.entry, horizon=horizon, group=name,
                                 wide=month.breadth >= .7, early=month.entry.year < 2020,
                                 leaders=int(mask.sum()), persistence=adj[mask].gt(adj.median()).mean(),
                                 active=r[tab.index[mask]].mean()-r[low].mean(),
                                 absolute=r[tab.index[mask]].mean()))
        if len(forward) >= 16:
            checkpoints = forward.iloc[[0, 5, 10, 15]]
            windows = checkpoints.pct_change(fill_method=None).iloc[1:]
            if windows.notna().all().all():
                adjusted = windows[tab.index].sub(windows[proxy[0]].to_numpy()[:, None]*tab.beta_market.to_numpy())
                adjusted = adjusted.sub((windows[proxy[1]]-windows[proxy[0]]).to_numpy()[:, None]*tab.beta_size.to_numpy())
                ahead = adjusted.gt(adjusted.median(axis=1), axis=0)
                for code in tab.index[leaders]:
                    recovery.append(dict(entry=month.entry, code=code, wide=month.breadth >= .7,
                                         lag_at_signal=bool(dropped[code]), first=bool(ahead[code].iloc[0]),
                                         second=bool(ahead[code].iloc[1]), third=bool(ahead[code].iloc[2])))
    daily = pd.DataFrame(rows)
    daily.to_parquet(OUT / "monthly_forward.parquet", index=False)
    recovery = pd.DataFrame(recovery)
    recovery.to_parquet(OUT / "five_day_recovery.parquet", index=False)
    recent = daily[~daily.early & daily.wide]
    # Use identical dates for all points and both groups; report broader endpoint samples separately.
    paired = recent.pivot(index=["entry", "horizon"], columns="group", values="active").dropna()
    balanced = paired.groupby(level="entry").size().loc[lambda count: count.eq(60)].index
    curve = paired.loc[paired.index.get_level_values("entry").isin(balanced)].groupby(level="horizon").mean()
    assert len(balanced) > 0
    fig, ax = plt.subplots(figsize=(9, 4.7), layout="constrained")
    for key, label in [("all", "All leaders"), ("held", "Still leading"), ("dropped", "Recent 5-day laggards")]:
        ax.plot(curve.index, 100*curve[key], label=label)
    ax.axhline(0, color="gray", linewidth=.8)
    ax.axvline(20, color="gray", linestyle="--", linewidth=.8)
    ax.set(xlabel="Trading sessions after entry", ylabel="Mean gross return vs low-vol (pp)",
           title=f"Broad rallies | same {len(balanced)} signal months across all horizons")
    ax.legend()
    ax.grid(alpha=.2)
    fig.savefig(OUT / "forward_curve.png", dpi=150)
    plt.close(fig)
    report = []
    for label, data in {"recent_wide": recent, "recent_other": daily[~daily.early & ~daily.wide],
                        "early_wide": daily[daily.early & daily.wide],
                        "recent_wide_balanced": recent[recent.entry.isin(balanced)]}.items():
        for (h, group), frame in data[data.horizon.isin(HORIZONS)].groupby(["horizon", "group"]):
            report.append(dict(sample=label, horizon=h, group=group, months=len(frame),
                               active_pp=100*frame.active.mean(), persistence=frame.persistence.mean(),
                               absolute_pct=100*frame.absolute.mean()))
    report = pd.DataFrame(report)
    report.to_parquet(OUT / "summary.parquet", index=False)
    print(report[report['sample'].isin(['recent_wide', 'recent_wide_balanced'])].round(3).to_string(index=False))
    same = recent[recent.horizon.isin(HORIZONS)].pivot(
        index=["entry", "horizon"], columns="group", values=["active", "persistence"]).dropna()
    spread = (same.active.held-same.active.dropped).groupby(level="horizon")
    print("Paired retained minus dropped:", (100*spread.mean()).to_dict(), spread.size().to_dict())
    observations = recovery[recovery.wide & recovery.entry.dt.year.ge(2020)]
    for label, subset, outcome in [
        ("lagged at signal", observations[observations.lag_at_signal], "first"),
        ("lagged in first block", observations[~observations["first"]], "second"),
        ("lagged in both first blocks", observations[~observations["first"] & ~observations.second], "third"),
    ]:
        print(label, len(subset), subset.entry.nunique(), subset[outcome].sum(), subset[outcome].mean())


if __name__ == "__main__":
    main()
