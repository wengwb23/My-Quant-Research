"""Extend the frozen domestic monthly rule and audit earlier ETF coverage."""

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

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from research_context import hac

ROOT = PROJECT_ROOT
DATA = ROOT / "data/etf_broad_validation"
OUT = ROOT / "research/results/research_etf_extended_history_results"
CATEGORIES = (
    "consumer software clean_energy semiconductor telecom securities environment "
    "oil_gas construction metals healthcare industry_machinery utilities bank "
    "defense media realestate electronics coal steel auto agriculture "
    "insurance_finance transport chemicals retail_tourism materials appliances"
).split()


def main(fixed=False, confirm=False):
    OUT.mkdir(exist_ok=True)
    panel = pd.read_parquet(ROOT / "research/results/research_etf_broad_validation_results/feature_panel.parquet")
    meta = pd.read_parquet(DATA / "selected_metadata.parquet").set_index("ts_code")
    foreign = (meta.name.fillna("") + " " + meta.benchmark.fillna("")).str.contains(
        "QDII|中韩|韩国|韩交所|沪港深|恒生|香港|港股|跨境", case=False
    )
    prices = pd.read_parquet(DATA / "research_ready.parquet", columns=["date", "ts_code", "adj_close"])
    px = prices.pivot(index="date", columns="ts_code", values="adj_close").sort_index()
    first = px.index.to_series().groupby(px.index.to_period("M")).min()
    candidates = panel[panel.category.isin(CATEGORIES) & ~panel.code.isin(meta.index[foreign])]
    groups = dict(iter(candidates.groupby(candidates.signal.dt.to_period("M"))))
    fixed_categories = None
    if fixed:
        early = candidates[candidates.entry.dt.year.lt(2020)]
        coverage = early.groupby("category").entry.nunique()
        fixed_categories = set(coverage.sort_values(ascending=False, kind="stable").head(6).index)
        print("Fixed categories:", ", ".join(sorted(fixed_categories)))
    rows = []
    for month in first.index[:-2]:
        row = {"signal_month": str(month), "entry": first.loc[month + 1],
               "categories": 0, "status": "no eligible panel"}
        rows.append(row)
        if month not in groups:
            continue
        g = groups[month].sort_values(["amount20", "code"], ascending=[False, True])
        b = g.drop_duplicates("category").set_index("code")
        if fixed_categories is not None:
            b = b[b.category.isin(fixed_categories)]
        row["categories"] = len(b)
        if fixed_categories is not None and len(b) != len(fixed_categories):
            row["status"] = "incomplete fixed pool"
            continue
        if len(b) < 5:
            row["status"] = "fewer than five categories"
            continue
        date, entry, end = b.iloc[0][["signal", "entry", "exit"]]
        x = px.loc[:date]
        current = x[b.index].iloc[-1] / x[b.index].iloc[-21] - 1
        previous = x.iloc[-21] / x.iloc[-41] - 1
        prior_adj = previous[b.index] - b.beta_market * previous["510300.SH"]
        prior_adj -= b.beta_size * (previous["510500.SH"] - previous["510300.SH"])
        adj = b.resid_ret20
        leaders = (adj > adj.median()) & (prior_adj > prior_adj.median())
        breadth = current.gt(0).sum() / current.notna().sum()
        low_score = (-b.vol20).rank(pct=True)
        switch_score = leaders.astype(float) + adj.rank(pct=True).where(leaders, low_score)
        row.update(signal=date, breadth=breadth, exit=end, status="ok")
        row["eligible_leaders"] = ",".join(adj[leaders].sort_values(ascending=False).index) if breadth >= .7 else ""
        scores = {"lowvol": low_score, "adjusted_switch": switch_score if breadth >= .7 else low_score}
        if confirm:
            keep = leaders & b.resid_ret5.ge(b.resid_ret5.median())
            confirmed = keep.astype(float) + adj.rank(pct=True).where(keep, low_score)
            scores["confirmed_switch"] = confirmed if breadth >= .7 else low_score
        for name, score in scores.items():
            selected = b.assign(score=score).reset_index().sort_values(
                ["score", "vol20", "code"], ascending=[False, True, True]
            ).head(5)
            row[name] = selected.forward_return.mean(skipna=False)
            row[name + "_codes"] = ",".join(selected.code)
        if confirm:
            original_codes = set(row["adjusted_switch_codes"].split(","))
            confirmed_codes = set(row["confirmed_switch_codes"].split(","))
            removed = sorted(original_codes - confirmed_codes)
            added = sorted(confirmed_codes - original_codes)
            row.update(removed=",".join(removed), added=",".join(added), replacements=len(removed),
                       removed_return=b.loc[removed, "forward_return"].mean(skipna=False),
                       added_return=b.loc[added, "forward_return"].mean(skipna=False))
        row["market"] = px.at[end, "510300.SH"] / px.at[entry, "510300.SH"] - 1
        if fixed:
            size_return = px.at[end, "510500.SH"] / px.at[entry, "510500.SH"] - 1 - row["market"]
            forward = b.forward_return - b.beta_market * row["market"] - b.beta_size * size_return
            row["leader_count"] = int(leaders.sum())
            row["leaders_still_above_median"] = (
                forward[leaders].gt(forward.median()).mean() if forward.notna().all() else np.nan
            )
        if not all(np.isfinite(row[name]) for name in ["lowvol", "adjusted_switch", "market"]):
            row["status"] = "missing held return"
    audit = pd.DataFrame(rows)
    if fixed:
        compare_fixed(audit)
        return
    cols = ["adjusted_switch", "lowvol", "market"]
    old = pd.read_parquet(ROOT / "research/results/research_etf_domestic_check_results/monthly.parquet")
    old = old.pivot(index="entry", columns="rule", values="gross")[cols]
    reproduced = audit.set_index("entry").loc[old.index, cols]
    np.testing.assert_allclose(reproduced.to_numpy(), old.to_numpy(), atol=1e-12, rtol=0)
    if confirm:
        valid = audit[audit.status.eq("ok")].dropna(subset=["confirmed_switch"]).copy()
        valid["active"] = (valid.confirmed_switch - valid.adjusted_switch) * .9995**2
        valid["wide"] = valid.breadth.ge(.7)
        assert valid.loc[~valid.wide, "active"].eq(0).all()
        valid.to_parquet(OUT / "leader_confirmation_monthly.parquet", index=False)
        for label, period in valid.groupby(np.where(valid.entry.dt.year.lt(2020), "early", "recent")):
            changed = period[period.replacements.gt(0)]
            print(label, "months", len(period), "wide", period.wide.sum(), "changed", len(changed),
                  "mean pp", 100*period.active.mean(), "wide pp", 100*period.loc[period.wide, "active"].mean(),
                  "wins", changed.active.gt(1e-12).sum(), "losses", changed.active.lt(-1e-12).sum(),
                  "substitute spread pp", 100*(changed.added_return-changed.removed_return).mean())
            print(period[period.wide][["entry","adjusted_switch","confirmed_switch","active","removed","added"]].to_string(index=False))
        return
    audit.to_parquet(OUT / "monthly.parquet", index=False)
    print(audit.groupby([audit.entry.dt.year, "status"]).size().to_string())
    results = []
    for label, subset in {
        "early": audit[audit.entry.dt.year < 2020],
        "early_6plus": audit[(audit.entry.dt.year < 2020) & audit.categories.ge(6)],
        "original": audit[audit.entry.dt.year >= 2020],
        "all": audit,
    }.items():
        valid = subset[subset.status.eq("ok")].set_index("entry")
        for cost in (5, 10, 25):
            net = (1 + valid[cols]) * (1 - cost / 10000)**2 - 1
            delta = net.adjusted_switch - net.lowvol
            record = dict(sample=label, months=len(net), wide=int(valid.breadth.ge(.7).sum()),
                          cost_bp=cost, vs_lowvol=delta.mean(), hac_t_lowvol=hac(delta, 3),
                          vs_market=(net.adjusted_switch-net.market).mean())
            for name in cols:
                record[name + "_linked_return"] = (1 + net[name]).prod() - 1
            results.append(record)
    result = pd.DataFrame(results)
    result.to_parquet(OUT / "summary.parquet", index=False)
    print(result.round(4).to_string(index=False))


def compare_fixed(audit):
    audit.to_parquet(OUT / "fixed_pool_monthly.parquet", index=False)
    original = pd.read_parquet(OUT / "monthly.parquet").set_index("entry")
    paired = audit[audit.status.eq("ok")].set_index("entry")
    full = original.loc[paired.index]
    assert full.status.eq("ok").all()
    rows = []
    for name, frame in {"fixed": paired, "full_same_dates": full,
                        "full_all_dates": original[original.status.eq("ok")]}.items():
        for era, group in frame.groupby(np.where(frame.index.year < 2020, "early", "recent")):
            delta = (group.adjusted_switch - group.lowvol) * .9995**2
            wide = group.breadth.ge(.7)
            triggered = delta[wide]
            rows.append(dict(pool=name, era=era, months=len(group), wide=int(wide.sum()),
                             changed=int(delta.abs().gt(1e-12).sum()),
                             wins=int(triggered.gt(1e-12).sum()), losses=int(triggered.lt(-1e-12).sum()),
                             monthly_active_pp=100*delta.mean(), triggered_active_pp=100*triggered.mean()))
    result = pd.DataFrame(rows)
    result.to_parquet(OUT / "fixed_pool_summary.parquet", index=False)
    print(result.round(4).to_string(index=False))
    for era, group in paired.groupby(np.where(paired.index.year < 2020, "early", "recent")):
        leaders = group[group.breadth.ge(.7)].dropna(subset=["leaders_still_above_median"])
        print(era, group.index.min().date(), group.index.max().date(),
              "leader observations", int(leaders.leader_count.sum()),
              "retention", np.average(leaders.leaders_still_above_median, weights=leaders.leader_count))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-pool", action="store_true")
    parser.add_argument("--confirm-leaders", action="store_true")
    args = parser.parse_args()
    main(fixed=args.fixed_pool, confirm=args.confirm_leaders)
