"""One-slot rotation tests on the frozen non-broad ETF signal dates."""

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
from research_etf_extended_history import ROOT, DATA, OUT as HISTORY, CATEGORIES

OUT = ROOT / "research/results/research_etf_rotation_flow_results"


def main():
    panel = pd.read_parquet(ROOT / "research/results/research_etf_broad_validation_results/feature_panel.parquet")
    meta = pd.read_parquet(DATA / "selected_metadata.parquet").set_index("ts_code")
    foreign = (meta.name.fillna("") + " " + meta.benchmark.fillna("")).str.contains(
        "QDII|中韩|韩国|韩交所|沪港深|恒生|香港|港股|跨境", case=False
    )
    panel = panel[panel.category.isin(CATEGORIES) & ~panel.code.isin(meta.index[foreign])]
    columns = ["date", "ts_code", "adj_close", "close", "amount", "prior_record_shares", "share_age_sessions"]
    data = pd.read_parquet(DATA / "research_ready.parquet", columns=columns)
    prices = data.pivot(index="date", columns="ts_code", values="adj_close").sort_index()
    activity = data.pivot(index="date", columns="ts_code", values="amount").reindex_like(prices)
    close = data.pivot(index="date", columns="ts_code", values="close").reindex_like(prices)
    age = data.pivot(index="date", columns="ts_code", values="share_age_sessions").reindex_like(prices)
    shares = data.pivot(index="date", columns="ts_code", values="prior_record_shares").reindex_like(prices).where(age.le(5))
    history = pd.read_parquet(HISTORY / "monthly.parquet").query("status=='ok' and breadth<.7")
    rows = []
    for month in history.itertuples():
        group = panel[panel.signal.eq(month.signal)].sort_values(["amount20", "code"], ascending=[False, True])
        reps = group.drop_duplicates("category").set_index("code").copy()
        i = prices.index.get_loc(month.signal)
        entry = prices.index.get_loc(month.entry)
        rep_codes = reps.index
        r5 = prices.iloc[i][rep_codes] / prices.iloc[i-5][rep_codes] - 1
        amounts = activity[rep_codes].iloc[i-24:i+1]
        ratio = amounts.iloc[-5:].mean().where(amounts.iloc[-5:].count().eq(5))
        ratio /= amounts.iloc[:20].mean().where(amounts.iloc[:20].count().eq(20))
        r = prices[rep_codes].iloc[i-5:i+1].pct_change(fill_method=None).iloc[1:]
        signed = amounts.iloc[-5:].mul(np.sign(r)).sum(min_count=5)
        codes = group.code
        old, new = shares.iloc[i-25][codes], shares.iloc[i-5][codes]
        reference = close.iloc[i-25][codes]
        # Treat large near-integer jumps accompanied by reciprocal price changes as uncertain.
        share_ratio = new / old
        price_ratio = close.iloc[i-5][codes] / reference
        split_suspect = ((share_ratio.ge(1.5) | share_ratio.le(2/3)) &
                         (share_ratio*price_ratio).between(.8,1.2))
        valid = old.gt(0) & new.gt(0) & reference.gt(0) & ~split_suspect
        flow = pd.DataFrame(dict(category=group.set_index("code").category,
                                 start=(old*reference).where(valid),
                                 change=((new-old)*reference).where(valid)))
        totals = flow.groupby("category")[["start","change"]].sum(min_count=1)
        coverage = valid.groupby(flow.category).mean()
        flow_score = (totals.change/totals.start).where(coverage.ge(.8))
        low = month.lowvol_codes.split(",")
        weak = low[-1]
        candidate = (r5.gt(0) & reps.resid_ret20.le(reps.resid_ret20.median()) &
                     reps.resid_ret5.gt(reps.resid_ret5.quantile(.75)) & ~rep_codes.isin(low))
        volume = ratio.gt(1) & ratio.gt(ratio.median()) & signed.gt(0)
        by_flow = reps.category.map(flow_score).gt(0)
        for name, mask in {"price": candidate, "volume": candidate & volume,
                           "flow": candidate & volume & by_flow}.items():
            ranked = reps[mask].sort_values("resid_ret5", ascending=False)
            code = ranked.index[0] if len(ranked) else None
            row = dict(entry=month.entry, rule=name, code=code, displaced=weak,
                       category=reps.at[code,"category"] if code else None,
                       flow_coverage=int(flow_score.notna().sum()))
            for h in (5,10,20,"month"):
                end = month.exit if h=="month" else prices.index[entry+h] if entry+h<len(prices) else None
                if not code:
                    value = 0.
                elif end is None:
                    value = np.nan
                else:
                    r = prices.loc[end,[code,weak]]/prices.loc[month.entry,[code,weak]]-1
                    value = .2*(r[code]-r[weak])
                row[f"active_{h}"] = value
            rows.append(row)
    report = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    report.to_parquet(OUT/"monthly.parquet",index=False)
    for label, data in [("early",report[report.entry.dt.year.lt(2020)]),
                        ("recent",report[report.entry.dt.year.ge(2020)])]:
        for rule, g in data.groupby("rule"):
            active = g[g.code.notna()]
            cols = ["active_5","active_10","active_20","active_month"]
            print(label,rule,len(g),len(active),100*active[cols].mean().round(6),
                  "wins",active.active_month.gt(0).sum(), "worst",100*active.active_month.min(),
                  "flow coverage",g.flow_coverage.median())
    print(report[report.entry.ge("2026-06-01")].to_string(index=False))


if __name__=="__main__":
    main()
