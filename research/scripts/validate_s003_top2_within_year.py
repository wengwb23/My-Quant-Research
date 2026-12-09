"""Exact frequency-matched comparison on completed, actionable dividend months."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1] / "results"
SOURCE = ROOT / "research_s003_pool_size_control_results" / "逐月触发与同标的收益.csv"
ORIGIN = ROOT / "research_s003_trigger_origin_results" / "逐月信号及收益.csv"
OUT = ROOT / "research_s003_top2_within_year_results"


def compare(frame):
    distribution = np.zeros(1)
    informative = 0
    for _, group in frame.groupby(["year", "code"]):
        count = int(group.top2.sum())
        if 0 < count < len(group):
            informative += 1
        choices = [sum(values) for values in combinations(group.reference_net, count)]
        distribution = (distribution[:, None] + choices).ravel()
    observed = frame.loc[frame.top2, "reference_net"].sum()
    return dict(months=len(frame), bought=int(frame.top2.sum()), mixed_groups=informative,
                allocations=len(distribution), observed_pp=100 * observed,
                placebo_mean_pp=100 * distribution.mean(),
                advantage_pp=100 * (observed - distribution.mean()),
                tail_fraction=np.mean(distribution >= observed - 1e-12))


def main():
    data = pd.read_csv(SOURCE)
    # With at most two representatives, restricting the gate cannot change a trade.
    data = data.loc[data.trigger & (data.n > 2)].copy()
    assert data.error.isna().all() and data.reference_net.notna().all()
    assert not data.duplicated(["scope", "entry", "capital"]).any()
    data["year"] = data.entry.str[:4]
    rows = []
    for (scope, capital), group in data.groupby(["scope", "capital"]):
        samples = {"全部": group, "2026年6月起": group[group.entry >= "2026-06-01"],
                   "剔除2026年6月和7月": group[~group.entry.str[:7].isin(["2026-06", "2026-07"])]}
        for year in sorted(group.year.unique()):
            samples["剔除" + year + "年"] = group[group.year != year]
        for label, sample in samples.items():
            rows.append(dict(scope=scope, capital=capital, sample=label, **compare(sample)))
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "同年同标的等次数检验.csv", index=False, encoding="utf-8-sig")
    data.to_csv(OUT / "可区分月份.csv", index=False, encoding="utf-8-sig")
    origin = pd.read_csv(ORIGIN)
    origin = origin.loc[origin.error.isna() & origin.reference_net.notna()].copy()
    events = []
    for label, mask, direction in [
        ("仅后排达标", origin["全池"] & ~origin["同期前两名"], -1),
        ("仅第二名达标", origin["同期前两名"] & ~origin["仅龙头"], 1),
    ]:
        cases = origin.loc[mask, ["scope", "entry", "capital", "code", "reference_net"]].copy()
        cases["event"] = label
        cases["net_difference"] = direction * cases.reference_net
        events.append(cases)
    events = pd.concat(events, ignore_index=True)
    events.to_csv(OUT / "历史分歧事件.csv", index=False, encoding="utf-8-sig")
    rows = []
    for (scope, capital, event), group in events.groupby(["scope", "capital", "event"]):
        delta = group.net_difference
        rows.append(dict(scope=scope, capital=capital, event=event, months=len(group),
                         wins=int(delta.gt(0).sum()), losses=int(delta.lt(0).sum()),
                         total_pp=100 * delta.sum(), largest_gain_month=group.loc[delta.idxmax(), "entry"],
                         excluding_largest_gain_pp=100 * (delta.sum() - delta.max())))
    pd.DataFrame(rows).to_csv(OUT / "历史分歧事件汇总.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
