"""Diagnose participation among the original A top five, without reranking missing ETFs."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from audit_low_breadth_a_paths import ROOT, RESULTS, account
sys.path.insert(0, str(ROOT/"src"))
from a_share_store import AShareStore

OUT = RESULTS/"research_low_breadth_constituent_gate_results"


def constituent_features(*, two_windows=False):
    prior = RESULTS/"research_low_breadth_a_paths_results"
    reps = pd.read_parquet(prior/"逐月行业及窗口.parquet")
    reps = reps[reps.scope.eq("全目录分类纠正版")].sort_values(
        ["signal","A20","code"],ascending=[True,False,True]).copy()
    reps["a_rank"]=reps.groupby("signal").cumcount()+1
    if not two_windows:
        reps=reps[reps.a_rank.le(5)]
    ref = ROOT/"data/etf_index_reference_20261120"
    mapping = pd.read_csv(ref/"ETF_index_exact_name_mapping.csv").query("status=='unique_exact_match'").set_index("key").index_codes
    reps["index"] = reps.benchmark_key.map(mapping).fillna(
        reps.benchmark_key.str.replace(r"100$","",regex=True).map(mapping))
    weights = pd.read_parquet(ref/"historical_index_weights.parquet")
    weights["date"] = pd.to_datetime(weights.trade_date)
    snapshots = {k:g for k,g in weights.groupby("index_code")}
    store = AShareStore()
    cal = pd.DatetimeIndex(pd.read_parquet(ROOT/"data/etf_full_history_2010/daily/510300.SH.parquet").date).sort_values()
    rows=[]
    used=set()
    for year, group in reps.groupby(reps.signal.dt.year):
        prices = pd.DataFrame()
        if year>=2020:
            bars=store.bars(start=str(max(pd.Timestamp("2020-01-01"),pd.Timestamp(year-1,11,1)).date()),
                            end=str(group.signal.max().date()),columns=["date","ts_code","close","adj_factor"])
            bars["adjusted"]=(bars.close*bars.adj_factor).where(bars.close.gt(0)&bars.adj_factor.gt(0))
            prices=bars.pivot(index="date",columns="ts_code",values="adjusted")
        for rec in group.to_dict("records"):
            rows.append(rec)
            day=rec["signal"]
            anchor=cal[cal<=day][-21]
            first=cal[cal<=day][-41] if two_windows else anchor
            rec["reason"]="历史股价不足"
            if first not in prices.index or anchor not in prices.index or day not in prices.index: continue
            rec["reason"]="无精确境内指数匹配"
            if rec["index"] not in snapshots or "AH" in rec["benchmark_key"].upper(): continue
            w=snapshots[rec["index"]]
            snap=w.loc[w.date.le(first-pd.Timedelta(days=31)),"date"].max()
            rec["reason"]="历史权重缺失或过旧"
            if pd.isna(snap) or (day-snap).days>150: continue
            v=w[w.date.eq(snap)].set_index("con_code").weight
            rec["reason"]="权重质量不足"
            if not v.index.is_unique or not 98<=v.sum()<=102: continue
            v=v/v.sum()
            ret=(prices.loc[day].reindex(v.index)/prices.loc[anchor].reindex(v.index)-1).dropna()
            if two_windows:
                old=(prices.loc[anchor].reindex(v.index)/prices.loc[first].reindex(v.index)-1).dropna()
                ret=ret.loc[ret.index.intersection(old.index)]
                rec["prior_stock"]=old.reindex(ret.index).median()
            coverage=v.reindex(ret.index).sum()
            rec.update(snapshot=snap,stk_count=len(ret),weight_coverage=coverage)
            rec["reason"]="成分有效行情不足"
            if len(ret)<10 or len(ret)<.8*len(v) or coverage<.95: continue
            used.update(ret.index)
            rec.update(reason="可用",breadth_stocks=ret.gt(0).mean(),median_stock=ret.median(),
                       frozen_weight_return=(ret*v.reindex(ret.index)).sum()/coverage)
    return pd.DataFrame(rows),used


def main():
    data,used=constituent_features()
    OUT.mkdir(exist_ok=True)
    data.to_csv(OUT/"前五行业与历史成分覆盖.csv",index=False,encoding="utf-8-sig")
    cash=set(pd.read_csv(RESULTS/"research_s003_top2_accounts_results/逐月信号核对.csv",parse_dates=["signal"]).signal)
    records=[]
    for (signal,entry),g in data.groupby(["signal","entry"]):
        good=g[g.reason.eq("可用")]
        for h in (5,20):
            if g[f"gross{h}"].isna().any() or good.empty: continue
            passed=good[good.breadth_stocks.gt(.5)]
            failed=good[good.breadth_stocks.le(.5)]
            for cap in (10000,100000):
                def sleeve(basket):
                    # Keep each original 20% budget, with skipped positions held in cash.
                    return sum(account(basket.iloc[[j]],cap/5,h)/5 for j in range(len(basket)))
                diff=(passed[f"gross{h}"].mean()-failed[f"gross{h}"].mean())
                records.append(dict(signal=signal,entry=entry,cash=signal in cash,h=h,cap=cap,
                                    covered=len(good),passes=len(passed),matched_gross=diff,
                                    covered_net=sleeve(good),gated_net=sleeve(passed),
                                    same_exposure=sleeve(good)*len(passed)/len(good)))
    z=pd.DataFrame(records)
    z.to_csv(OUT/"逐月独立双本金对照.csv",index=False,encoding="utf-8-sig")
    print("stocks",len(used),data.reason.value_counts().to_dict())
    q=data[data.reason.eq("可用")]
    print("coverage",len(q),q.code.nunique(),q["index"].nunique(),q.category.nunique(),q.signal.nunique(),q.signal.min(),q.signal.max())
    rows=[]
    for label,g in [("全部",z),("现金",z[z.cash]),("现金剔除六月",z[z.cash & z.entry.ne("2026-06-01")]),
                    ("六月以来",z[z.entry.ge("2026-06-01")]),("现金且五只齐全",z[z.cash & z.covered.eq(5)])]:
        for (h,c),t in g.groupby(["h","cap"]):
            rows.append(dict(sample=label,h=h,cap=c,months=len(t),mixed=t.matched_gross.count(),
                             **{k:100*t[k].mean() for k in ["matched_gross","covered_net","gated_net","same_exposure"]}))
    summary=pd.DataFrame(rows)
    summary.to_csv(OUT/"共同样本结果.csv",index=False,encoding="utf-8-sig")
    print(summary.round(3).to_string(index=False))


if __name__=="__main__":
    main()
