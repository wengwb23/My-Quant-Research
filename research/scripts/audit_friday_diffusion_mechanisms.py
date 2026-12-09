"""Positive-flow placebo, style necessity, and common-date index universe disagreements."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from audit_low_breadth_a_paths import RESULTS
from audit_friday_share_expanded_universe import ORIGINAL


OUT=RESULTS/"research_friday_diffusion_mechanisms_results"
LARGE="大盘及综合"
SMALL="中小盘"
GROWTH="成长板"


def matched_positive(data):
    rows=[]
    columns=["prior","mon","mon_gap","weighted_share","activity"]
    for year,g in data.groupby("year"):
        rank=g[columns].rank(pct=True)
        high=g[g.signal.eq(1)]
        low=g[g.signal.eq(0)]
        candidates=[]
        for i in high.index:
            for j in low.index:
                gap=(rank.loc[i]-rank.loc[j]).abs()
                if gap.max()<=.35:candidates.append((gap.sum(),i,j))
        used=set()
        for gap,i,j in sorted(candidates):
            if i in used or j in used: continue
            used.update([i,j])
            a,b=g.loc[i],g.loc[j]
            rows.append(dict(year=year,trigger=a.date,control=b.date,distance=gap,
                             tue_day=a.tue_day-b.tue_day,tue_to_wed=a.tue_to_wed-b.tue_to_wed))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    d=pd.read_csv(RESULTS/"research_friday_share_amount_vs_breadth_results/共同日期扩散及金额.csv",
                  parse_dates=["date"])
    p=d[d.weighted_share.gt(0)].copy()
    estimates=[]
    for sample,q in [("全部",p),("剔除2026",p[p.year.lt(2026)]),
                     ("2020至2025",p[p.year.between(2020,2025)])]:
        for y in ["tue_day","tue_to_wed"]:
            fit=smf.ols(f"{y}~signal+mon+mon_gap+prior+activity+weighted_share+C(year)",q).fit(
                cov_type="cluster",cov_kwds={"groups":q.date.dt.to_period("M")})
            lo,hi=fit.conf_int().loc["signal"]
            estimates.append(dict(sample=sample,target=y,n=len(q),trigger=int(q.signal.sum()),
                                  effect=fit.params["signal"],lo=lo,hi=hi))
    pd.DataFrame(estimates).to_csv(OUT/"净额为正时的扩散增量.csv",index=False,encoding="utf-8-sig")
    paired=matched_positive(p)
    paired.to_csv(OUT/"同年同状态匹配.csv",index=False,encoding="utf-8-sig")
    root=RESULTS/"research_friday_share_expanded_universe_results"
    idx=pd.read_csv(root/"逐指数一票.csv",parse_dates=["date"])
    idx["up"]=idx.net.gt(0)
    style_panel=idx.groupby(["date","family"]).up.mean().unstack().dropna()
    style_panel["large"]=style_panel[LARGE].gt(.5)
    style_panel["small_growth"]=style_panel[SMALL].gt(.5)&style_panel[GROWTH].gt(.5)
    cross=d.merge(style_panel[["large","small_growth"]],left_on="date",right_index=True,validate="one_to_one")
    cross.to_csv(OUT/"大盘与其他两组逐周.csv",index=False,encoding="utf-8-sig")
    cross.groupby(["large","small_growth"])[["tue_day","tue_to_wed"]].agg(["size","mean"]).to_csv(
        OUT/"大盘参与四格表.csv",encoding="utf-8-sig")
    both=pd.read_csv(root/"扩池共同标签.csv",parse_dates=["date"])
    a=both.pivot(index="date",columns="pool",values="signal").dropna()
    split=d.merge(a,left_on="date",right_index=True,validate="one_to_one")
    split["disagree"]=split["原七指数多产品"].ne(split["扩展宽基"])
    disagreements=[]
    for r in split[split.disagree].to_dict("records"):
        q=idx[idx.date.eq(r["date"])]
        new=q[~q.benchmark_id.isin(ORIGINAL)]
        old=q[q.benchmark_id.isin(ORIGINAL)]
        assert len(new)>0
        old_styles=old.groupby("family").up.mean().gt(.5)
        new_styles=q.groupby("family").up.mean().gt(.5)
        disagreements.append(dict(r,old_n=len(old),added_n=len(new),old_up=old.up.mean(),
                                  added_up=new.up.mean(),old_positive_styles=int(old_styles.sum()),
                                  expanded_positive_styles=int(new_styles.sum()),
                                  crosses_majority=bool((old.up.mean()>.5)!=(q.up.mean()>.5)),
                                  crosses_style_gate=bool((old_styles.sum()>=2)!=(new_styles.sum()>=2)),
                                  added_codes="|".join(new.benchmark_id)))
    report=pd.DataFrame(disagreements)
    report.to_csv(OUT/"七指数与十六指数分歧逐周.csv",index=False,encoding="utf-8-sig")
    print(pd.DataFrame(estimates).round(3).to_string(index=False))
    print("matched",len(paired),paired[["tue_day","tue_to_wed"]].mean().round(3).to_dict())
    print(cross.groupby(["large","small_growth"])[["tue_day","tue_to_wed"]].agg(["size","mean"]).round(3))
    print(report.groupby(["原七指数多产品","扩展宽基"])[["tue_day","tue_to_wed",
        "crosses_majority","crosses_style_gate"]].agg(["size","mean"]).round(3).to_string())


if __name__=="__main__":
    main()
