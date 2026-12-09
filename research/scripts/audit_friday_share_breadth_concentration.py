"""Remove a large ETF before computing the Friday breadth signal on common weeks."""
import pandas as pd
import statsmodels.formula.api as smf
from audit_low_breadth_a_paths import RESULTS
from audit_friday_share_price_divergence import STYLE
from audit_friday_share_amount_vs_breadth import prior_assets


OUT=RESULTS/"research_friday_share_breadth_concentration_results"
MARKET="510300.SH"


def signal(q):
    positive=q.share.gt(0)
    styles=positive.groupby(q["style"]).mean().gt(.5)
    if len(q)<3 or len(styles)<2:
        return None
    return int(positive.mean()>.5 and styles.sum()>=2)


def main():
    q=pd.read_parquet(RESULTS/"research_market_weekday_flow_results/日度宽基量价及份额.parquet")
    dates=pd.DatetimeIndex(q.date.unique()).sort_values()
    q=q.sort_values(["code","date"])
    group=q.groupby("code")
    q["delayed5"]=group.next_open_to_5.shift(-1)
    q["delayed_intraday"]=group.next_intraday.shift(-1)
    q["delayed_t1"]=100*((1+q.delayed_intraday/100)*(1+group.daily.shift(-3)/100)-1)
    q=q.merge(prior_assets(dates),left_on=["date","code"],right_index=True,how="left")
    q=q.loc[q.full_week&q.dow.eq(4)].dropna(subset=["share","prior_assets","daily","activity",
        "next_gap","next_intraday","next_open_to_5","delayed5","delayed_intraday","delayed_t1"])
    q=q[q.prior_assets.gt(0)].copy()
    q["style"]=q.code.map(STYLE)
    data=pd.read_csv(RESULTS/"research_friday_share_amount_vs_breadth_results/共同日期扩散及金额.csv",
                     parse_dates=["date"])
    rows=[]
    for day,g in q[q.date.isin(data.date)].groupby("date"):
        largest=g.sort_values(["prior_assets","code"],ascending=[False,True]).iloc[0].code
        positive=g.assign(net=g.prior_assets*g.share/100)
        bulk=positive.sort_values(["net","code"],ascending=[False,True]).iloc[0].code
        rows.append(dict(date=day,base=signal(g),largest=largest,biggest_creation=bulk,
                         no_300=signal(g[g.code.ne(MARKET)]),
                         no_largest=signal(g[g.code.ne(largest)]),
                         no_biggest_creation=signal(g[g.code.ne(bulk)]),
                         no_large_style=signal(g[g["style"].ne("大盘")])))
    merged=data.merge(pd.DataFrame(rows),on="date",validate="one_to_one")
    assert merged.base.eq(merged.signal).all()
    common=merged.dropna(subset=["no_300","no_largest","no_biggest_creation"]).copy()
    OUT.mkdir(exist_ok=True)
    merged.to_csv(OUT/"共同日期与移除基金.csv",index=False,encoding="utf-8-sig")
    estimates=[]
    tighter=common.dropna(subset=["no_large_style"])
    for tag,g in [("全部共同日期",common),("剔除2026",common[common.year.lt(2026)]),
                  ("2020至2025",common[common.year.between(2020,2025)]),("剔除整类共同日期",tighter)]:
        for target in ("tue_day","tue_to_wed"):
            variants=(["base","no_large_style"] if tag=="剔除整类共同日期"
                      else ["base","no_300","no_largest","no_biggest_creation"])
            for col in variants:
                fit=smf.ols(f"{target}~{col}+weighted_share+mon+mon_gap+prior+activity+C(year)",g).fit(
                    cov_type="cluster",cov_kwds={"groups":g.date.dt.to_period("M")})
                lo,hi=fit.conf_int().loc[col]
                estimates.append(dict(sample=tag,target=target,definition=col,n=len(g),
                                      signals=int(g[col].sum()),flipped=int(g[col].ne(g.base).sum()),
                                      effect=fit.params[col],low=lo,high=hi))
    summary=pd.DataFrame(estimates)
    summary.to_csv(OUT/"共同日期稳健性.csv",index=False,encoding="utf-8-sig")
    print(summary.round(3).to_string(index=False))
    print("largest",common.largest.value_counts().to_dict())


if __name__=="__main__":
    main()
