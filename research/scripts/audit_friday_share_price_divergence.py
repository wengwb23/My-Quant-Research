"""Friday breadth of ETF share creation when the price basket is flat or falling."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from audit_market_weekday_flow import OUT as WEEKDAY
from audit_low_breadth_a_paths import RESULTS


OUT=RESULTS/"research_friday_share_price_divergence_results"
STYLE={"510050.SH":"大盘","510300.SH":"大盘","510500.SH":"中小盘","512100.SH":"中小盘",
       "562660.SH":"中小盘","159915.SZ":"成长板","588000.SH":"成长板"}


def main():
    data=pd.read_parquet(WEEKDAY/"日度宽基量价及份额.parquet").sort_values(["code","date"])
    by_fund=data.groupby("code",sort=False)
    # Friday+2 open to its fifth holding-day close (Tuesday to the following Monday in a normal week).
    data["delayed5"]=by_fund.next_open_to_5.shift(-1)
    data["delayed_intraday"]=by_fund.next_intraday.shift(-1)
    data["delayed_t1"]=100*((1+data.delayed_intraday/100)*(1+by_fund.daily.shift(-3)/100)-1)
    data["style"]=data.code.map(STYLE)
    dates=data.date.drop_duplicates().sort_values()
    session=pd.Series(dates.to_numpy(),index=dates)
    data["next_date"]=data.date.map(session.shift(-1))
    data["delayed_date"]=data.date.map(session.shift(-2))
    q=data.loc[data.full_week].dropna(subset=["share","daily","activity","next_gap","next_intraday",
                                            "next_open_to_5","delayed5","delayed_intraday","delayed_t1"]).copy()
    q["positive"]=q.share.gt(0)
    styles=q.groupby(["date","style"]).positive.mean().gt(.5).groupby("date").agg(["sum","size"])
    daily=q.groupby("date").agg(funds=("code","size"),price=("daily","mean"),activity=("activity","mean"),
                                share_up=("positive","mean"),share_mean=("share","mean"),
                                next_gap=("next_gap","mean"),next_intraday=("next_intraday","mean"),
                                next5=("next_open_to_5","mean"),delayed5=("delayed5","mean"),
                                delayed_intraday=("delayed_intraday","mean"),
                                delayed_t1=("delayed_t1","mean"),
                                next_date=("next_date","first"),delayed_date=("delayed_date","first"))
    daily=daily.join(styles.rename(columns={"sum":"styles_up","size":"style_count"}))
    daily=daily.loc[daily.funds.ge(3)&daily.style_count.ge(2)].copy()
    daily["friday"]=(daily.index.dayofweek==4).astype(int)
    daily["weekday"]=daily.index.dayofweek
    daily["majority"]=(daily.share_up.gt(.5)&daily.styles_up.ge(2)).astype(int)
    daily["falling"]=daily.price.le(0)
    daily["year"]=daily.index.year
    OUT.mkdir(exist_ok=True)
    daily.to_csv(OUT/"逐日共同样本.csv",encoding="utf-8-sig")
    rows=[]; regressions=[]
    metrics=["next_gap","next_intraday","next5","delayed_intraday","delayed_t1","delayed5"]
    for label,g in [("全部",daily),("剔除2026",daily[daily.year.lt(2026)]),
                    ("2020至2025",daily[daily.year.between(2020,2025)]),
                    ("2026",daily[daily.year.eq(2026)]),
                    ("完整下周一周二",daily[(daily.next_date.dt.dayofweek==0)&(daily.delayed_date.dt.dayofweek==1)])]:
        down=g[g.falling]
        for title,k in [("周五下跌或持平",down[down.friday.eq(1)]),
                        ("非周五下跌或持平",down[down.friday.eq(0)])]:
            for mode,z in k.groupby("majority"):
                rows.append(dict(sample=label,condition=title,pass_signal=mode,n=len(z),
                                 **z[metrics].mean().to_dict()))
        for y in metrics:
            friday=down[down.friday.eq(1)]
            if friday.majority.sum()<5:continue
            controls="price+activity+C(style_count)+C(year)"
            for mode,z,formula,term in [
                ("同类周五",friday,f"{y}~majority+{controls}","majority"),
                ("周五相对其他日",down,f"{y}~majority+majority:friday+C(weekday)+{controls}","majority:friday")]:
                if mode=="周五相对其他日" and z.friday.nunique()<2:continue
                fit=smf.ols(formula,z).fit(cov_type="cluster",cov_kwds={"groups":z.index.to_period("M")})
                it=fit.conf_int().loc[term]
                regressions.append(dict(sample=label,comparison=mode,target=y,n=len(z),
                                        delta=fit.params[term],low=it.iloc[0],high=it.iloc[1]))
    s=pd.DataFrame(rows)
    s.to_csv(OUT/"份额与价格背离结果.csv",index=False,encoding="utf-8-sig")
    a=pd.DataFrame(regressions)
    a.to_csv(OUT/"控制价格与活跃度.csv",index=False,encoding="utf-8-sig")
    print(s.round(3).to_string(index=False))
    print(a[a["sample"].eq("全部")].round(3).to_string(index=False))
    print("dates",daily.index.min(),daily.index.max(), "style counts", daily.style_count.value_counts().to_dict())


if __name__=="__main__":
    main()
