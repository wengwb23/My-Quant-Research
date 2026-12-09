"""A-share broad ETF weekday effects, separating gap, session, turnover and shares."""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from audit_low_breadth_a_paths import RESULTS, STORE, CACHE

OUT=RESULTS/"research_market_weekday_flow_results"
CODES={"510050.SH":"上证50","510300.SH":"沪深300","510500.SH":"中证500","512100.SH":"中证1000",
       "562660.SH":"中证2000","159915.SZ":"创业板指","588000.SH":"科创50"}


def panel():
    fields=["date","ts_code","open","close","adj_factor","amount"]
    shares=["date","ts_code","fd_share"]
    historical=[pd.read_parquet(STORE/"daily"/f"{c}.parquet",columns=fields+["fd_share"]) for c in CODES]
    prices=[*sorted(CACHE.glob("*_prices.parquet")),*sorted((CACHE/"dividend_shadow_quotes").glob("*.parquet"))]
    updates=[pd.read_parquet(f,columns=fields).loc[lambda d:d.ts_code.isin(CODES)] for f in prices]
    daily=pd.concat(historical+updates,ignore_index=True).drop_duplicates(["date","ts_code"],keep="last")
    dates=pd.DatetimeIndex(daily.date.unique()).sort_values()
    extra=[]
    for f in sorted(CACHE.glob("*_shares.parquet")):
        q=pd.read_parquet(f)
        q=q[q.ts_code.isin(CODES)].copy()
        q["date"]=pd.to_datetime(q.trade_date.astype(str),format="%Y%m%d")
        extra.append(q[shares])
    s=pd.concat([*[d[shares] for d in historical],*extra],ignore_index=True)
    s=s.dropna(subset=["fd_share"]).drop_duplicates(["date","ts_code"],keep="last")
    shares_by_day=s.pivot(index="date",columns="ts_code",values="fd_share").reindex(dates)
    rows=[]
    for code,g in daily.groupby("ts_code"):
        q=g.set_index("date").reindex(dates)
        op=q.open*q.adj_factor
        cl=q.close*q.adj_factor
        share=shares_by_day[code]
        row=pd.DataFrame(dict(code=code,benchmark=CODES[code],gap=100*(op/cl.shift()-1),
                              intraday=100*(cl/op-1),daily=100*cl.pct_change(fill_method=None),
                              activity=100*(q.amount/q.amount.shift().rolling(20,min_periods=20).mean()-1),
                              share=100*share.pct_change(fill_method=None).where(
                                  q.adj_factor.eq(q.adj_factor.shift())&share.shift().gt(0)),
                              next_gap=100*(op.shift(-1)/cl-1),next_intraday=100*(cl/op-1).shift(-1),
                              next_open_to_5=100*(cl.shift(-5)/op.shift(-1)-1)))
        rows.append(row.reset_index(names="date"))
    return pd.concat(rows,ignore_index=True),dates


def main():
    OUT.mkdir(exist_ok=True)
    data,dates=panel()
    data["week"]=data.date.dt.to_period("W-SUN")
    data["dow"]=data.date.dt.dayofweek
    sessions=pd.Series(dates).groupby(dates.to_period("W-SUN")).size()
    data["full_week"]=data.week.map(sessions).eq(5)
    data["abs_gap"]=data.gap.abs()
    data["abs_daily"]=data.daily.abs()
    data.to_parquet(OUT/"日度宽基量价及份额.parquet",index=False)
    reference=data[data.full_week].copy()
    metrics=["gap","intraday","daily","abs_gap","abs_daily","activity","share",
             "next_gap","next_intraday","next_open_to_5"]
    groups=[]
    for metric in metrics:
        p=reference.pivot(index=["code","week"],columns="dow",values=metric).dropna()
        for j,name in [(0,"周一"),(4,"周五")]:
            # Compare with the same product in the same week; a product's weekly level cancels.
            q=(p[j]-p[[1,2,3]].mean(axis=1)).rename("diff").reset_index()
            groups.append(q.assign(metric=metric,day=name))
    paired=pd.concat(groups,ignore_index=True)
    paired.to_csv(OUT/"同周配对明细.csv",index=False,encoding="utf-8-sig")
    result=[]
    for (metric,day),q in paired.groupby(["metric","day"]):
        for code,g in [("等权宽基",q),*list(q.groupby("code"))]:
            for era,z in [("全部",g),("2015至2019",g[g.week.dt.start_time.dt.year.between(2015,2019)]),
                          ("2020至2025",g[g.week.dt.start_time.dt.year.between(2020,2025)]),
                          ("2026",g[g.week.dt.start_time.dt.year.eq(2026)])]:
                w=z.groupby("week")["diff"].mean()
                if len(w)<12:continue
                fit=sm.OLS(w,np.ones(len(w))).fit(cov_type="HAC",cov_kwds={"maxlags":4})
                lo,hi=np.asarray(fit.conf_int())[0]
                result.append(dict(metric=metric,day=day,code=code,era=era,weeks=len(w),
                                   difference=w.mean(),median=w.median(),
                                   trimmed=w.clip(*w.quantile([.025,.975])).mean(),low=lo,high=hi))
    summary=pd.DataFrame(result)
    summary.to_csv(OUT/"星期效应汇总.csv",index=False,encoding="utf-8-sig")
    complete=data[data.full_week&data.dow.isin([0,4])].dropna(subset=["next_open_to_5","intraday","gap","activity"])
    # The sign and volume are known by the close; the follow-up window starts next morning.
    complete=complete.assign(strength=np.where(complete.intraday.gt(0),"日内上涨","日内未涨"),
                             busy=np.where(complete.activity.ge(0),"活跃","清淡"))
    stats=complete.groupby(["dow","strength","busy","date"]).next_open_to_5.mean().reset_index()
    stats.groupby(["dow","strength","busy"]).next_open_to_5.agg(["size","mean","median"]).to_csv(
        OUT/"量价组合后续五日.csv",encoding="utf-8-sig")
    gaps=data.loc[~data.full_week].copy()
    gap_days=pd.Series(dates,index=dates).diff().dt.days
    gaps["holiday_reopen"]=gaps.date.map(gap_days).ge(4)
    gaps[gaps.holiday_reopen].groupby("dow")[["gap","intraday","activity","share"]].agg(
        ["count","mean"]).to_csv(OUT/"节后复市诊断.csv",encoding="utf-8-sig")
    print(summary[summary.code.eq("等权宽基")].round(3).to_string(index=False))
    print(data.dropna(subset=["daily"]).groupby("code").date.agg(["min","max","size"]).to_string())


if __name__=="__main__":
    main()
