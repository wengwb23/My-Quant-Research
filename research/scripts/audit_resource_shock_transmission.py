"""Date-aligned commodity shock events and subsequent ETF excess returns."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from audit_low_breadth_a_paths import ROOT, RESULTS, STORE, CACHE
from audit_resource_commodity_confirmation import MAP

OUT=RESULTS/"research_resource_shock_transmission_results"


def panel():
    reps=pd.read_parquet(RESULTS/"research_extended_price_history_results/industry_representatives.parquet")
    reps=reps[reps.scope.isin(["全目录分类纠正版","原720重建遗留版"]) & reps.category.isin(MAP)].copy()
    assert not reps.duplicated(["scope","signal","category"]).any()
    codes=set(reps.code)|{"510300.SH"}
    files=[STORE/"daily"/f"{c}.parquet" for c in sorted(codes)]+sorted(CACHE.glob("*_prices.parquet"))
    columns=["date","ts_code","adj_close"]
    quotes=pd.concat([pd.read_parquet(f,columns=columns).loc[lambda d:d.ts_code.isin(codes)]
                      for f in files if f.exists()])
    px=quotes.drop_duplicates(["date","ts_code"],keep="last").pivot(
        index="date",columns="ts_code",values="adj_close").sort_index().dropna(subset=["510300.SH"])
    ret=px.pct_change(fill_method=None)
    next_ret={h:px.shift(-h-1)/px.shift(-1)-1 for h in [1,5]}
    market=ret["510300.SH"]
    prior_market=px["510300.SH"].shift()/px["510300.SH"].shift(21)-1
    raw=[]
    for name,code in MAP.items():
        q=pd.read_parquet(ROOT/"data/resource_futures"/f"{code}.parquet")
        q["date"]=pd.to_datetime(q.trade_date,format="%Y%m%d")
        q=q.set_index("date").sort_index().reindex(px.index)
        daily=q.settle.div(q.pre_settle).sub(1).where(q.vol.gt(0)&q.settle.gt(0)&q.pre_settle.gt(0))
        prior=daily.shift().rolling(60,min_periods=60)
        z=(daily-prior.mean())/prior.std()
        flag=(q.pre_settle/q.settle.shift()-1).abs().gt(.005) | q.settle.shift().isna()
        for scope,g in reps[reps.category.eq(name)].groupby("scope"):
            # Use this month's pre-frozen representative. A missing month does not inherit a stale row.
            choices=g.assign(month=g.entry.dt.to_period("M")).set_index("month")
            for month,days in pd.Series(px.index,index=px.index).groupby(px.index.to_period("M")):
                if month not in choices.index: continue
                row=choices.loc[month]
                days=pd.DatetimeIndex(days[days.ge(row.entry)])
                code=row.code
                if code not in px: continue
                t=pd.DataFrame(dict(scope=scope,category=name,code=code,date=days,
                                    weak=bool(row.breadth<.7),commodity=daily.reindex(days).to_numpy(),
                                    z=z.reindex(days).to_numpy(),roll_flag=flag.reindex(days).to_numpy(),
                                    market=market.reindex(days).to_numpy(),
                                    prior_market=prior_market.reindex(days).to_numpy(),
                                    etf=ret[code].reindex(days).to_numpy()))
                t["pre_entry_excess"]=(ret[code]-market).shift(-1).reindex(days).to_numpy()
                for h,p in next_ret.items():
                    t[f"etf{h}"]=p[code].reindex(days).to_numpy()
                    t[f"excess{h}"]=(p[code]-p["510300.SH"]).reindex(days).to_numpy()
                raw.append(t)
    return pd.concat(raw,ignore_index=True)


def main():
    OUT.mkdir(exist_ok=True)
    d=panel()
    d["same_excess"]=d.etf-d.market
    d["lagging"]=d.same_excess.le(0).astype(int)
    d["shock"]=(d.z.ge(2)&d.commodity.gt(0)).astype(int)
    d.to_parquet(OUT/"逐日覆盖.parquet",index=False)
    rows=[]; models=[]
    for scope,g in d.groupby("scope"):
        for h in (1,5):
            label=f"excess{h}"
            # Use common valid dates, then audit flagged main-contract discontinuities separately.
            good=g.dropna(subset=[label,"same_excess","z","prior_market"])
            clean=good[~good.roll_flag]
            for name,frame in [("全部",clean),("低广度",clean[clean.weak]),
                               ("2022年以前",clean[clean.date.dt.year.lt(2022)]),
                               ("2022年以后",clean[clean.date.dt.year.ge(2022)]),
                               ("含潜在换月",good)]:
                events=frame[frame.shock.eq(1)]
                for lag,q in events.groupby("lagging"):
                    date_returns=q.groupby("date")[[label,f"etf{h}","same_excess","pre_entry_excess"]].mean()
                    rows.append(dict(scope=scope,h=h,sample=name,lagging=lag,n=len(q),
                                     dates=len(date_returns),etfs=q.code.nunique(),
                                     **(100*date_returns.mean()).to_dict()))
                fit=smf.ols(f"{label}~shock*lagging+same_excess+market+prior_market+C(category)+C(year)",
                            frame.assign(year=frame.date.dt.year)).fit(
                                cov_type="cluster",cov_kwds={"groups":frame.date.dt.to_period("M")})
                interval=fit.conf_int().loc["shock:lagging"]
                models.append(dict(scope=scope,h=h,sample=name,n=len(frame),shock_count=len(events),
                                   interaction=100*fit.params["shock:lagging"],lo=100*interval.iloc[0],
                                   hi=100*interval.iloc[1]))
    summary=pd.DataFrame(rows)
    summary.to_csv(OUT/"冲击后收益.csv",index=False,encoding="utf-8-sig")
    result=pd.DataFrame(models)
    result.to_csv(OUT/"普通回补对照.csv",index=False,encoding="utf-8-sig")
    print(summary[summary.scope.eq("全目录分类纠正版")].round(3).to_string(index=False))
    print(result[result.scope.eq("全目录分类纠正版")].round(3).to_string(index=False))


if __name__=="__main__":
    main()
