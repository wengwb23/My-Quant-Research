"""One vote per benchmark from all eligible ETF products, with matched-week comparisons."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from audit_low_breadth_a_paths import RESULTS, STORE, CACHE


OUT=RESULTS/"research_friday_share_expanded_universe_results"
FAMILIES={
    "大盘及综合": ["上证50","上证180","沪深300","深证100","中证A50","中证A500","中证A100","中证800","中证全指"],
    "中小盘": ["中证500","中证1000","中证2000","国证2000"],
    "成长板": ["创业板","科创50","科创100","创业板50"],
}
ORIGINAL={"上证50","沪深300","中证500","中证1000","中证2000","创业板","科创50"}
ALIASES={"上海证券交易所50成份指数":"上证50","上海证券交易所180成份指数":"上证180",
         "深证成份指数":"深证成指","中证小盘500指数":"中证500","上证科创板50成份指数":"科创50",
         "上证科创板100指数":"科创100","创业板指数P":"创业板","深证100价格指数":"深证100"}


def histories(catalog,days):
    fields=["date","ts_code","open","close","adj_factor","amount"]
    s_cols=["date","ts_code","fd_share"]
    sources=[STORE/"daily"/f"{c}.parquet" for c in catalog.index]
    historical=[pd.read_parquet(f,columns=fields+["fd_share"]) for f in sources if f.exists()]
    current=[pd.read_parquet(f,columns=fields).loc[lambda q:q.ts_code.isin(catalog.index)]
             for f in sorted(CACHE.glob("*_prices.parquet"))+
             sorted((CACHE/"dividend_shadow_quotes").glob("*.parquet"))]
    share_parts=[q[s_cols] for q in historical]
    for file in sorted(CACHE.glob("*_shares.parquet")):
        q=pd.read_parquet(file)
        q=q[q.ts_code.isin(catalog.index)].copy()
        q["date"]=pd.to_datetime(q.trade_date.astype(str),format="%Y%m%d")
        share_parts.append(q[s_cols])
    s=pd.concat(share_parts).dropna(subset=["fd_share"]).drop_duplicates(["date","ts_code"],keep="last")
    shares=s.pivot(index="date",columns="ts_code",values="fd_share").reindex(days)
    prices=pd.concat([*historical,*current]).drop_duplicates(["date","ts_code"],keep="last")
    weeks=days.to_period("W-SUN")
    counts=pd.Series(days).groupby(weeks).size()
    rows=[]
    for code,g in prices.groupby("ts_code"):
        q=g.set_index("date").reindex(days)
        f=shares[code] if code in shares else pd.Series(index=days,dtype=float)
        close=q.close*q.adj_factor
        listed=catalog.at[code,"listed"]
        ended=catalog.at[code,"ended"]
        eligible=(days>=listed)&(pd.isna(ended)|(days<ended))
        valid=eligible & (
            counts.reindex(weeks).to_numpy()==5)&(days.dayofweek==4)
        r=pd.DataFrame(dict(date=days,code=code,liquidity=q.amount.rolling(20,min_periods=20).mean().to_numpy(),
                            delta=(f-f.shift()).to_numpy(),mark=q.close.shift().to_numpy(),
                            prior=f.shift().to_numpy(),friday=(close/close.shift()-1).to_numpy(),
                            mon=(q.close/q.open-1).shift(-1).to_numpy(),
                            valid_factor=q.adj_factor.eq(q.adj_factor.shift()).to_numpy()))
        rows.append(r[valid])
    products=pd.concat(rows,ignore_index=True).join(catalog[["benchmark_id","family"]],on="code")
    products["usable"]=products.liquidity.ge(5000)&products.prior.gt(0)&products.mark.gt(0)&products.valid_factor&(
        products[["delta","friday","mon"]].notna().all(axis=1))
    return products


def broad_catalog():
    catalog=pd.read_parquet(STORE/"catalog.parquet").set_index("ts_code")
    family={key:label for label,values in FAMILIES.items() for key in values}
    key=catalog.benchmark.fillna("").str.replace(r"\s|×100%|收益率|\(价格\)","",regex=True)
    catalog["benchmark_id"]=key.map(ALIASES).fillna(key.str.removesuffix("指数"))
    catalog["family"]=catalog.benchmark_id.map(family)
    catalog=catalog[catalog.family.notna()&catalog.fund_type.eq("股票型")].copy()
    catalog["listed"]=pd.to_datetime(catalog.list_date,errors="coerce")
    catalog["ended"]=pd.to_datetime(catalog.delist_date,errors="coerce")
    return catalog


def main():
    catalog=broad_catalog()
    trade=pd.concat([pd.read_parquet(STORE/"trade_calendar.parquet"),
                     pd.read_parquet(RESULTS/"research_current_gold_defense_results/补充交易日历.parquet")])
    trade=trade.drop_duplicates("cal_date",keep="last")
    days=pd.DatetimeIndex(pd.to_datetime(trade.loc[trade.is_open.astype(int).eq(1),"cal_date"])).sort_values()
    days=days[(days>="2010-01-01")&(days<="2026-12-04")]
    OUT.mkdir(exist_ok=True)
    catalog[["benchmark","benchmark_id","family","listed","ended"]].to_csv(
        OUT/"宽基目录与固定分类.csv",encoding="utf-8-sig")
    products=histories(catalog,days)
    products.to_parquet(OUT/"逐基金覆盖.parquet",index=False)
    v=products[products.usable].copy()
    v["net_value"]=v.delta*v.mark
    v["assets"]=v.prior*v.mark
    # An index receives one vote from the net value across its available products.
    idx=v.groupby(["date","benchmark_id","family"],as_index=False).agg(products=("code","size"),
        net=("net_value","sum"),assets=("assets","sum"))
    representatives=v.sort_values(["liquidity","code"],ascending=[False,True]).drop_duplicates(["date","benchmark_id"])
    idx=idx.merge(representatives[["date","benchmark_id","code","friday","mon"]],on=["date","benchmark_id"],
                  validate="one_to_one")
    idx.to_csv(OUT/"逐指数一票.csv",index=False,encoding="utf-8-sig")
    results=[]
    for pool,z in [("原七指数多产品",idx[idx.benchmark_id.isin(ORIGINAL)]),("扩展宽基",idx)]:
        for date,g in z.groupby("date"):
            check=g.net.gt(0)
            style=check.groupby(g.family).mean()
            if len(g)<3 or len(style)<2:continue
            results.append(dict(date=date,pool=pool,products=g.products.sum(),indexes=len(g),styles=len(style),
                                flow=100*g.net.sum()/g.assets.sum(),breadth=check.mean(),
                                signal=int(check.mean()>.5 and style.gt(.5).sum()>=2),
                                fri=100*g.friday.mean(),mon=100*g.mon.mean()))
    signals=pd.DataFrame(results)
    # Labels are computed for a fixed broad ETF irrespective of which funds cast a vote.
    d=pd.read_parquet(RESULTS/"research_market_weekday_flow_results/日度宽基量价及份额.parquet")
    d=d[d.code.eq("510300.SH")].sort_values("date")
    d["tue_day"]=d.next_intraday.shift(-1)
    d["tue_to_wed"]=100*((1+d.tue_day/100)*(1+d.daily.shift(-3)/100)-1)
    d["valid"]=d.date.shift(-1).dt.dayofweek.eq(0)&d.date.shift(-2).dt.dayofweek.eq(1)&d.date.shift(-3).dt.dayofweek.eq(2)
    e=signals.merge(d.loc[d.valid,["date","tue_day","tue_to_wed"]],on="date",validate="many_to_one")
    e=e.dropna(subset=["tue_day","tue_to_wed"])
    e["year"]=e.date.dt.year
    e.to_csv(OUT/"扩池共同标签.csv",index=False,encoding="utf-8-sig")
    old=pd.read_csv(RESULTS/"research_friday_share_amount_vs_breadth_results/共同日期扩散及金额.csv",parse_dates=["date"])
    out=[]
    for pool,g in e.groupby("pool"):
        own=g[g.fri.le(0)&g.mon.gt(0)]
        common=g[g.date.isin(old.date)]
        common=common.merge(old[["date","signal"]].rename(columns={"signal":"original"}),on="date",validate="one_to_one")
        for label,q in [("自行判定环境",own),("共同日期",common),("原样本之外",own[~own.date.isin(old.date)]),
                        ("2020至2025",own[own.year.between(2020,2025)])]:
            for y in ["tue_day","tue_to_wed"]:
                for signal in ["signal","original"] if label=="共同日期" else ["signal"]:
                    yes,no=q[q[signal].eq(1)][y],q[q[signal].eq(0)][y]
                    effect=lo=hi=np.nan
                    if min(len(yes),len(no))>=4 and len(q)>=20:
                        fit=smf.ols(f"{y}~{signal}+fri+mon+flow+C(year)",q).fit(
                            cov_type="cluster",cov_kwds={"groups":q.date.dt.to_period("M")})
                        lo,hi=fit.conf_int().loc[signal]
                        effect=fit.params[signal]
                    out.append(dict(pool=pool,sample=label,target=y,definition=signal,n=len(q),
                                    triggered=len(yes),trigger_mean=yes.mean(),other_mean=no.mean(),
                                    effect=effect,lo=lo,hi=hi,
                                    products_min=q.products.min(),products_max=q.products.max(),
                                    indexes_min=q.indexes.min(),indexes_max=q.indexes.max()))
    stats=pd.DataFrame(out)
    stats.to_csv(OUT/"共同日期扩池检验.csv",index=False,encoding="utf-8-sig")
    print("coverage",len(catalog),products.code.nunique(),v.code.nunique(),idx.benchmark_id.nunique(),
          idx.date.min(),idx.date.max())
    print(stats.round(3).to_string(index=False))


if __name__=="__main__":
    main()
