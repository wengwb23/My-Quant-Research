"""Distinguish breadth of ETF share creation from size-weighted share creation."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from audit_low_breadth_a_paths import ROOT, RESULTS, STORE, CACHE
from audit_friday_share_price_divergence import STYLE

OUT=RESULTS/"research_friday_share_amount_vs_breadth_results"


def prior_assets(dates):
    price_fields=["date","ts_code","close"]
    share_fields=["date","ts_code","fd_share"]
    historic=[pd.read_parquet(STORE/"daily"/f"{c}.parquet",columns=share_fields+["close"]) for c in STYLE]
    prices=[*[d[price_fields] for d in historic],
            *[pd.read_parquet(p,columns=price_fields).loc[lambda x:x.ts_code.isin(STYLE)]
              for p in sorted(CACHE.glob("*_prices.parquet"))+
              sorted((CACHE/"dividend_shadow_quotes").glob("*.parquet"))]]
    shares=[d[share_fields] for d in historic]
    for file in sorted(CACHE.glob("*_shares.parquet")):
        q=pd.read_parquet(file)
        q=q[q.ts_code.isin(STYLE)].copy()
        q["date"]=pd.to_datetime(q.trade_date.astype(str),format="%Y%m%d")
        shares.append(q[share_fields])
    p=pd.concat(prices).drop_duplicates(["date","ts_code"],keep="last").pivot(
        index="date",columns="ts_code",values="close").reindex(dates)
    s=pd.concat(shares).dropna(subset=["fd_share"]).drop_duplicates(["date","ts_code"],keep="last").pivot(
        index="date",columns="ts_code",values="fd_share").reindex(dates)
    return (p*s).shift().stack().rename("prior_assets").rename_axis(["date","code"])


def main():
    d=pd.read_parquet(RESULTS/"research_market_weekday_flow_results/日度宽基量价及份额.parquet")
    known=pd.DatetimeIndex(d.date.unique()).sort_values()
    d=d.sort_values(["code","date"])
    by_fund=d.groupby("code")
    d["delayed5"]=by_fund.next_open_to_5.shift(-1)
    d["delayed_intraday"]=by_fund.next_intraday.shift(-1)
    d["delayed_t1"]=100*((1+d.delayed_intraday/100)*(1+by_fund.daily.shift(-3)/100)-1)
    d=d.merge(prior_assets(known),left_on=["date","code"],right_index=True,how="left")
    d=d.loc[d.full_week&d.dow.eq(4)].dropna(subset=["share","prior_assets","daily","activity","next_gap",
        "next_intraday","next_open_to_5","delayed5","delayed_intraday","delayed_t1"])
    d=d[d.prior_assets.gt(0)].assign(net_proxy=lambda q:q.prior_assets*q.share/100)
    funds=d.groupby("date").agg(n_funds=("code","size"),asset_base=("prior_assets","sum"),
                                 net_proxy=("net_proxy","sum"))
    funds["weighted_share"]=100*funds.net_proxy/funds.asset_base
    days=pd.read_csv(RESULTS/"research_friday_share_execution_clock_results/逐周兑现路径.csv",
                     parse_dates=["date"])
    original=pd.read_csv(RESULTS/"research_friday_share_price_divergence_results/逐日共同样本.csv",
                         parse_dates=["date"])[["date","funds"]]
    sample=days.merge(original,on="date",validate="one_to_one").merge(funds,on="date",validate="one_to_one")
    # A weighted value on a different fund set is not a comparison with the frozen breadth vote.
    sample=sample[sample.funds.eq(sample.n_funds)].copy()
    sample["weighted_up"]=sample.weighted_share.gt(0).astype(int)
    OUT.mkdir(exist_ok=True)
    sample.to_csv(OUT/"共同日期扩散及金额.csv",index=False,encoding="utf-8-sig")
    groups=[]; models=[]
    for label,g in [("全部",sample),("剔除2026",sample[sample.year.lt(2026)]),
                    ("2020至2025",sample[sample.year.between(2020,2025)]),
                    ("2026",sample[sample.year.eq(2026)])]:
        for (signal,net),q in g.groupby(["signal","weighted_up"]):
            groups.append(dict(sample=label,breadth=signal,weighted_up=net,n=len(q),
                               **q[["weighted_share","tue_gap","tue_day","tue_to_wed"]].mean().to_dict()))
        for y in ["tue_day","tue_to_wed"]:
            model=smf.ols(f"{y}~signal+weighted_share+mon+mon_gap+prior+activity+C(year)",g).fit(
                cov_type="cluster",cov_kwds={"groups":g.date.dt.to_period("M")})
            for term in ["signal","weighted_share"]:
                lo,hi=model.conf_int().loc[term]
                models.append(dict(sample=label,target=y,n=len(g),term=term,delta=model.params[term],lo=lo,hi=hi))
    pd.DataFrame(groups).to_csv(OUT/"广度与金额四组对照.csv",index=False,encoding="utf-8-sig")
    estimates=pd.DataFrame(models)
    estimates.to_csv(OUT/"控制后增量.csv",index=False,encoding="utf-8-sig")
    print(pd.DataFrame(groups).round(3).to_string(index=False))
    print(estimates.round(3).to_string(index=False))
    # Recent frozen observation can be measured before any future market label exists.
    import json
    frozen=RESULTS/"research_friday_share_forward_results/冻结信号/20261204.json"
    if frozen.exists():
        from track_friday_share_signal import quotes
        f=json.loads(frozen.read_text(encoding="utf-8"))["snapshot"]
        x=pd.DataFrame(f["eligible"])
        day=known[known<pd.Timestamp(f["friday"])][-1]
        x["prior_assets"]=x.previous_shares*x.code.map(quotes(day).close)
        assert x.prior_assets.gt(0).all()
        x["share_change"]=x.shares/x.previous_shares-1
        x["weighted_contribution"]=x.prior_assets*x.share_change/x.prior_assets.sum()*100
        x.to_csv(OUT/"12月4日资金结构.csv",index=False,encoding="utf-8-sig")
        print("frozen",x.weighted_contribution.sum(),x.prior_assets.isna().sum())


if __name__=="__main__":
    main()
