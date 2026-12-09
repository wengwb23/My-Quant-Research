"""Separate Friday share participation from Monday reversal on known Tuesday entries."""
import pandas as pd
import statsmodels.formula.api as smf
from audit_low_breadth_a_paths import RESULTS, STORE, CACHE
from audit_low_breadth_partial_exit import evaluate


OUT=RESULTS/"research_friday_shares_monday_results"


def main():
    d=pd.read_csv(RESULTS/"research_friday_share_price_divergence_results/逐日共同样本.csv",
                  parse_dates=["date","next_date","delayed_date"])
    q=d[d.friday.eq(1)&d.falling&d.next_date.dt.dayofweek.eq(0)&d.delayed_date.dt.dayofweek.eq(1)].copy()
    q["mon_down"]=q.next_intraday.le(0).astype(int)
    q["sample_year"]=q.date.dt.year
    q["month"]=q.date.dt.to_period("M")
    fields=["date","ts_code","open","close","adj_factor"]
    code="510300.SH"
    files=[STORE/"daily"/f"{code}.parquet",*sorted(CACHE.glob("*_prices.parquet"))]
    price=pd.concat([pd.read_parquet(x,columns=fields).loc[lambda v:v.ts_code.eq(code)] for x in files])
    price=price.drop_duplicates("date",keep="last").set_index("date").sort_index()
    q["exit"]=q.delayed_date.map(pd.Series(price.index,index=price.index).shift(-1))
    assert q.exit.notna().all()
    div=pd.read_parquet(STORE/"dividends.parquet").query("ts_code==@code").copy()
    div["ex"]=pd.to_datetime(div.ex_date.astype(str).str[:8],format="%Y%m%d",errors="coerce")
    div=div[["ex","div_cash"]].dropna().drop_duplicates()
    rows=[]
    for e in q.itertuples():
        buy=price.at[e.delayed_date,"open"]
        sell=price.at[e.exit,"close"]
        payment=div.loc[div.ex.gt(e.delayed_date)&div.ex.le(e.exit),"div_cash"].sum()
        ratio=(sell+payment)/buy
        adjusted=sell*price.at[e.exit,"adj_factor"]/(buy*price.at[e.delayed_date,"adj_factor"])
        assert min(buy,sell)>0 and abs(ratio-adjusted)<.005
        for cap in [10000,100000]:
            for bps in [0,10]:
                pnl,fees,_,_=evaluate(buy,sell,sell,payment,payment,cap/5,0,bps)
                rows.append(dict(date=e.date,entry=e.delayed_date,exit=e.exit,capital=cap,bps=bps,
                                 majority=e.majority,mon_down=e.mon_down,net=100*pnl/cap,fees=fees))
    ledger=pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    ledger.to_csv(OUT/"双本金沪深300对照.csv",index=False,encoding="utf-8-sig")
    samples={"全部":q,"剔除2026":q[q.year.lt(2026)],
             "2020至2025":q[q.year.between(2020,2025)],"2026":q[q.year.eq(2026)]}
    effect=[]; states=[]; accounts=[]
    for sample,z in samples.items():
        for target in ["delayed_intraday","delayed_t1","delayed5"]:
            for sign,g in z.groupby("mon_down"):
                fit=smf.ols(f"{target}~majority+next_intraday+next_gap+price+activity+C(sample_year)",g).fit(
                    cov_type="cluster",cov_kwds={"groups":g.month})
                interval=fit.conf_int().loc["majority"]
                effect.append(dict(sample=sample,mon_down=sign,target=target,n=len(g),
                                   triggered=int(g.majority.sum()),effect=fit.params["majority"],
                                   low=interval.iloc[0],high=interval.iloc[1]))
        for (sign,flag),g in z.groupby(["mon_down","majority"]):
            states.append(dict(sample=sample,mon_down=sign,majority=flag,n=len(g),
                               **g[["delayed_intraday","delayed_t1","delayed5"]].mean().to_dict()))
        for (cap,bps),g in ledger[ledger.date.isin(z.date)].groupby(["capital","bps"]):
            for sign,v in g.groupby("mon_down"):
                positive=v[v.majority.eq(1)]
                accounts.append(dict(sample=sample,capital=cap,bps=bps,mon_down=sign,total=len(v),
                                     bought=len(positive),buy_any=v.net.mean(),signal_net=positive.net.mean(),
                                     increment_same_frequency=(positive.net.mean()-v.net.mean())*len(positive)/len(v),
                                     wins=int(positive.net.gt(0).sum())))
    pd.DataFrame(states).to_csv(OUT/"周一四组毛收益.csv",index=False,encoding="utf-8-sig")
    model=pd.DataFrame(effect)
    model.to_csv(OUT/"控制周一走势后的份额增量.csv",index=False,encoding="utf-8-sig")
    result=pd.DataFrame(accounts)
    result.to_csv(OUT/"同频双本金对照.csv",index=False,encoding="utf-8-sig")
    funds=pd.read_parquet(RESULTS/"research_market_weekday_flow_results/日度宽基量价及份额.parquet")
    funds=funds.sort_values(["code","date"])
    by_code=funds.groupby("code")
    funds["gross_t1"]=100*((1+by_code.next_intraday.shift(-1)/100)*
                           (1+by_code.daily.shift(-3)/100)-1)
    fund_test=funds.merge(q[["date","mon_down","majority"]],on="date",validate="many_to_one")
    fund_result=fund_test.groupby(["benchmark","mon_down","majority"]).gross_t1.agg(["count","mean"])
    fund_result.to_csv(OUT/"各宽基可比毛收益.csv",encoding="utf-8-sig")
    print(model[model.target.eq("delayed_t1")].round(3).to_string(index=False))
    print(result[result.bps.eq(0)].round(3).to_string(index=False))


if __name__=="__main__":
    main()
