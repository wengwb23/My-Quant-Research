"""Attribute fixed-horizon resilient-industry trades on common capital and dates."""
import pandas as pd
import numpy as np

from audit_low_breadth_a_paths import RESULTS, STORE, CACHE, account


OUT = RESULTS/"research_low_breadth_resilience_attribution_results"


def main():
    source=RESULTS/"research_low_breadth_a_paths_results"
    reps=pd.read_parquet(source/"逐月行业及窗口.parquet")
    holding=pd.read_csv(source/"固定持有双本金账本.csv",parse_dates=["signal","entry","end"])
    holding=holding[holding.rule.eq("A前五") & holding.horizon.eq(20)]
    prices=pd.read_parquet(STORE/"daily/510300.SH.parquet")
    fields=["date","ts_code","close","adj_close"]
    quotes=pd.concat([prices[fields],*[pd.read_parquet(f,columns=fields).query("ts_code=='510300.SH'")
                      for f in sorted(CACHE.glob("*_prices.parquet"))]],ignore_index=True)
    quotes=quotes.drop_duplicates("date",keep="last").set_index("date").sort_index()
    momentum=quotes.adj_close.pct_change(20,fill_method=None)
    dividends=pd.read_parquet(STORE/"dividends.parquet").query("ts_code=='510300.SH'").copy()
    dividends["ex"]=pd.to_datetime(dividends.ex_date.astype(str).str[:8],format="%Y%m%d",errors="coerce")
    dividends=dividends[["ex","div_cash"]].dropna().drop_duplicates()
    groups=dict(tuple(reps.groupby(["scope","signal"])))
    rows=[]
    for event in holding.itertuples():
        r,t=event.entry,event.end
        top=groups[event.scope,event.signal].sort_values(["A20","code"],ascending=[False,True]).head(5)
        m=momentum.at[event.signal]
        selected=top[top.return20.le(0)&top.return20.gt(m)]
        k=len(selected)
        buy,sell=quotes.at[r,"close"],quotes.at[t,"close"]
        cash_div=dividends.loc[dividends.ex.gt(r)&dividends.ex.le(t),"div_cash"].sum()
        gross=(sell+cash_div)/buy-1
        assert abs(gross-(quotes.at[t,"adj_close"]/quotes.at[r,"adj_close"]-1))<.005
        w=k/5
        market=pd.DataFrame([dict(buy=buy,sell20=sell,div20=cash_div)])
        market_net=w*account(market,event.capital*w,20) if k else 0.
        inside=sum(account(selected.iloc[[i]],event.capital/5,20)/5 for i in range(k))
        assumed_gross=selected.gross20.sum()/5
        market_gross=w*gross
        sector_gross=assumed_gross-market_gross
        placebo=w*event.net
        rows.append(dict(scope=event.scope,entry=r,end=t,cash=event.cash,
                         capital=event.capital,k=k,selected="|".join(selected.code),
                         preceding_market=m,forward_market=gross,sector_net=inside,
                         market_net=market_net,placebo=placebo,market_gross=market_gross,
                         sector_gross=sector_gross,friction_and_lots=inside-assumed_gross))
    frame=pd.DataFrame(rows)
    assert np.allclose(frame.sector_net,frame.market_gross+frame.sector_gross+frame.friction_and_lots)
    frame["net_over_market"]=frame.sector_net-frame.market_net
    frame["net_over_placebo"]=frame.sector_net-frame.placebo
    OUT.mkdir(exist_ok=True)
    frame.to_csv(OUT/"共同日期双本金归因.csv",index=False,encoding="utf-8-sig")
    fields=["sector_net","market_net","placebo","market_gross","sector_gross",
            "friction_and_lots","net_over_market","net_over_placebo"]
    results=[]
    for (scope,c),g in frame.groupby(["scope","capital"]):
        cash=g[g.cash&g.k.gt(0)]
        samples={"全部实际入场":g[g.k.gt(0)],"现金实际入场":cash,
                 "现金去最佳月":cash.drop(cash.sector_net.idxmax()),
                 "六月起现金实际入场":cash[cash.entry.ge("2026-06-01")]}
        for sample,q in samples.items():
            results.append(dict(scope=scope,capital=c,sample=sample,n=len(q),
                                market_up=int(q.forward_market.gt(0).sum()),
                                beat_market=int(q.net_over_market.gt(0).sum()),
                                **(q[fields].sum()*100).to_dict()))
    answer=pd.DataFrame(results)
    answer.to_csv(OUT/"收益来源汇总.csv",index=False,encoding="utf-8-sig")
    print(answer.round(3).to_string(index=False))


if __name__=="__main__":
    main()
