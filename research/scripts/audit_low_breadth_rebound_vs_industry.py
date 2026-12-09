"""Test a pre-entry broad-market rebound proxy separately from resilient industries."""
import numpy as np
import pandas as pd
from audit_low_breadth_a_paths import RESULTS, STORE, CACHE, account


OUT=RESULTS/"research_low_breadth_rebound_vs_industry_results"


def main():
    root=RESULTS/"research_low_breadth_resilience_attribution_results"
    events=pd.read_csv(root/"共同日期双本金归因.csv",parse_dates=["entry","end"])
    signals=pd.read_csv(RESULTS/"research_low_breadth_a_paths_results/固定持有双本金账本.csv",
                        parse_dates=["signal","entry","end"])
    signals=signals[signals.horizon.eq(20)&signals.rule.eq("A前五")]
    events=events.merge(signals[["scope","entry","end","capital","signal","pool"]],
                        validate="one_to_one",on=["scope","entry","end","capital"])
    fields=["date","ts_code","close","adj_close"]
    files=[STORE/"daily/510300.SH.parquet",*sorted(CACHE.glob("*_prices.parquet"))]
    quotes=pd.concat([pd.read_parquet(f,columns=fields).query("ts_code=='510300.SH'")
                      for f in files]).drop_duplicates("date",keep="last").set_index("date").sort_index()
    px=quotes.adj_close
    events["recent5"]=events.signal.map(px/px.shift(5)-1)
    events["prior15"]=events.signal.map(px.shift(5)/px.shift(20)-1)
    assert np.allclose((1+events.recent5)*(1+events.prior15)-1,events.preceding_market)
    events["state"]=np.select([events.prior15.lt(0)&events.recent5.gt(0),events.prior15.lt(0)],
                              ["跌后止跌","继续走弱"],default="前15日未下跌")
    dividends=pd.read_parquet(STORE/"dividends.parquet").query("ts_code=='510300.SH'").copy()
    dividends["ex"]=pd.to_datetime(dividends.ex_date.astype(str).str[:8],format="%Y%m%d",errors="coerce")
    dividends=dividends[["ex","div_cash"]].dropna().drop_duplicates()
    net=[]
    for e in events.itertuples():
        d=dividends.loc[dividends.ex.gt(e.entry)&dividends.ex.le(e.end),"div_cash"].sum()
        sleeve=pd.DataFrame([dict(buy=quotes.at[e.entry,"close"],sell20=quotes.at[e.end,"close"],div20=d)])
        net.append(account(sleeve,e.capital/5,20)/5)
    events["wide20"]=net
    events["rebound_gate"]=events.wide20.where(events.state.eq("跌后止跌"),0.)
    # Use only one of the two branches in each independent monthly account.
    events["combined"]=events.sector_net.where(events.k.gt(0),events.rebound_gate)
    OUT.mkdir(exist_ok=True)
    events.to_csv(OUT/"逐月同预算双本金账本.csv",index=False,encoding="utf-8-sig")
    rows=[]
    for (scope,c),g in events.groupby(["scope","capital"]):
        for name,z in [("全部低广度",g),("全部低广度且剔除六月",g[g.entry.ne("2026-06-01")]),
                       ("早期低广度",g[g.entry.lt("2022-01-01")]),("近期低广度",g[g.entry.ge("2022-01-01")]),
                       ("现金月",g[g.cash]),("六月以来现金月",g[g.cash&g.entry.ge("2026-06-01")])]:
            for state,q in [("全部",z),*list(z.groupby("state"))]:
                a=q[q.k.gt(0)]
                if q.empty:continue
                rows.append(dict(scope=scope,cap=c,sample=name,state=state,months=len(q),
                                 positive=int(q.wide20.gt(0).sum()), industry_months=len(a),
                                 wide=100*q.wide20.mean(),rebound_gate=100*q.rebound_gate.mean(),
                                 industry=100*q.sector_net.mean(),combined=100*q.combined.mean(),
                                 industry_vs_wide=100*a.net_over_market.mean(),
                                 no_best_industry_vs_wide=100*a.drop(a.sector_net.idxmax()).net_over_market.mean()
                                 if len(a)>1 else np.nan))
    pd.DataFrame(rows).to_csv(OUT/"分行情汇总.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":
    main()
