"""Separate the Tuesday gap from executable returns on the same frozen Friday events."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from audit_low_breadth_a_paths import RESULTS, STORE, CACHE
from audit_low_breadth_partial_exit import evaluate


OUT=RESULTS/"research_friday_share_execution_clock_results"


def main():
    ref=RESULTS/"research_friday_share_price_divergence_results"
    raw=pd.read_csv(ref/"逐日共同样本.csv",parse_dates=["date","next_date","delayed_date"])
    q=raw[raw.friday.eq(1)&raw.falling&raw.next_date.dt.dayofweek.eq(0)&
          raw.delayed_date.dt.dayofweek.eq(1)&raw.next_intraday.gt(0)].copy()
    fields=["date","ts_code","open","close","adj_factor"]
    files=[STORE/"daily/510300.SH.parquet",*sorted(CACHE.glob("*_prices.parquet"))]
    px=pd.concat([pd.read_parquet(f,columns=fields).query("ts_code=='510300.SH'") for f in files])
    px=px.drop_duplicates("date",keep="last").set_index("date").sort_index()
    div=pd.read_parquet(STORE/"dividends.parquet").query("ts_code=='510300.SH'").copy()
    div["ex"]=pd.to_datetime(div.ex_date.astype(str).str[:8],format="%Y%m%d",errors="coerce")
    div=div[["ex","div_cash"]].dropna().drop_duplicates()
    features=[]; accounts=[]
    for r in q.itertuples():
        pos=px.index.get_loc(r.delayed_date)
        t,u,v=px.index[pos:pos+3]
        if len({t.dayofweek,u.dayofweek,v.dayofweek})!=3 or u.dayofweek!=2 or v.dayofweek!=3:continue
        days=[r.next_date,t,u,v]
        b=px.loc[days]
        op=b.open*b.adj_factor; cl=b.close*b.adj_factor
        a=dict(date=r.date,signal=r.majority,mon=r.next_intraday,mon_gap=r.next_gap,
               prior=r.price,activity=r.activity,year=r.year)
        features.append(dict(a,tue_gap=100*(op[t]/cl[r.next_date]-1),tue_day=100*(cl[t]/op[t]-1),
                             wed_gap=100*(op[u]/cl[t]-1),wed_day=100*(cl[u]/op[u]-1),
                             tue_to_wed=100*(cl[u]/op[t]-1),wed_to_thu=100*(cl[v]/op[u]-1)))
        for arm,entry,exit,field in [("周二开盘到周三收盘",t,u,"open"),
                                     ("周二收盘到周三收盘",t,u,"close"),
                                     ("周三开盘到周四收盘",u,v,"open")]:
            buy,sell=b.at[entry,field],b.close[exit]
            payout=div.loc[div.ex.gt(entry)&div.ex.le(exit),"div_cash"].sum()
            assert abs((sell+payout)/buy-cl[exit]/(buy*b.adj_factor[entry]))<.005
            for cap in [10000,100000]:
                for bps in [0,5,10,15]:
                    pnl,fee,_,_=evaluate(buy,sell,sell,payout,payout,cap/5,0,bps)
                    accounts.append(dict(a,arm=arm,entry=entry,exit=exit,cap=cap,bps=bps,
                                         net=100*pnl/cap,fees=fee))
    d=pd.DataFrame(features); e=pd.DataFrame(accounts)
    OUT.mkdir(exist_ok=True)
    d.to_csv(OUT/"逐周兑现路径.csv",index=False,encoding="utf-8-sig")
    e.to_csv(OUT/"固定宽基双本金比较.csv",index=False,encoding="utf-8-sig")
    rows=[]; summary=[]
    for sample,z in [("全部",d),("剔除2026",d[d.year.lt(2026)]),("2020至2025",d[d.year.between(2020,2025)]),
                     ("2026",d[d.year.eq(2026)])]:
        for col in ["tue_gap","tue_day","wed_gap","wed_day","tue_to_wed","wed_to_thu"]:
            model=smf.ols(f"{col}~signal+mon+mon_gap+prior+activity+C(year)",z).fit(
                cov_type="cluster",cov_kwds={"groups":z.date.dt.to_period("M")})
            low,high=model.conf_int().loc["signal"]
            rows.append(dict(sample=sample,period=col,n=len(z),signals=int(z.signal.sum()),
                             treated=z.loc[z.signal.eq(1),col].mean(),others=z.loc[z.signal.eq(0),col].mean(),
                             adjusted=model.params["signal"],low=low,high=high))
        for (arm,cap,bps),g in e[e.date.isin(z.date)].groupby(["arm","cap","bps"]):
            treated=g[g.signal.eq(1)]; other=g[g.signal.eq(0)]
            summary.append(dict(sample=sample,arm=arm,cap=cap,bps=bps,n=len(treated),
                                net=treated.net.mean(),control=other.net.mean(),
                                win=int(treated.net.gt(0).sum()),difference=treated.net.mean()-other.net.mean()))
    a=pd.DataFrame(rows); s=pd.DataFrame(summary)
    a.to_csv(OUT/"开盘与盘中归因.csv",index=False,encoding="utf-8-sig")
    s.to_csv(OUT/"延迟披露压力结果.csv",index=False,encoding="utf-8-sig")
    print(a[a["sample"].eq("全部")].round(3).to_string(index=False))
    print(s[s["sample"].isin(["全部","剔除2026"])].round(3).to_string(index=False))


if __name__=="__main__":
    main()
