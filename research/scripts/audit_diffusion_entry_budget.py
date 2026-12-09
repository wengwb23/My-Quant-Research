"""Walk-forward upper-tercile and trade budget diagnostic for fixed CSI300 ETF."""
import pandas as pd
from audit_low_breadth_a_paths import ROOT, RESULTS, STORE, CACHE
from audit_low_breadth_partial_exit import evaluate


OUT=RESULTS/"research_diffusion_entry_budget_results"


def main():
    q=pd.read_csv(RESULTS/"research_friday_continuous_diffusion_results/七与十六指数共同周.csv",
                  parse_dates=["date"]).sort_values("date")
    booked=pd.read_csv(RESULTS/"research_friday_share_execution_clock_results/固定宽基双本金比较.csv",
                       parse_dates=["date","entry","exit"])
    booked=booked[booked.arm.eq("周二开盘到周三收盘")&booked.cap.eq(10000)&booked.bps.eq(0)]
    q=q.merge(booked[["date","entry","exit"]],on="date",validate="one_to_one")
    code="510300.SH"
    fields=["date","ts_code","open","close","adj_factor"]
    files=[STORE/"daily"/f"{code}.parquet",*sorted(CACHE.glob("*_prices.parquet"))]
    px=pd.concat([pd.read_parquet(f,columns=fields).query("ts_code=='510300.SH'") for f in files]
                ).drop_duplicates("date",keep="last").set_index("date")
    dist=pd.read_parquet(STORE/"dividends.parquet").query("ts_code=='510300.SH'").copy()
    dist["day"]=pd.to_datetime(dist.ex_date.astype(str).str[:8],format="%Y%m%d",errors="coerce")
    dist=dist[["day","div_cash"]].dropna().drop_duplicates()
    rows=[]
    for e in q.itertuples(index=False,name=None):
        rec=dict(zip(q.columns,e))
        hist=q[q.exit.lt(rec["date"])]
        if len(hist)<24:continue
        entry,exit=rec["entry"],rec["exit"]
        buy,sell=px.at[entry,"open"],px.at[exit,"close"]
        payout=dist.loc[dist.day.gt(entry)&dist.day.le(exit),"div_cash"].sum()
        for pool in ["七指数","十六指数"]:
            cutoff=hist[pool].quantile(2/3)
            passed=rec[pool]>cutoff  # Ties at the historical cutoff are held out.
            for cap in [10000,100000]:
                for allocation in [.2,.5,1.]:
                    for bps in [0,5,10,15]:
                        pnl,fees,_,_=evaluate(buy,sell,sell,payout,payout,cap*allocation,0,bps)
                        rows.append(dict(date=rec["date"],entry=entry,exit=exit,pool=pool,c=cap,
                                         allocation=allocation,bps=bps,cutoff=cutoff,score=rec[pool],
                                         selected=passed,net=100*pnl/cap,fee=fees,history=len(hist)))
    d=pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    d.to_csv(OUT/"逐周滚动阈值双本金.csv",index=False,encoding="utf-8-sig")
    stats=[]
    for key,g in d.groupby(["pool","c","allocation","bps"]):
        for name,q in [("全部",g),("剔除2026年",g[g.date.dt.year.lt(2026)]),
                       ("2020至2025",g[g.date.dt.year.between(2020,2025)]),
                       ("2026年6月起",g[g.entry.ge("2026-06-01")])]:
            yes=q[q.selected]
            if not len(yes):continue
            stats.append(dict(zip(["pool","c","allocation","bps"],key),sample=name,n=len(q),trades=len(yes),
                              net=round(yes.net.mean(),6),return_sum=yes.net.sum(),fees=yes.fee.sum(),
                              same_frequency=(yes.net.mean()-q.net.mean())*len(yes)/len(q)))
    scores=pd.DataFrame(stats)
    scores.to_csv(OUT/"仓位和成本汇总.csv",index=False,encoding="utf-8-sig")
    print(scores[(scores["sample"]=="全部")&(scores.bps.isin([0,10]))].round(3).to_string(index=False))


if __name__=="__main__":
    main()
