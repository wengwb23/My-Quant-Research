"""Replay the same early-exit triggers with zero, half and full reductions."""
import numpy as np
import pandas as pd
from audit_low_breadth_a_paths import RESULTS, STORE, CACHE
from audit_low_breadth_holding_exits import FIXED, DOUBLE, NARROW


OUT=RESULTS/"research_low_breadth_partial_exit_results"
HALF="触发卖一半"


def evaluate(buy, early, late, div_early, div_late, budget, fraction, bps):
    fee=lambda amount: max(5,amount*.0005) if amount else 0.
    adjusted_buy=buy*(1+bps/10000)
    lots=int(budget//(100*adjusted_buy))
    if lots and 100*lots*adjusted_buy+fee(100*lots*adjusted_buy)>budget:
        lots-=1
    sold=int(lots*fraction)
    remained=lots-sold
    proceeds1=sold*100*early*(1-bps/10000)
    proceeds2=remained*100*late*(1-bps/10000)
    cost=lots*100*adjusted_buy
    fees=fee(cost)+fee(proceeds1)+fee(proceeds2)
    pnl=proceeds1+proceeds2-cost-fees+(sold*div_early+remained*div_late)*100
    return pnl,fees,lots,sold


def main():
    source=RESULTS/"research_low_breadth_holding_exits_results"
    trades=pd.read_csv(source/"逐仓退出明细.csv",parse_dates=["entry","exit"])
    ledger=pd.read_csv(source/"双本金独立账户.csv",parse_dates=["entry"])
    dates=trades.pivot(index=["scope","entry","code","cash"],columns="rule",values="exit").reset_index()
    codes=set(dates.code)
    fields=["date","ts_code","close"]
    files=[STORE/"daily"/f"{c}.parquet" for c in sorted(codes)]+sorted(CACHE.glob("*_prices.parquet"))
    q=pd.concat([pd.read_parquet(f,columns=fields).loc[lambda a:a.ts_code.isin(codes)]
                 for f in files if f.exists()]).drop_duplicates(["date","ts_code"],keep="last")
    px=q.set_index(["ts_code","date"]).close
    div=pd.read_parquet(STORE/"dividends.parquet")
    div["ex"]=pd.to_datetime(div.ex_date.astype(str).str[:8],format="%Y%m%d",errors="coerce")
    div=div[["ts_code","ex","div_cash"]].dropna().drop_duplicates()
    rows=[]
    for item in dates.to_dict("records"):
        code,entry=item["code"],item["entry"]
        late=item[FIXED]
        d=div.loc[div.ts_code.eq(code)&div.ex.gt(entry)&div.ex.le(late)]
        buy,close=px.at[code,entry],px.at[code,late]
        for rule,exit_day,fraction in [(FIXED,late,0),(HALF,item[NARROW],.5),(NARROW,item[NARROW],1),
                                       (DOUBLE,item[DOUBLE],1)]:
            # Same-date quantities are one order and incur one commission.
            if exit_day==late:fraction=0
            old=px.at[code,exit_day]
            assert min(buy,close,old)>0
            for c in [10000,100000]:
                for bps in [0,10]:
                    net,fees,lots,sold=evaluate(buy,old,close,d.loc[d.ex.le(exit_day),"div_cash"].sum(),
                                               d.div_cash.sum(),c/5,fraction,bps)
                    rows.append(dict(scope=item["scope"],entry=entry,code=code,cash=item["cash"],
                                     cap=c,bps=bps,rule=rule,net_yuan=net,fees=fees,lots=lots,sold=sold,
                                     triggered=exit_day<late,split=0<sold<lots))
    d=pd.DataFrame(rows)
    keys=["scope","entry","cash","cap","bps","rule"]
    events=d.groupby(keys,as_index=False).agg(net_yuan=("net_yuan","sum"),fees=("fees","sum"),
                                              split=("split","sum"),early=("sold",lambda x:int(x.gt(0).sum())))
    events["net"]=events.net_yuan/events.cap
    verify=events[events.bps.eq(0)&events.rule.ne(HALF)].merge(
        ledger.rename(columns={"capital":"cap"}),on=["scope","entry","cash","cap","rule"],validate="one_to_one")
    assert len(verify)==len(events[events.bps.eq(0)&events.rule.ne(HALF)])
    np.testing.assert_allclose(verify.net_x,verify.net_y,atol=1e-10)
    OUT.mkdir(exist_ok=True)
    d.to_csv(OUT/"逐仓整手与两笔佣金.csv",index=False,encoding="utf-8-sig")
    events.to_csv(OUT/"独立双本金账本.csv",index=False,encoding="utf-8-sig")
    rows=[]
    for (scope,bps,c),g in events.groupby(["scope","bps","cap"]):
        for label,q in [("全部",g),("现金月",g[g.cash]),
                        ("现金剔除2026年6月",g[g.cash&g.entry.ne("2026-06-01")]),
                        ("六月起现金月",g[g.cash&g.entry.ge("2026-06-01")])]:
            w=q.pivot(index="entry",columns="rule",values="net")
            for rule in [FIXED,HALF,NARROW,DOUBLE]:
                x=q[q.rule.eq(rule)]
                rows.append(dict(scope=scope,bps=bps,cap=c,sample=label,rule=rule,n=len(x),
                                 mean=100*x.net.mean(),p10=100*x.net.quantile(.1),
                                 wins_vs_fixed=int(w[rule].gt(w[FIXED]+1e-10).sum()),
                                 delta=100*(w[rule]-w[FIXED]).mean(),fees=x.fees.sum(),
                                 split=x.split.sum()))
    summary=pd.DataFrame(rows)
    summary.to_csv(OUT/"退出比较汇总.csv",index=False,encoding="utf-8-sig")
    print(summary[summary.scope.eq("全目录分类纠正版") & summary["sample"].isin(["现金月","现金剔除2026年6月"])].round(3).to_string(index=False))


if __name__=="__main__":
    main()
