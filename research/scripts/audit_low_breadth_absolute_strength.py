"""Separate absolute strength from relative resilience with the monthly A ranks frozen."""
import itertools
import numpy as np
import pandas as pd
from audit_low_breadth_a_paths import ROOT, RESULTS, STORE, account


OUT=RESULTS/"research_low_breadth_absolute_strength_results"


def main():
    OUT.mkdir(exist_ok=True)
    prior=RESULTS/"research_low_breadth_a_paths_results"
    reps=pd.read_parquet(prior/"逐月行业及窗口.parquet")
    quotes=pd.read_parquet(STORE/"daily/510300.SH.parquet").set_index("date").adj_close.sort_index()
    market=quotes.pct_change(20,fill_method=None)
    cash=set(pd.read_csv(RESULTS/"research_s003_top2_accounts_results/逐月信号核对.csv",parse_dates=["signal"]).signal)
    rows=[]; pairs=[]; coverage=[]
    for (scope,signal),g in reps.groupby(["scope","signal"]):
        m=market.at[signal]
        top=g.sort_values(["A20","code"],ascending=[False,True]).head(5).copy()
        top["type"]=np.select([top.return20.gt(0),top.return20.gt(m)],["自身上涨","抗跌"],default="其余")
        base=dict(scope=scope,signal=signal,entry=g.entry.iloc[0],market=m,breadth=g.breadth.iloc[0],
                  cash=signal in cash,pool=len(g))
        coverage.extend(dict(base,code=r.code,category=r.category,group=r.type,A=r.A20,
                             return20=r.return20) for r in top.itertuples())
        for h in (5,20):
            if g[f"gross{h}"].isna().any(): continue
            for c in (10000,100000):
                nets=pd.Series({r.code:account(top[top.code.eq(r.code)],c/5,h) for r in top.itertuples()})
                for group,sel in [("全部",top),*list(top.groupby("type"))]:
                    returns=nets.loc[sel.code]
                    rows.append(dict(base,h=h,cap=c,group=group,n=len(sel),sleeve=returns.mean(),
                                     contribution=returns.sum()/5,all_net=nets.mean()))
                for tolerance in (.02,.05):
                    seen=set()
                    for gap,a,b in sorted((abs(a.A20-b.A20),a.code,b.code) for a,b in itertools.product(
                            top[top.type.eq("自身上涨")].itertuples(),top[top.type.eq("抗跌")].itertuples())):
                        if gap>tolerance or a in seen or b in seen: continue
                        seen.update([a,b])
                        pairs.append(dict(base,h=h,cap=c,tolerance=tolerance,up=a,resilient=b,gap=gap,
                                          up_net=nets[a],resilient_net=nets[b],delta=nets[a]-nets[b]))
    z=pd.DataFrame(rows); p=pd.DataFrame(pairs)
    pd.DataFrame(coverage).to_csv(OUT/"前五分类.csv",index=False,encoding="utf-8-sig")
    z.to_csv(OUT/"逐月双本金账本.csv",index=False,encoding="utf-8-sig")
    p.to_csv(OUT/"同月相近A配对.csv",index=False,encoding="utf-8-sig")
    summaries=[]
    for (scope,h,c),q in z.groupby(["scope","h","cap"]):
        for name,sub in [("全部低广度",q),("大盘下跌",q[q.market.lt(0)]),("现金月",q[q.cash]),
                         ("现金月剔除六月",q[q.cash & q.entry.ne("2026-06-01")]),
                         ("六月起现金月",q[q.cash & q.entry.ge("2026-06-01")])]:
            totals=sub[sub.group.eq("全部")].set_index("signal")
            if totals.empty: continue
            for group in ["自身上涨","抗跌"]:
                arm=sub[sub.group.eq(group)].set_index("signal")
                pnl=arm.contribution.reindex(totals.index,fill_value=0)
                neutral=(totals.all_net*arm.n.reindex(totals.index,fill_value=0)/5)
                summaries.append(dict(scope=scope,h=h,cap=c,sample=name,group=group,months=len(totals),
                                      triggers=len(arm),base=100*totals.all_net.mean(),net=100*pnl.mean(),
                                      excess=100*(pnl-neutral).mean(),median=100*pnl.median()))
    pd.DataFrame(summaries).to_csv(OUT/"共同月份汇总.csv",index=False,encoding="utf-8-sig")
    for scope,g in p[p.cap.eq(10000)].groupby("scope"):
        for name,q in [("全部",g),("现金",g[g.cash])]:
            t=q.groupby(["h","tolerance","signal"])[["up_net","resilient_net","delta"]].mean()
            print(scope,name,t.groupby(level=[0,1]).delta.agg(["size","mean","median"]).to_string())


if __name__=="__main__":
    main()
