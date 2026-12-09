"""Two non-overlapping 20-day cohorts, same-capital placebo and return-matched controls."""
import itertools
import pandas as pd
from audit_low_breadth_constituent_gate import RESULTS, account, constituent_features


OUT=RESULTS/"research_s003_stock_peer_persistence_results"


def main():
    OUT.mkdir(exist_ok=True)
    data,stocks=constituent_features(two_windows=True)
    data.to_csv(OUT/"历史覆盖.csv",index=False,encoding="utf-8-sig")
    good=data[data.reason.eq("可用")].copy()
    cash=set(pd.read_csv(RESULTS/"research_s003_top2_accounts_results/逐月信号核对.csv",
                         parse_dates=["signal"]).signal)
    rows=[]; pairs=[]; details=[]
    for signal,g in good.groupby("signal"):
        if len(g)<5: continue
        top=g[g.a_rank.le(5)].copy()
        for col in ["prior_stock","median_stock"]:
            top[col+"_excess"]=[r[col]-g.loc[g.code.ne(r.code),col].median() for _,r in top.iterrows()]
        top["confirmed"]=top.prior_stock_excess.gt(0)&top.median_stock_excess.gt(0)
        details.append(top)
        for h in [5,20]:
            if top.empty or top[f"gross{h}"].isna().any(): continue
            pos=top[top.confirmed]; neg=top[~top.confirmed]
            candidates=sorted((abs(a.return20-b.return20),a.code,b.code)
                              for a,b in itertools.product(pos.itertuples(),neg.itertuples()))
            used=set()
            meta=dict(signal=signal,entry=g.entry.iloc[0],cash=signal in cash,h=h)
            pnl=top.set_index("code")[f"gross{h}"]
            for gap,a,b in candidates:
                if gap>.02 or a in used or b in used: continue
                used.update([a,b]);pairs.append(dict(meta,positive=a,control=b,gap=gap,delta=pnl[a]-pnl[b]))
            for cap in [10000,100000]:
                def sleeve(sel):
                    return sum(account(sel.iloc[[i]],cap/5,h)/5 for i in range(len(sel)))
                baseline=sleeve(top)
                rows.append(dict(meta,cap=cap,eligible=len(top),passed=len(pos),base=baseline,
                                 active=sleeve(pos),placebo=baseline*len(pos)/len(top)))
    res=pd.DataFrame(rows); pairs=pd.DataFrame(pairs)
    res.to_csv(OUT/"独立月份账本.csv",index=False,encoding="utf-8-sig")
    pairs.to_csv(OUT/"同月涨幅匹配.csv",index=False,encoding="utf-8-sig")
    pd.concat(details).to_csv(OUT/"成分中位数与同行对照.csv",index=False,encoding="utf-8-sig")
    summary=[]
    for label,z in [("低广度",res),("现金月",res[res.cash]),
                    ("现金剔除六月",res[res.cash & res.entry.ne("2026-06-01")]),
                    ("六月以来现金月",res[res.cash & res.entry.ge("2026-06-01")])]:
        for (h,c),q in z.groupby(["h","cap"]):
            m=pairs[pairs.h.eq(h)&pairs.signal.isin(q.signal)].groupby("signal").delta.mean()
            summary.append(dict(sample=label,h=h,cap=c,n=len(q),triggers=int(q.passed.gt(0).sum()),
                                base=100*q.base.mean(),gated=100*q.active.mean(),
                                excess=100*(q.active-q.placebo).mean(),matched_months=len(m),
                                matched=100*m.mean(),wins=int(m.gt(0).sum())))
    s=pd.DataFrame(summary);s.to_csv(OUT/"验证汇总.csv",index=False,encoding="utf-8-sig")
    print(s.round(3).to_string(index=False))
    print(len(stocks),good.code.nunique(),good["index"].nunique(),good.category.nunique(),
          good.groupby("signal").size().agg(["min","max"]).to_dict(),data.reason.value_counts().to_dict())


if __name__=="__main__":
    main()
