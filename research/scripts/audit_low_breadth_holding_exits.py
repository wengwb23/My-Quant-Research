"""Fixed weak-market entries, alternative weekly exits, independent CNY event accounts."""
import numpy as np
import pandas as pd
from audit_low_breadth_a_paths import ROOT, RESULTS, STORE, CACHE, account


OUT=RESULTS/"research_low_breadth_holding_exits_results"
CASH="原S002现金"
FIXED="固定20日"
DOUBLE="原残差双弱"
FAST="仅个体转弱"
NARROW="个体转弱加领涨收窄"


def main():
    source=RESULTS/"research_low_breadth_a_paths_results"
    reps=pd.read_parquet(source/"逐月行业及窗口.parquet")
    events=pd.read_csv(source/"固定持有双本金账本.csv",parse_dates=["signal","entry","end"])
    events=events[events.rule.eq("A前五")&events.horizon.eq(20)&events.capital.eq(10000)]
    codes=set(reps.code)|{"510300.SH","510500.SH"}
    fields=["date","ts_code","close","adj_close"]
    files=[STORE/"daily"/f"{code}.parquet" for code in sorted(codes)]+sorted(CACHE.glob("*_prices.parquet"))
    q=pd.concat([pd.read_parquet(f,columns=fields).loc[lambda d:d.ts_code.isin(codes)]
                 for f in files if f.exists()]).drop_duplicates(["date","ts_code"],keep="last")
    adj=q.pivot(index="date",columns="ts_code",values="adj_close").sort_index().dropna(subset=["510300.SH"])
    raw=q.pivot(index="date",columns="ts_code",values="close").reindex(adj.index)
    log=np.log(adj.where(adj.gt(0))).diff()
    m=log["510300.SH"]
    s=log["510500.SH"]-m
    div=pd.read_parquet(STORE/"dividends.parquet")
    div["ex"]=pd.to_datetime(div.ex_date.astype(str).str[:8],format="%Y%m%d",errors="coerce")
    div=div[["ts_code","ex","div_cash"]].dropna().drop_duplicates()
    cohorts=dict(tuple(reps.groupby(["scope","signal"])))
    rows=[]; exits=[]; excluded=[]
    for e in events.itertuples():
        top=cohorts[e.scope,e.signal].sort_values(["A20","code"],ascending=[False,True]).head(5).set_index("code")
        days=adj.loc[e.entry:e.end].index
        beta=top[["beta_market","beta_size"]]
        r=log.loc[:e.end,top.index].tail(85).subtract(m.loc[:e.end].tail(85).to_numpy()[:,None]*
                 beta.beta_market.to_numpy()+s.loc[:e.end].tail(85).to_numpy()[:,None]*beta.beta_size.to_numpy())
        recent=r.rolling(5).sum()
        positive=recent.gt(0).sum(axis=1).where(recent.notna().all(axis=1))
        records=[]
        planned={key:dict.fromkeys(top.index,e.end) for key in (FIXED,DOUBLE,FAST,NARROW)}
        for i,day in enumerate(days[:-1]):
            due=days[i+1]
            if due==e.end or day.to_period("W")==due.to_period("W"):continue
            tail=r.loc[:day].tail(60)
            fast=recent.loc[day].lt(0)
            double=fast&tail.tail(20).head(15).sum(min_count=15).lt(0)&tail.count().ge(50)&tail.std().gt(0)
            # For the new exits use only relative weakness after at least five held sessions.
            if i>=5:
                old=positive.shift(5).at[day]
                now=positive.at[day]
                shrinking=pd.notna(old) and pd.notna(now) and now<=2 and now<old
                switches=[(FAST,fast),(NARROW,fast&shrinking)]
            else:
                switches=[]
            for name,mask in [(DOUBLE,double),*switches]:
                for code in mask[mask].index:
                    if planned[name][code]==e.end: planned[name][code]=due
        for rule,book in planned.items():
            marks=top.copy()
            marks["sell20"]=[raw.at[d,c] for c,d in book.items()]
            marks["div20"]=[div.loc[div.ts_code.eq(c)&div.ex.gt(e.entry)&div.ex.le(d),"div_cash"].sum()
                            for c,d in book.items()]
            calculated=(marks.sell20+marks.div20)/marks.buy-1
            adjusted=pd.Series({c:adj.at[d,c]/adj.at[e.entry,c]-1 for c,d in book.items()})
            if not (np.isfinite(calculated)&np.isfinite(adjusted)&(calculated-adjusted).abs().lt(.005)).all():
                excluded.append(dict(scope=e.scope,entry=e.entry,rule=rule))
                break
            records.append((rule,marks,calculated))
        if len(records)!=4:continue
        for rule,marks,gross in records:
            book=planned[rule]
            for c,due in book.items():
                exits.append(dict(scope=e.scope,entry=e.entry,code=c,rule=rule,exit=due,
                                  early=due<e.end,cash=e.cash,gross=gross[c],fixed_gross=top.at[c,"gross20"]))
            for cap in [10000,100000]:
                net=account(marks,cap,20)
                if rule==FIXED and cap==10000: assert abs(net-e.net)<1e-9
                rows.append(dict(scope=e.scope,entry=e.entry,capital=cap,cash=e.cash,rule=rule,net=net,
                                 early=sum(d<e.end for d in book.values())))
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(excluded,columns=["scope","entry","rule"]).to_csv(OUT/"共同样本排除.csv",index=False,encoding="utf-8-sig")
    ledger=pd.DataFrame(rows)
    ledger.to_csv(OUT/"双本金独立账户.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(exits).to_csv(OUT/"逐仓退出明细.csv",index=False,encoding="utf-8-sig")
    summary=[]
    for (scope,cap),g in ledger.groupby(["scope","capital"]):
        for tag,q in [("全部低广度",g),(CASH,g[g.cash]),("现金剔除2026年6月",g[g.cash&g.entry.ne("2026-06-01")]),
                      ("六月起现金月",g[g.cash&g.entry.ge("2026-06-01")])]:
            pivot=q.pivot(index="entry",columns="rule",values="net")
            for rule in [FIXED,DOUBLE,FAST,NARROW]:
                diff=pivot[rule]-pivot[FIXED]
                summary.append(dict(scope=scope,capital=cap,sample=tag,rule=rule,months=len(pivot),
                                    mean=100*pivot[rule].mean(),delta=100*diff.mean(),
                                    delta_vs_double=100*(pivot[rule]-pivot[DOUBLE]).mean(),
                                    improved=int(diff.gt(1e-10).sum()),worse=int(diff.lt(-1e-10).sum()),
                                    early=q.loc[q.rule.eq(rule),"early"].sum()))
    s=pd.DataFrame(summary)
    s.to_csv(OUT/"退出规则汇总.csv",index=False,encoding="utf-8-sig")
    print(s[s.scope.eq("全目录分类纠正版")].round(3).to_string(index=False))


if __name__=="__main__":
    main()
