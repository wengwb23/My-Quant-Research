"""Exact within-month reassignment of frozen exit dates among five bought ETFs."""
from itertools import permutations
import numpy as np
import pandas as pd
from audit_low_breadth_a_paths import RESULTS, STORE, CACHE
from audit_low_breadth_holding_exits import FIXED, DOUBLE
from audit_low_breadth_partial_exit import evaluate


OUT=RESULTS/"research_double_weak_exit_selection_results"


def main():
    source=RESULTS/"research_low_breadth_holding_exits_results"
    orders=pd.read_csv(source/"逐仓退出明细.csv",parse_dates=["entry","exit"])
    orders=orders[orders.rule.isin([FIXED,DOUBLE])]
    dates=orders.pivot(index=["scope","entry","cash","code"],columns="rule",values="exit").reset_index()
    fields=["date","ts_code","close"]
    codes=set(dates.code)
    files=[STORE/"daily"/f"{c}.parquet" for c in sorted(codes)]+sorted(CACHE.glob("*_prices.parquet"))
    quotes=pd.concat([pd.read_parquet(f,columns=fields).loc[lambda d:d.ts_code.isin(codes)]
                      for f in files if f.exists()])
    prices=quotes.drop_duplicates(["date","ts_code"],keep="last").set_index(["ts_code","date"]).close
    dist=pd.read_parquet(STORE/"dividends.parquet")
    dist["ex"]=pd.to_datetime(dist.ex_date.astype(str).str[:8],format="%Y%m%d",errors="coerce")
    dist=dist[["ts_code","ex","div_cash"]].dropna().drop_duplicates()
    rows=[]; distributions={}; excluded=[]
    for (scope,entry,cash),g in dates.groupby(["scope","entry","cash"]):
        assert len(g)==5 and g[FIXED].nunique()==1
        actual=tuple(g[DOUBLE]); stop=g[FIXED].iloc[0]
        unique=sorted(set(actual))
        marks=prices.reindex(pd.MultiIndex.from_product([g.code, [entry,*unique,stop]]))
        if not marks.gt(0).all():
            excluded.append(dict(scope=scope,entry=entry,cash=cash))
            continue
        schedules=sorted(set(permutations(actual)))
        for budget in [10000,100000]:
            for bps in [0,10]:
                values={}
                for c in g.code:
                    div=dist[dist.ts_code.eq(c)&dist.ex.gt(entry)]
                    buy=prices.at[c,entry]
                    for day in set([*unique,stop]):
                        sell=prices.at[c,day]
                        dividend=div.loc[div.ex.le(day),"div_cash"].sum()
                        values[c,day]=evaluate(buy,sell,sell,dividend,dividend,budget/5,0,bps)[0]/budget
                def pnl(schedule):
                    return sum(values[c,d] for c,d in zip(g.code,schedule,strict=True))
                simulated=np.array([pnl(days) for days in schedules])
                observed=pnl(actual)
                fixed=pnl([stop]*5)
                distributions[scope,entry,budget,bps]=simulated
                rows.append(dict(scope=scope,entry=entry,cash=cash,capital=budget,bps=bps,
                                 trades=sum(d<stop for d in actual),schedules=len(schedules),
                                 fixed=fixed,actual=observed,random_mean=simulated.mean(),
                                 timing=simulated.mean()-fixed,selection=observed-simulated.mean()))
    data=pd.DataFrame(rows)
    base=pd.read_csv(source/"双本金独立账户.csv",parse_dates=["entry"])
    prior=base[base.rule.eq(DOUBLE)][["scope","entry","capital","net"]]
    check=data[data.bps.eq(0)].merge(prior,on=["scope","entry","capital"],validate="one_to_one")
    assert len(check)*2==len(data)
    np.testing.assert_allclose(check.actual,check.net,atol=1e-10)
    OUT.mkdir(exist_ok=True)
    data.to_csv(OUT/"双本金逐月收益拆分.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(excluded,columns=["scope","entry","cash"]).to_csv(OUT/"缺价排除.csv",index=False,encoding="utf-8-sig")
    rng=np.random.default_rng(321)
    results=[]
    for (scope,c,bps),g in data.groupby(["scope","capital","bps"]):
        for label,q in [("全部",g),("现金月",g[g.cash]),
                        ("现金月去掉选仓贡献最大月",g[g.cash].drop(g[g.cash].selection.idxmax())),
                        ("现金月2022年前",g[g.cash&g.entry.lt("2022-01-01")]),
                        ("现金月2022年起",g[g.cash&g.entry.ge("2022-01-01")]),
                        ("六月起现金月",g[g.cash&g.entry.ge("2026-06-01")])]:
            simulated=np.zeros(30000)
            for e in q.itertuples():
                simulated+=rng.choice(distributions[scope,e.entry,c,bps],size=len(simulated))
            results.append(dict(scope=scope,capital=c,bps=bps,sample=label,n=len(q),
                                informative=int(q.schedules.gt(1).sum()),
                                ahead=int(q.selection.gt(1e-10).sum()),
                                **(q[["fixed","actual","random_mean","timing","selection"]].mean()*100).to_dict(),
                                upper_tail=float(np.mean(simulated>=q.actual.sum()-1e-10))))
    s=pd.DataFrame(results)
    s.to_csv(OUT/"固定卖出日期和笔数汇总.csv",index=False,encoding="utf-8-sig")
    print(s[s.bps.eq(0)].round(3).to_string(index=False))


if __name__=="__main__":
    main()
