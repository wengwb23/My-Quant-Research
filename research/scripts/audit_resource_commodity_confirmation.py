"""Test commodity confirmation on the frozen low-breadth resource ETF selections."""
import numpy as np
import pandas as pd

from audit_low_breadth_a_paths import ROOT, RESULTS, STORE, CACHE, account


OUT=RESULTS/"research_resource_commodity_confirmation_results"
MAP={"coal":"JM.DCE","steel":"RB.SHF","metals":"CU.SHF","oil_gas":"SC.INE"}


def main():
    raw=pd.read_parquet(RESULTS/"research_low_breadth_a_paths_results/逐月行业及窗口.parquet")
    history=RESULTS/"research_low_breadth_resilience_attribution_results/共同日期双本金归因.csv"
    events=pd.read_csv(history,parse_dates=["entry","end"])
    theme=pd.read_csv(RESULTS/"research_low_breadth_industry_groups_results/逐月双本金同预算对照.csv",
                      parse_dates=["entry"]).set_index(["scope","entry","capital"])
    futures={}
    for code in set(MAP.values()):
        q=pd.read_parquet(ROOT/"data/resource_futures"/f"{code}.parquet")
        q["date"]=pd.to_datetime(q.trade_date,format="%Y%m%d")
        futures[code]=q.set_index("date").sort_index()
    fields=["date","ts_code","close","adj_close"]
    files=[STORE/"daily/510300.SH.parquet",*sorted(CACHE.glob("*_prices.parquet"))]
    market=pd.concat([pd.read_parquet(f,columns=fields).query("ts_code=='510300.SH'")
                      for f in files]).drop_duplicates("date",keep="last").set_index("date").sort_index()
    distributions=pd.read_parquet(STORE/"dividends.parquet").query("ts_code=='510300.SH'").copy()
    distributions["ex"]=pd.to_datetime(distributions.ex_date.astype(str).str[:8],format="%Y%m%d",errors="coerce")
    distributions=distributions[["ex","div_cash"]].dropna().drop_duplicates()
    by_month=dict(tuple(raw.groupby(["scope","entry"])))
    audits=[]; rows=[]
    for e in events.itertuples():
        group=by_month[e.scope,e.entry]
        top=group.sort_values(["A20","code"],ascending=[False,True]).head(5)
        selected=top[top.category.isin(MAP)].copy()
        if selected.empty: continue
        resilient_codes=e.selected.split("|") if isinstance(e.selected,str) else []
        signal=selected.signal.iloc[0]
        trading=market.loc[:signal].index[-21:-1]
        confirmation=[]
        for a in selected.itertuples():
            bars=futures[MAP[a.category]].reindex(trading)
            valid=(bars.settle.gt(0)&bars.pre_settle.gt(0)&bars.vol.gt(0)).all()
            gain=(bars.settle/bars.pre_settle).prod()-1 if valid else np.nan
            # Treat gaps against the previous main series mark as possible roll or data jumps.
            link=(bars.pre_settle/bars.settle.shift()).dropna()
            jump=int((link.sub(1).abs()>.005).sum())
            confirmation.append(gain)
            audits.append(dict(scope=e.scope,entry=e.entry,code=a.code,category=a.category,
                               capital=e.capital,known=bool(valid),commodity=MAP[a.category],
                               settle_change=gain,roll_gap_flags=jump))
        selected["commodity_return"]=confirmation
        dividend=distributions.loc[distributions.ex.gt(e.entry)&distributions.ex.le(e.end),"div_cash"].sum()
        benchmark=pd.DataFrame([dict(buy=market.at[e.entry,"close"],sell20=market.at[e.end,"close"],div20=dividend)])
        confirmed_theme=theme.loc[e.scope,e.entry,e.capital].codes
        theme_codes=confirmed_theme.split("|") if isinstance(confirmed_theme,str) else []
        for mode, pool in [("低广度A前五资源",selected),
                           ("资源抗跌",selected[selected.code.isin(resilient_codes)]),
                           ("资源同组确认",selected[selected.code.isin(theme_codes)])]:
            if pool.empty or pool.commodity_return.isna().any(): continue
            picks=pool[pool.commodity_return.gt(0)]
            k=len(picks)
            def net(basket):
                return sum(account(basket.iloc[[i]],e.capital/5,20)/5 for i in range(len(basket)))
            comparator=account(benchmark,e.capital*k/5,20)*k/5 if k else 0.
            actual=net(picks)
            placebo=net(pool)*k/len(pool)
            rows.append(dict(scope=e.scope,entry=e.entry,capital=e.capital,cash=e.cash,mode=mode,
                             candidates=len(pool),passed=k,net=actual,no_filter=net(pool),wide=comparator,
                             placebo=placebo,vs_wide=actual-comparator,vs_placebo=actual-placebo))
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(audits).to_csv(OUT/"期货与ETF匹配明细.csv",index=False,encoding="utf-8-sig")
    data=pd.DataFrame(rows)
    data.to_csv(OUT/"逐月双本金对照.csv",index=False,encoding="utf-8-sig")
    results=[]
    for (scope,mode,cap),g in data.groupby(["scope","mode","capital"]):
        for sample,q in [("全部",g),("现金月",g[g.cash]),
                         ("现金剔除2022年2月",g[g.cash&g.entry.ne("2022-02-07")]),
                         ("全部剔除2022年2月",g[g.entry.ne("2022-02-07")])]:
            results.append(dict(scope=scope,mode=mode,capital=cap,sample=sample,n=len(q),
                                triggered=int(q.passed.gt(0).sum()),changed=int(q.passed.lt(q.candidates).sum()),
                                **(q[["net","no_filter","wide","vs_wide","vs_placebo"]].sum()*100).to_dict()))
    summary=pd.DataFrame(results)
    summary.to_csv(OUT/"结果汇总.csv",index=False,encoding="utf-8-sig")
    print(summary.round(2).to_string(index=False))


if __name__=="__main__":
    main()
