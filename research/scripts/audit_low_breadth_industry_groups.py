"""Test same-group confirmation without altering the archived A universe or dates."""
import pandas as pd
from audit_low_breadth_a_paths import RESULTS, STORE, CACHE, account


OUT = RESULTS/"research_low_breadth_industry_groups_results"
# Fixed economic buckets used identically across years and universe versions.
GROUPS = {
    "资源原材料": "coal oil_gas metals steel chemicals materials",
    "科技通信": "semiconductor electronics software telecom media",
    "金融地产": "bank insurance_finance securities realestate construction",
    "工业制造": "industry_machinery defense auto clean_energy",
    "消费医疗": "consumer appliances retail_tourism agriculture healthcare",
    "公共服务": "transport utilities environment",
}


def main():
    source=RESULTS/"research_low_breadth_a_paths_results"
    reps=pd.read_parquet(source/"逐月行业及窗口.parquet")
    groups={c:label for label,cats in GROUPS.items() for c in cats.split()}
    assert set(reps.category)<=set(groups)
    base=pd.read_csv(RESULTS/"research_low_breadth_resilience_attribution_results/共同日期双本金归因.csv",
                     parse_dates=["entry","end"])
    fields=["date","ts_code","close","adj_close"]
    quote_files=[STORE/"daily/510300.SH.parquet",*sorted(CACHE.glob("*_prices.parquet"))]
    market=pd.concat([pd.read_parquet(f,columns=fields).query("ts_code=='510300.SH'")
                      for f in quote_files]).drop_duplicates("date",keep="last").set_index("date")
    div=pd.read_parquet(STORE/"dividends.parquet").query("ts_code=='510300.SH'").copy()
    div["ex"]=pd.to_datetime(div.ex_date.astype(str).str[:8],format="%Y%m%d",errors="coerce")
    div=div[["ex","div_cash"]].dropna().drop_duplicates()
    cohorts=dict(tuple(reps.groupby(["scope","entry"])))
    rows=[]; names=[]
    for t in base.itertuples():
        raw=cohorts[t.scope,t.entry].copy()
        raw["theme"]=raw.category.map(groups)
        eligible=raw.return20.le(0)&raw.return20.gt(t.preceding_market)&raw.A20.ge(raw.A20.median())
        counts=raw.loc[eligible].groupby("theme").category.nunique()
        original=raw.loc[raw.code.isin(t.selected.split("|"))].copy() if t.k else raw.iloc[:0].copy()
        original["support"]=original.theme.map(counts).fillna(0)
        selected=original.loc[original.support.ge(2)]
        k=len(selected)
        for v in original.itertuples():
            names.append(dict(scope=t.scope,entry=t.entry,capital=t.capital,code=v.code,
                              theme=v.theme,support=v.support,gross=v.gross20))
        def sleeves(picks):
            return sum(account(picks.iloc[[i]],t.capital/5,20)/5 for i in range(len(picks)))
        buy=market.at[t.entry,"close"]; sell=market.at[t.end,"close"]
        distributions=div.loc[div.ex.gt(t.entry)&div.ex.le(t.end),"div_cash"].sum()
        mark=pd.DataFrame([dict(buy=buy,sell20=sell,div20=distributions)])
        wide=account(mark,t.capital*k/5,20)*k/5 if k else 0.
        net=sleeves(selected)
        placebo=t.sector_net*k/t.k if t.k else 0.
        rows.append(dict(scope=t.scope,entry=t.entry,capital=t.capital,cash=t.cash,original=t.k,
                         confirmed=k,codes="|".join(selected.code),net=net,wide=wide,
                         matching_placebo=placebo,vs_wide=net-wide,vs_placebo=net-placebo))
    events=pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    events.to_csv(OUT/"逐月双本金同预算对照.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(names).to_csv(OUT/"行业联动明细.csv",index=False,encoding="utf-8-sig")
    pd.Series(groups,name="group").to_csv(OUT/"固定分组.csv",encoding="utf-8-sig")
    results=[]
    for (scope,cap),g in events.groupby(["scope","capital"]):
        for label,q in [("全部",g),("现金月",g[g.cash]),("现金剔除2022年2月",g[g.cash&g.entry.ne("2022-02-07")]),
                        ("六月起现金月",g[g.cash&g.entry.ge("2026-06-01")])]:
            active=q[q.confirmed.gt(0)]
            results.append(dict(scope=scope,capital=cap,sample=label,n=len(q),trigger=len(active),
                                wins=int(active.net.gt(0).sum()),**(q[["net","wide","matching_placebo",
                                    "vs_wide","vs_placebo"]].sum()*100).to_dict()))
    summary=pd.DataFrame(results)
    summary.to_csv(OUT/"触发与收益汇总.csv",index=False,encoding="utf-8-sig")
    print(summary.round(2).to_string(index=False))


if __name__=="__main__":
    main()
