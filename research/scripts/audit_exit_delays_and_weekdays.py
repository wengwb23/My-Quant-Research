"""Frozen double-weak exit dates, delay controls and true-weekday residual information."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from audit_low_breadth_a_paths import RESULTS, STORE, CACHE
from audit_low_breadth_holding_exits import DOUBLE, FIXED
from audit_low_breadth_partial_exit import evaluate


OUT=RESULTS/"research_exit_delays_and_weekdays_results"
ONE,FIVE,MON="延后一日","延后五日","真实周一确认"


def main():
    src=RESULTS/"research_low_breadth_holding_exits_results"
    old=pd.read_csv(src/"逐仓退出明细.csv",parse_dates=["entry","exit"])
    plans=old[old.rule.isin([FIXED,DOUBLE])].pivot(
        index=["scope","entry","cash","code"],columns="rule",values="exit").reset_index()
    reps=pd.read_parquet(RESULTS/"research_low_breadth_a_paths_results/逐月行业及窗口.parquet").set_index(
        ["scope","entry","code"])
    codes=set(plans.code)|{"510300.SH","510500.SH"}
    fields=["date","ts_code","close","adj_close"]
    files=[STORE/"daily"/f"{code}.parquet" for code in sorted(codes)]+sorted(CACHE.glob("*_prices.parquet"))
    quotes=pd.concat([pd.read_parquet(f,columns=fields).loc[lambda q:q.ts_code.isin(codes)]
                      for f in files if f.exists()]).drop_duplicates(["date","ts_code"],keep="last")
    adj=quotes.pivot(index="date",columns="ts_code",values="adj_close").sort_index().dropna(subset=["510300.SH"])
    days=adj.index
    raw=quotes.pivot(index="date",columns="ts_code",values="close").reindex(days)
    log=np.log(adj.where(adj.gt(0))).diff()
    m=log["510300.SH"]
    s=log["510500.SH"]-m
    div=pd.read_parquet(STORE/"dividends.parquet")
    div["ex"]=pd.to_datetime(div.ex_date.astype(str).str[:8],format="%Y%m%d",errors="coerce")
    div=div[["ts_code","ex","div_cash"]].dropna().drop_duplicates()
    rows=[]; tests=[]; weekday=[]; exclusions=[]
    for (scope,entry),g in plans.groupby(["scope","entry"]):
        stage=[]
        for r in g.to_dict("records"):
            code=r["code"]; stop=r[FIXED]; due=r[DOUBLE]
            pos=days.get_loc(due); last=days.get_loc(stop)
            prior=reps.loc[scope,entry,code]
            residual=log[code]-prior.beta_market*m-prior.beta_size*s
            pivot=dict(scope=scope,entry=entry,cash=r["cash"],code=code)
            for i in range(days.get_loc(entry),last-2):
                if i<5 or i+6>last:continue
                weekday.append(dict(pivot,date=days[i],dow=days[i].dayofweek,day=residual.iloc[i],
                                    prior4=residual.iloc[i-4:i].sum(min_count=4),
                                    y=residual.iloc[i+2:i+7].sum(min_count=5)))
            early=due<stop
            d1=days[min(pos+1,last)] if early else stop
            d5=days[min(pos+5,last)] if early else stop
            friday=days[pos-1]
            normal_week=early and friday.dayofweek==4 and due.dayofweek==0 and d1.dayofweek==1 and d1<stop
            mon=residual.at[due]
            confirm=d1 if normal_week and pd.notna(mon) and mon<0 else stop
            if not normal_week or pd.isna(mon):confirm=due
            schedule=[(FIXED,stop),(DOUBLE,due),(ONE,d1),(FIVE,d5),(MON,confirm)]
            d=div[div.ts_code.eq(code)&div.ex.gt(entry)&div.ex.le(stop)]
            buy=raw.at[entry,code]
            if not all(raw.at[date,code]>0 and abs(
                (raw.at[date,code]+d.loc[d.ex.le(date),"div_cash"].sum())/buy
                -adj.at[date,code]/adj.at[entry,code])<.005 for _,date in schedule):
                exclusions.append(pivot)
                continue
            if normal_week and pd.notna(mon):
                tests.append(dict(pivot,friday=friday,monday=due,friday_residual=residual.at[friday],
                                  monday_residual=mon,tue_to_stop=adj.at[stop,code]/adj.at[d1,code]-1))
            for label,day in schedule:
                payout=d.loc[d.ex.le(day),"div_cash"].sum()
                sell=raw.at[day,code]
                for c in [10000,100000]:
                    for bps in [0,10]:
                        pnl=evaluate(buy,sell,sell,payout,payout,c/5,0,bps)[0]/c
                        stage.append(dict(pivot,rule=label,exit=day,cap=c,bps=bps,net=pnl))
        if len(stage)==5*5*2*2: rows.extend(stage)
    OUT.mkdir(exist_ok=True)
    data=pd.DataFrame(rows)
    data.to_csv(OUT/"逐仓双本金延迟账本.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(tests).to_csv(OUT/"真实周五周一触发.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(exclusions,columns=["scope","entry","cash","code"]).to_csv(
        OUT/"共同月份排除.csv",index=False,encoding="utf-8-sig")
    events=data.groupby(["scope","entry","cash","cap","bps","rule"],as_index=False).net.sum()
    orig=pd.read_csv(src/"双本金独立账户.csv",parse_dates=["entry"]).rename(columns={"capital":"cap"})
    check=events[events.rule.eq(DOUBLE)&events.bps.eq(0)].merge(orig,on=["scope","entry","cap","rule","cash"])
    np.testing.assert_allclose(check.net_x,check.net_y,atol=1e-10)
    summaries=[]
    for (scope,c,bps),g in events.groupby(["scope","cap","bps"]):
        for label,z in [("全部",g),("现金月",g[g.cash]),("现金剔除2021年2月",g[g.cash&g.entry.ne("2021-02-01")]),
                        ("六月起现金月",g[g.cash&g.entry.ge("2026-06-01")])]:
            w=z.pivot(index="entry",columns="rule",values="net")
            for rule in w:
                delta=w[rule]-w[DOUBLE]
                summaries.append(dict(scope=scope,capital=c,bps=bps,sample=label,rule=rule,n=len(w),
                                      net=100*w[rule].mean(),diff=100*delta.mean(),
                                      wins=int(delta.gt(1e-10).sum()),losses=int(delta.lt(-1e-10).sum())))
    pd.DataFrame(summaries).to_csv(OUT/"延迟与周一确认汇总.csv",index=False,encoding="utf-8-sig")
    d=pd.DataFrame(weekday).dropna(subset=["day","prior4","y"])
    d["mon"]=d.dow.eq(0).astype(int); d["fri"]=d.dow.eq(4).astype(int)
    diagnostics=[]
    for scope,g in d.groupby("scope"):
        for label,z in [("全部低广度",g),("现金月",g[g.cash]),
                        ("2022年以后",g[g.date.dt.year.ge(2022)])]:
            fit=smf.ols("y~day+prior4+C(dow)+day:mon+day:fri+C(code)",z).fit(
                cov_type="cluster",cov_kwds={"groups":z.date.dt.to_period("M")})
            for name in ["day:mon","day:fri"]:
                low,high=fit.conf_int().loc[name]
                diagnostics.append(dict(scope=scope,sample=label,term=name,n=len(z),months=z.date.dt.to_period("M").nunique(),
                                        beta=fit.params[name],lo=low,hi=high))
    pd.DataFrame(diagnostics).to_csv(OUT/"周一周五增量检验.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":
    main()
