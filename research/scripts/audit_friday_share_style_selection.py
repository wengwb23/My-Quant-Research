"""Same-date style rotation compared with a Monday-only ranking and a uniform style draw."""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from audit_low_breadth_a_paths import RESULTS, STORE, CACHE
from audit_low_breadth_partial_exit import evaluate
from audit_friday_share_price_divergence import STYLE


OUT=RESULTS/"research_friday_share_style_results"
FIXED={"510300.SH","510500.SH","159915.SZ"}


def main():
    reference=RESULTS/"research_friday_share_price_divergence_results/逐日共同样本.csv"
    dates=pd.read_csv(reference,parse_dates=["date","next_date","delayed_date"])
    dates=dates[dates.friday.eq(1)&dates.falling&dates.next_date.dt.dayofweek.eq(0)&
                dates.delayed_date.dt.dayofweek.eq(1)&dates.next_intraday.gt(0)].copy()
    d=pd.read_parquet(RESULTS/"research_market_weekday_flow_results/日度宽基量价及份额.parquet")
    d=d.sort_values(["code","date"])
    d["style"]=d.code.map(STYLE)
    d["wed"]=d.groupby("code").date.shift(-3)
    d["mon"]=d.next_intraday
    fields=["date","ts_code","open","close","adj_factor"]
    files=[STORE/"daily"/f"{code}.parquet" for code in STYLE]
    files+=sorted(CACHE.glob("*_prices.parquet"))+sorted((CACHE/"dividend_shadow_quotes").glob("*.parquet"))
    prices=pd.concat([pd.read_parquet(f,columns=fields).loc[lambda x:x.ts_code.isin(STYLE)] for f in files])
    px=prices.drop_duplicates(["date","ts_code"],keep="last").set_index(["ts_code","date"])
    div=pd.read_parquet(STORE/"dividends.parquet")
    div["ex"]=pd.to_datetime(div.ex_date.astype(str).str[:8],format="%Y%m%d",errors="coerce")
    div=div[div.ts_code.isin(STYLE)][["ts_code","ex","div_cash"]].dropna().drop_duplicates()
    groups=[]; event=[]
    for r in dates.itertuples():
        cohort=d[d.date.eq(r.date)].dropna(subset=["share","mon","daily","wed"]).copy()
        pieces=[]
        for g in cohort.itertuples():
            try:
                pre=px.loc[g.code,r.delayed_date]
                post=px.loc[g.code,g.wed]
            except KeyError:
                continue
            pay=div.loc[div.ts_code.eq(g.code)&div.ex.gt(r.delayed_date)&div.ex.le(g.wed),"div_cash"].sum()
            gross=(post.close+pay)/pre.open-1
            adjusted=post.close*post.adj_factor/(pre.open*pre.adj_factor)-1
            if not np.isfinite(gross) or abs(gross-adjusted)>=.005: continue
            pieces.append(dict(code=g.code,style=g.style,share=g.share,mon=g.mon,friday=g.daily,
                               buy=pre.open,sell=post.close,dividend=pay,gross=gross))
        eligible=pd.DataFrame(pieces)
        if eligible.empty:continue
        for pool,v in [("三只固定宽基",eligible[eligible.code.isin(FIXED)]),("全部宽基",eligible)]:
            if v["style"].nunique()!=3:continue
            monthly=v.groupby("style").agg(share_rank=("share",lambda x:x.gt(0).mean()),
                                           share=("share","mean"),mon=("mon","mean"),
                                           gross=("gross","mean"),members=("code","size"))
            share_pick=monthly.sort_values(["share_rank","share"],ascending=False).index[0]
            mon_pick=monthly.mon.idxmax()
            if monthly.loc[share_pick,"share"]<=0:continue
            for style,g in v.groupby("style"):
                groups.append(dict(date=r.date,pool=pool,majority=r.majority,style=style,
                                   chosen=style==share_pick,mon_chosen=style==mon_pick,
                                   **monthly.loc[style].to_dict()))
            for capital in [10000,100000]:
                for bps in [0,10]:
                    returns={}
                    for style,g in v.groupby("style"):
                        budget=capital/(5*len(g))
                        returns[style]=100*sum(evaluate(x.buy,x.sell,x.sell,x.dividend,x.dividend,
                                                       budget,0,bps)[0] for x in g.itertuples())/capital
                    event.append(dict(date=r.date,pool=pool,majority=r.majority,capital=capital,bps=bps,
                                      chosen=share_pick,mon_chosen=mon_pick,signal=returns[share_pick],
                                      monday=returns[mon_pick],random=np.mean(list(returns.values())),
                                      large=returns["大盘"]))
    OUT.mkdir(exist_ok=True)
    panel=pd.DataFrame(groups)
    panel.to_csv(OUT/"同日各风格份额及收益.csv",index=False,encoding="utf-8-sig")
    e=pd.DataFrame(event)
    e.to_csv(OUT/"逐次双本金风格选择.csv",index=False,encoding="utf-8-sig")
    common_dates=e.groupby("date").pool.nunique()
    common=e[e.date.isin(common_dates[common_dates.eq(2)].index)&e.majority.eq(1)].copy()
    common["selection_increment"]=common.signal-common.random
    common.to_csv(OUT/"两个ETF池共同日期.csv",index=False,encoding="utf-8-sig")
    rows=[]
    for (pool,c,bps),g in e.groupby(["pool","capital","bps"]):
        for name,q in [("全部",g),("全市场增份额触发",g[g.majority.eq(1)]),
                       ("增份额触发剔除2026",g[g.majority.eq(1)&g.date.dt.year.lt(2026)]),
                       ("2026年6月起",g[g.date.ge("2026-06-01")])]:
            q=q.sort_values("date")
            if len(q)<3:continue
            spread=q.signal-q.random
            fit=sm.OLS(spread,np.ones(len(q))).fit(cov_type="HAC",cov_kwds={"maxlags":4})
            lo,hi=np.asarray(fit.conf_int())[0]
            rows.append(dict(pool=pool,capital=c,bps=bps,sample=name,n=len(q),
                             disagreements=int(q.chosen.ne(q.mon_chosen).sum()),
                             **q[["signal","monday","random","large"]].mean().to_dict(),
                             selection=spread.mean(),lo=lo,hi=hi))
    summary=pd.DataFrame(rows)
    summary.to_csv(OUT/"同日期同预算结果.csv",index=False,encoding="utf-8-sig")
    print(summary[summary.bps.eq(0)].round(3).to_string(index=False))


if __name__=="__main__":
    main()
