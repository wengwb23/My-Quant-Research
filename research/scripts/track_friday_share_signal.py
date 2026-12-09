"""Capture as-observed ETF shares on Fridays and settle independent paper observations."""
import argparse
from datetime import datetime, time, timedelta, timezone
import os
import sys

from audit_low_breadth_a_paths import ROOT, RESULTS, STORE, CACHE
sys.path[:0]=[str(ROOT),str(ROOT/"src")]

import pandas as pd
from tushare.pro.client import DataApi
from etf_dividend_shadow import publish_snapshot, read_snapshot
from audit_friday_share_price_divergence import STYLE
from audit_low_breadth_partial_exit import evaluate


OUT=RESULTS/"research_friday_share_forward_results"
TZ=timezone(timedelta(hours=8))
MARKET="510300.SH"


def deadline(date):
    return datetime.combine(date.date(),time(9,15),TZ)


def quotes(day):
    stamp=day.strftime("%Y%m%d")
    fields=["date","ts_code","open","close","adj_factor"]
    sources=[CACHE/f"{stamp}_prices.parquet",CACHE/"dividend_shadow_quotes"/f"{stamp}.parquet"]
    frames=[pd.read_parquet(p,columns=fields) for p in sources if p.exists()]
    if not frames:return pd.DataFrame(columns=fields).set_index("ts_code")
    q=pd.concat(frames).drop_duplicates("ts_code",keep="last").set_index("ts_code")
    return q[q.date.eq(day)&q.open.gt(0)&q.close.gt(0)&q.adj_factor.gt(0)]


def shares(api,day):
    date=day.strftime("%Y%m%d")
    f=api.query("fund_share",trade_date=date,ts_code=",".join(STYLE),fields="ts_code,trade_date,fd_share")
    if f.empty:return pd.Series(dtype=float)
    assert f.trade_date.astype(str).eq(date).all() and f.ts_code.is_unique and set(f.ts_code)<=set(STYLE)
    return pd.to_numeric(f.set_index("ts_code").fd_share,errors="coerce").dropna()


def capture(friday,calendar):
    path=OUT/"冻结信号"/f"{friday:%Y%m%d}.json"
    if path.exists():
        read_snapshot(path)
        return
    token=os.getenv("TUSHARE_TOKEN") or (ROOT/"token.txt").read_text(encoding="utf8").strip()
    api=DataApi(token,timeout=12)
    if (calendar>friday).sum()<3 or friday not in calendar:
        start=friday-pd.Timedelta(days=7)
        end=friday+pd.Timedelta(days=14)
        local=api.query("trade_cal",exchange="SSE",start_date=start.strftime("%Y%m%d"),
                        end_date=end.strftime("%Y%m%d"))
        dates=pd.DatetimeIndex(pd.to_datetime(local.cal_date.astype(str),format="%Y%m%d"))
        if not dates.sort_values().equals(pd.date_range(start,end)):
            raise ValueError("交易日历未齐")
        calendar=dates[local.is_open.astype(int).eq(1)].sort_values()
    loc=calendar.get_loc(friday)
    prior=calendar[loc-1]
    monday,tuesday,wednesday=calendar[loc+1:loc+4]
    week=calendar[loc-4:loc+1]
    if (list(week.dayofweek)!=[0,1,2,3,4] or list([monday.dayofweek,tuesday.dayofweek,wednesday.dayofweek])!=[0,1,2]):
        raise ValueError("本次观察要求正常的信号周与下周一至周三")
    if not datetime.combine(friday.date(),time(15),TZ)<=datetime.now(TZ)<deadline(monday):
        raise ValueError("周五输入只能在收盘后且下周一开盘前冻结")
    a,b=shares(api,prior),shares(api,friday)
    current,past=quotes(friday),quotes(prior)
    rows=[]
    for code,style in STYLE.items():
        if code not in a or code not in b or code not in current.index or code not in past.index:continue
        x,y=current.loc[code],past.loc[code]
        if min(a[code],b[code])<=0 or x.adj_factor!=y.adj_factor:continue
        rows.append(dict(code=code,style=style,previous_shares=float(a[code]),shares=float(b[code]),
                         prior_close=float(y.close),advance=bool(b[code]>a[code]),
                         return_day=float(x.close/y.close-1)))
    data=pd.DataFrame(rows)
    if len(data)<3 or data["style"].nunique()<2:raise ValueError("份额、报价的共同覆盖不足")
    now=datetime.now(TZ)
    if now>=deadline(monday):raise ValueError("冻结时已超过前向观察截止时间")
    up_styles=int(data.groupby("style").advance.mean().gt(.5).sum())
    weighted=(data.prior_close*(data.shares-data.previous_shares)).sum()/(
        data.prior_close*data.previous_shares).sum()
    publish_snapshot(path,dict(schema=1,observed_at=now.isoformat(),friday=str(friday.date()),
                               previous_session=str(prior.date()),weighted_share=float(weighted),
                               monday=str(monday.date()),tuesday=str(tuesday.date()),wednesday=str(wednesday.date()),
                               price_move=float(data.return_day.mean()),share_breadth=float(data.advance.mean()),
                               positive_styles=up_styles,signal=bool(data.advance.mean()>.5 and up_styles>=2),
                               eligible=data.to_dict("records")))


def refresh():
    OUT.mkdir(exist_ok=True)
    rows=[]
    payouts=pd.read_parquet(STORE/"dividends.parquet")
    payouts=payouts.loc[payouts.ts_code.eq(MARKET),["ex_date","div_cash"]].drop_duplicates()
    for path in sorted((OUT/"冻结信号").glob("*.json")):
        f=read_snapshot(path)
        monday,tuesday,wednesday=[pd.Timestamp(f[k]) for k in ("monday","tuesday","wednesday")]
        day=quotes(monday)
        codes=[row["code"] for row in f["eligible"]]
        confirmation=OUT/"周一确认"/path.name
        if (not confirmation.exists() and set(codes)<=set(day.index) and
                datetime.now(TZ)>=datetime.combine(monday.date(),time(15),TZ)):
            r=day.loc[codes].close/day.loc[codes].open-1
            now=datetime.now(TZ)
            publish_snapshot(confirmation,dict(recorded_at=now.isoformat(),prospective=now<deadline(tuesday),
                                               monday_intraday=float(r.mean()),confirmed=bool(r.mean()>0)))
        result=read_snapshot(confirmation) if confirmation.exists() else {}
        eligible=f["price_move"]<=0 and f["signal"]
        weighted=f.get("weighted_share")
        weighted_source="随信号冻结"
        if weighted is None:
            # Preserve the earlier archive and reuse its independently checked amount bridge.
            bridge=RESULTS/"research_friday_share_amount_vs_breadth_results/12月4日资金结构.csv"
            if f["friday"]=="2026-12-04" and bridge.exists():
                weighted=float(pd.read_csv(bridge).weighted_contribution.sum()/100)
                weighted_source="用已冻结份额追溯计算"
            else:
                weighted_source="未记录"
        state=("周五条件满足" if eligible else "净额正但未扩散"
               if f["price_move"]<=0 and not f["signal"] and weighted is not None and weighted>0
               else "量价或扩散条件未满足")
        record=dict(friday=f["friday"],observed_at=f["observed_at"],friday_return=f["price_move"],
                    share_breadth=f["share_breadth"],positive_styles=f["positive_styles"],
                    weighted_share=weighted,weighted_source=weighted_source,
                    covered_funds=len(codes),uncovered_funds="|".join(sorted(set(STYLE)-set(codes))),
                    friday_state=state,
                    friday_eligible=eligible,monday_return=result.get("monday_intraday"),
                    prospective_confirmation=result.get("prospective"),
                    status="等待周一" if eligible and not result else
                           "等待结算" if eligible and result.get("confirmed") else "条件未触发")
        a,b=quotes(tuesday),quotes(wednesday)
        if MARKET in a.index:
            day_return=a.at[MARKET,"close"]/a.at[MARKET,"open"]-1
            record["tuesday_intraday"]=float(day_return)
        if MARKET in a.index and MARKET in b.index:
            record["tue_open_to_wed_close_gross"]=float(
                b.at[MARKET,"close"]*b.at[MARKET,"adj_factor"]/
                (a.at[MARKET,"open"]*a.at[MARKET,"adj_factor"])-1)
        if eligible and result.get("confirmed") and MARKET in a.index and MARKET in b.index:
            enter,exit=a.loc[MARKET],b.loc[MARKET]
            div=payouts.loc[payouts.ex_date.astype(str).str[:8].eq(wednesday.strftime("%Y%m%d")),"div_cash"].sum()
            assert abs((exit.close+div)/enter.open-exit.close*exit.adj_factor/(enter.open*enter.adj_factor))<.005
            record["status"]="已结算" if result["prospective"] else "回放已结算"
            for cap in (10000,100000):
                pnl,fee,_,_=evaluate(enter.open,exit.close,exit.close,div,div,cap/5,0,0)
                record[f"net_{cap}"]=pnl/cap
                record[f"fees_{cap}"]=fee
        rows.append(record)
    ledger=pd.DataFrame(rows)
    ledger.to_csv(OUT/"前向观察账本.csv",index=False,encoding="utf-8-sig")
    ledger.to_csv(OUT/"forward_calendar_diffusion_log.csv",index=False,encoding="utf-8-sig")
    print(ledger.to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--capture",type=pd.Timestamp)
    args=parser.parse_args()
    if args.capture is not None:
        cal=pd.concat([pd.read_parquet(STORE/"trade_calendar.parquet"),
                       pd.read_parquet(RESULTS/"research_current_gold_defense_results/补充交易日历.parquet")])
        cal=cal.drop_duplicates("cal_date",keep="last")
        dates=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open.astype(int).eq(1),"cal_date"])).sort_values()
        capture(args.capture,dates)
    refresh()
