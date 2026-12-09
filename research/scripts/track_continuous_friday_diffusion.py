"""Poll as-observed shares, freeze both continuous scores and publish paper outcomes."""
import argparse
from datetime import datetime, time, timedelta
import os

import pandas as pd
from tushare.pro.client import DataApi
from audit_low_breadth_a_paths import RESULTS
from audit_friday_share_expanded_universe import ORIGINAL, broad_catalog
from track_friday_share_signal import (
    CACHE, ROOT, STORE, TZ, MARKET, deadline, publish_snapshot, read_snapshot, quotes, evaluate,
)


OUT=ROOT/"research/results/research_friday_continuous_forward_results"
CACHE_OUT=ROOT/"data/etf_diffusion_observations"
STYLES=["大盘及综合","中小盘","成长板"]


def checked_day(api, endpoint, day):
    stamp=day.strftime("%Y%m%d")
    q=api.query(endpoint,trade_date=stamp)
    if not q.empty and (len(q)>=5000 or not q.trade_date.astype(str).eq(stamp).all() or
                        q.ts_code.duplicated().any()):
        raise ValueError(f"{endpoint} 日期、重复代码或行数核验失败")
    return q


def fetch_amount(api, day):
    path=CACHE_OUT/f"{day:%Y%m%d}_amount.parquet"
    if path.exists():
        return pd.read_parquet(path)
    data=checked_day(api,"fund_daily",day)
    if data.empty:raise ValueError("ETF 成交额尚未可见")
    data=data[["ts_code","amount"]]
    apath=path.with_suffix(".tmp")
    data.to_parquet(apath,index=False)
    apath.replace(path)
    return data


def day_market(api, day):
    a=checked_day(api,"fund_daily",day)
    b=checked_day(api,"fund_adj",day)
    if a.empty or b.empty:return pd.DataFrame(columns=["close","adj_factor"])
    return a[["ts_code","open","close"]].merge(b[["ts_code","adj_factor"]],on="ts_code",validate="one_to_one").set_index("ts_code")


def automatic_poll():
    now=datetime.now(TZ)
    today=pd.Timestamp(now.date())
    weekday=today.dayofweek
    friday=today-pd.Timedelta(days=(weekday-4)%7)
    pre_monday=(weekday in (5,6) or (weekday==4 and now.hour>=15) or
                (weekday==0 and now.time()<time(9,15)))
    if pre_monday:
        try:
            observe(friday)
        except ValueError as exc:
            if str(exc)!="节假日周单列，当前前向规则仅登记完整星期":raise
            print(f"{friday.date()} 节假日周，未进入普通周样本")
    if weekday in (0,1,2,3) and (OUT/"冻结分数"/f"{friday:%Y%m%d}.json").exists():
        f=read_snapshot(OUT/"冻结分数"/f"{friday:%Y%m%d}.json")
        for label in ["monday","tuesday","wednesday"]:
            day=pd.Timestamp(f[label])
            if now<datetime.combine(day.date(),time(15),TZ):continue
            cache=OUT/"清算报价"/f"{day:%Y%m%d}.parquet"
            if cache.exists():continue
            if MARKET in quotes(day).index:continue
            token=os.getenv("TUSHARE_TOKEN") or (ROOT/"token.txt").read_text(encoding="utf8").strip()
            q=day_market(DataApi(token,timeout=15),day)
            if MARKET not in q.index:continue
            q=q.loc[q.open.gt(0)&q.close.gt(0)&q.adj_factor.gt(0)].copy()
            q["date"]=day
            cache.parent.mkdir(parents=True,exist_ok=True)
            q.to_parquet(cache.with_suffix(".tmp"))
            cache.with_suffix(".tmp").replace(cache)


def outcome_quotes(day):
    cache=OUT/"清算报价"/f"{day:%Y%m%d}.parquet"
    return pd.read_parquet(cache) if cache.exists() else quotes(day)


def observe(friday):
    CACHE_OUT.mkdir(exist_ok=True)
    p=OUT/"冻结分数"/f"{friday:%Y%m%d}.json"
    if p.exists():return read_snapshot(p)
    start=friday-pd.Timedelta(days=40)
    end=friday+pd.Timedelta(days=14)
    api=DataApi(os.getenv("TUSHARE_TOKEN") or (ROOT/"token.txt").read_text(encoding="utf8").strip(),timeout=15)
    cal=api.query("trade_cal",exchange="SSE",start_date=start.strftime("%Y%m%d"),end_date=end.strftime("%Y%m%d"))
    opened=pd.DatetimeIndex(pd.to_datetime(cal.cal_date.astype(str),format="%Y%m%d"))
    if not opened.sort_values().equals(pd.date_range(start,end)):raise ValueError("交易日历未齐")
    calendar=opened[cal.is_open.astype(int).eq(1)].sort_values()
    i=calendar.get_loc(friday)
    monday,tuesday,wednesday=calendar[i+1:i+4]
    if list(calendar[i-4:i+1].dayofweek)!=[0,1,2,3,4] or [monday.dayofweek,tuesday.dayofweek,wednesday.dayofweek]!=[0,1,2]:
        raise ValueError("节假日周单列，当前前向规则仅登记完整星期")
    now=datetime.now(TZ)
    if not datetime.combine(friday.date(),time(15),TZ)<=now<deadline(monday):
        raise ValueError("须在周五收盘后、下周一09:15前观测")
    prior=calendar[i-1]
    before=checked_day(api,"fund_share",prior)
    after=checked_day(api,"fund_share",friday)
    observed=datetime.now(TZ)
    catalog=broad_catalog()
    active=catalog[catalog.listed.le(friday)&(catalog.ended.isna()|catalog.ended.gt(friday))]
    observed_codes=sorted(set(after.ts_code)&set(active.index)) if not after.empty else []
    publish_snapshot(OUT/"查询记录"/f"{friday:%Y%m%d}_{observed:%Y%m%dT%H%M%S%f}.json",
                     dict(friday=str(friday.date()),observed_at=observed.isoformat(),universe=len(active),
                          returned=observed_codes,missing=sorted(set(active.index)-set(observed_codes)),
                          source="Tushare fund_share"))
    if before.empty or after.empty:return None
    amt=pd.concat([fetch_amount(api,day).set_index("ts_code").amount.rename(day)
                   for day in calendar[i-19:i+1]],axis=1)
    a,b=day_market(api,prior),day_market(api,friday)
    if a.empty or b.empty:return None
    old=before.set_index("ts_code").fd_share.rename("old")
    new=after.set_index("ts_code").fd_share.rename("new")
    q=active[["benchmark_id","family"]].join(old).join(new).join(
        a[["close","adj_factor"]].add_prefix("prior_")).join(b[["close","adj_factor"]])
    q["liquidity"]=amt.mean(axis=1).where(amt.count(axis=1)==20)
    q["eligible"]=q.old.gt(0)&q.new.gt(0)&q.prior_close.gt(0)&q.close.gt(0)&q.adj_factor.gt(0)&(
        q.prior_adj_factor.eq(q.adj_factor))&q.liquidity.ge(5000)
    allowed=q[q.eligible].copy()
    allowed["net"]=(allowed.new-allowed.old)*allowed.prior_close
    allowed["assets"]=allowed.old*allowed.prior_close
    allowed["day_return"]=allowed.close/allowed.prior_close-1
    idx=allowed.groupby(["benchmark_id","family"]).agg(net=("net","sum"),assets=("assets","sum"),
                                                       products=("net","size")).reset_index()
    leaders=allowed.sort_values("liquidity",ascending=False,kind="stable").drop_duplicates("benchmark_id")
    idx=idx.join(leaders.assign(leader=leaders.index).set_index("benchmark_id")[
        ["day_return","leader"]],on="benchmark_id")
    pools={}
    for name,deck,wanted in [("七指数",idx[idx.benchmark_id.isin(ORIGINAL)],set(ORIGINAL)),
                            ("十六指数",idx,set(active.benchmark_id))]:
        freq=deck.net.gt(0).groupby(deck.family).mean()
        records={style:dict(indexes=int(deck.family.eq(style).sum()),
                            positive=int((deck.family.eq(style)&deck.net.gt(0)).sum()),
                            rate=float(freq[style]) if style in freq else None) for style in STYLES}
        complete=set(deck.benchmark_id)>=wanted
        pools[name]=dict(indexes=len(deck),products=int(deck.products.sum()),complete=complete,
                         missing_indexes=sorted(wanted-set(deck.benchmark_id)),styles=records,
                         score=float(freq.mean()) if set(freq.index)==set(STYLES) else None,
                         friday_return=float(deck.day_return.mean()) if len(deck) else None,
                         flow=float(deck.net.sum()/deck.assets.sum()) if len(deck) else None)
    if not all(pools[name]["complete"] and pools[name]["score"] is not None for name in pools):
        # Keep coverage failures as observations; a later query can still complete the week.
        publish_snapshot(OUT/"未齐评分"/f"{friday:%Y%m%d}_{observed:%Y%m%dT%H%M%S%f}.json",
                         dict(friday=str(friday.date()),observed_at=observed.isoformat(),pools=pools))
        return None
    now=datetime.now(TZ)
    if now>=deadline(monday):raise ValueError("评分完成时已超过冻结截止")
    publish_snapshot(p,dict(schema=1,friday=str(friday.date()),observed_at=observed.isoformat(),
                            frozen_at=now.isoformat(),monday=str(monday.date()),tuesday=str(tuesday.date()),
                            wednesday=str(wednesday.date()),pools=pools,
                            votes=idx.to_dict("records")))
    return read_snapshot(p)


def refresh():
    OUT.mkdir(exist_ok=True)
    entries=[]
    reference=pd.read_csv(RESULTS/"research_friday_continuous_diffusion_results/七与十六指数共同周.csv",
                          parse_dates=["date"])
    for path in sorted((OUT/"冻结分数").glob("*.json")):
        f=read_snapshot(path)
        monday,tuesday,wednesday=[pd.Timestamp(f[k]) for k in ["monday","tuesday","wednesday"]]
        a,b,c=[outcome_quotes(x) for x in [monday,tuesday,wednesday]]
        prior=reference[reference.date.lt(pd.Timestamp(f["friday"]))]
        scores={name:value["score"] for name,value in f["pools"].items()}
        for name,data in f["pools"].items():
            ids=set(ORIGINAL) if name=="七指数" else {x["benchmark_id"] for x in f["votes"]}
            cohort={x["leader"] for x in f["votes"] if x["benchmark_id"] in ids and "leader" in x}
            hist=prior[name].dropna().round(12)
            rounded=round(data["score"],12)
            row=dict(friday=f["friday"],pool=name,observed_at=f["observed_at"],frozen_at=f["frozen_at"],
                     score=data["score"],flow=data["flow"],indexes=data["indexes"],products=data["products"],
                     **{style:value["rate"] for style,value in data["styles"].items()},
                     friday_return=data["friday_return"],两池分数差=scores["七指数"]-scores["十六指数"],
                     历史参照周数=len(hist),
                     历史分位=(hist.lt(rounded).sum()+.5*hist.eq(rounded).sum())/len(hist)
                     if len(hist) else None)
            if cohort and cohort<=set(a.index):
                row["同池周一日内"]=float((a.loc[list(cohort),"close"]/a.loc[list(cohort),"open"]-1).mean())
            if MARKET in a.index:row["沪深300周一日内"]=float(a.at[MARKET,"close"]/a.at[MARKET,"open"]-1)
            if MARKET in b.index:row["沪深300周二日内"]=float(b.at[MARKET,"close"]/b.at[MARKET,"open"]-1)
            if MARKET in b.index and MARKET in c.index:
                p,q=b.loc[MARKET],c.loc[MARKET]
                row["周二开盘至周三收盘"]=(q.close*q.adj_factor)/(p.open*p.adj_factor)-1
                if p.adj_factor==q.adj_factor:
                    for cap in (10000,100000):
                        for bps in (0,5,10,15):
                            net,_,_,_=evaluate(p.open,q.close,q.close,0.,0.,cap/5,0,bps)
                            row[f"模拟_{cap}_{bps}bp"]=net/cap
            entries.append(row)
    columns=["friday","pool","observed_at","frozen_at","score","flow","indexes","products",*STYLES,"friday_return"]
    data=pd.DataFrame(entries) if entries else pd.DataFrame(columns=columns)
    data.to_csv(OUT/"双池连续扩散前向账本.csv",index=False,encoding="utf-8-sig")
    return data


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observe",type=pd.Timestamp)
    parser.add_argument("--automatic",action="store_true")
    args=parser.parse_args()
    if args.observe is not None:
        outcome=observe(args.observe)
        print("已冻结完整双池" if outcome else "已记录覆盖，等待份额或指数数据齐全",flush=True)
    if args.automatic:
        automatic_poll()
    print(refresh().to_string(index=False))
