"""Commodity lead-lag diagnostics on all archived resource industry representatives."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from audit_low_breadth_a_paths import ROOT, RESULTS, STORE, CACHE
from audit_resource_commodity_confirmation import MAP


OUT=RESULTS/"research_resource_futures_predictive_results"


def build_panel():
    reps=pd.read_parquet(RESULTS/"research_extended_price_history_results/industry_representatives.parquet")
    reps=reps[reps.scope.isin(["全目录分类纠正版","原720重建遗留版"])&reps.category.isin(MAP)].copy()
    assert not reps.duplicated(["scope","signal","category"]).any()
    codes=set(reps.code)|{"510300.SH"}
    files=[STORE/"daily"/f"{c}.parquet" for c in sorted(codes)]+sorted(CACHE.glob("*_prices.parquet"))
    quotes=pd.concat([pd.read_parquet(f,columns=["date","ts_code","adj_close"]).loc[lambda d:d.ts_code.isin(codes)]
                      for f in files if f.exists()])
    px=quotes.drop_duplicates(["date","ts_code"],keep="last").pivot(
        index="date",columns="ts_code",values="adj_close").sort_index().dropna(subset=["510300.SH"])
    futures={}
    for name,code in MAP.items():
        q=pd.read_parquet(ROOT/"data/resource_futures"/f"{code}.parquet")
        q["date"]=pd.to_datetime(q.trade_date,format="%Y%m%d")
        q=q.set_index("date").sort_index().reindex(px.index)
        ratios=q.settle.div(q.pre_settle).where(q.settle.gt(0)&q.pre_settle.gt(0)&q.vol.gt(0))
        futures[name]=np.log(ratios).rolling(20,min_periods=20).sum().shift().pipe(np.expm1)
    rows=[]
    for e in reps.itertuples():
        pos=px.index.get_loc(e.entry)
        value=futures[e.category].get(e.signal,np.nan)
        buy=px.at[e.entry,e.code] if e.code in px else np.nan
        for h in (5,20):
            end=px.index[pos+h] if pos+h<len(px) else pd.NaT
            etf=px.at[end,e.code]/buy-1 if pd.notna(end) and np.isfinite(buy) else np.nan
            wide=px.at[end,"510300.SH"]/px.at[e.entry,"510300.SH"]-1 if pd.notna(end) else np.nan
            rows.append(dict(scope=e.scope,signal=e.signal,entry=e.entry,end=end,category=e.category,
                             code=e.code,breadth=e.breadth,h=h,momentum=e.return20,a=e.A20,
                             commodity=value,forward=etf,market=wide,relative=etf-wide))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    source=build_panel()
    source.to_csv(OUT/"行业月原始覆盖.csv",index=False,encoding="utf-8-sig")
    data=source.dropna(subset=["commodity","forward","market","momentum","a"]).copy()
    controls="momentum+a+breadth+C(category)"
    summaries=[]; predictions=[]
    for (scope,h),group in data.groupby(["scope","h"]):
        for sample,g in [("全部",group),("低广度",group[group.breadth.lt(.7)]),
                         ("低广度剔除2022年2月",group[group.breadth.lt(.7)&group.entry.ne("2022-02-07")])]:
            date_counts=g.groupby("signal").signal.transform("size")
            for y in ["forward","relative"]:
                fit=smf.wls(f"{y}~{controls}+commodity",g,weights=1/date_counts).fit(
                    cov_type="cluster",cov_kwds={"groups":g.signal})
                interval=fit.conf_int().loc["commodity"]
                summaries.append(dict(scope=scope,h=h,sample=sample,target=y,rows=len(g),
                                      months=g.signal.nunique(),etfs=g.code.nunique(),
                                      contemporaneous=g.commodity.corr(g.momentum),
                                      forward_corr=g.commodity.corr(g[y]),beta=fit.params["commodity"],
                                      ci_low=interval.iloc[0],ci_high=interval.iloc[1]))
            if "剔除" in sample: continue
            for year in range(2020,2027):
                boundary=pd.Timestamp(year,1,1)
                train=g[g.end.lt(boundary)]
                test=g[g.entry.dt.year.eq(year)]
                # Stop on the training side strictly before the validation year.
                if train.signal.nunique()<24 or test.empty: continue
                baseline=smf.wls(f"relative~{controls}",train,
                                 weights=1/train.groupby("signal").signal.transform("size")).fit()
                if not set(test.category)<=set(train.category): continue
                model=smf.wls(f"relative~{controls}+commodity",train,
                              weights=1/train.groupby("signal").signal.transform("size")).fit()
                predictions.append(test.assign(sample=sample,baseline=baseline.predict(test),
                                               augmented=model.predict(test),train_last=train.end.max()))
    s=pd.DataFrame(summaries)
    s.to_csv(OUT/"同期与领先关系.csv",index=False,encoding="utf-8-sig")
    pred=pd.concat(predictions,ignore_index=True)
    pred.to_csv(OUT/"按年扩展预测.csv",index=False,encoding="utf-8-sig")
    rows=[]
    for (scope,h,sample),g in pred.groupby(["scope","h","sample"]):
        for period,q in [("全部",g),("剔除2022年2月",g[g.entry.ne("2022-02-07")]),
                         ("2020—2022",g[g.entry.dt.year.le(2022)]),("2023以来",g[g.entry.dt.year.ge(2023)])]:
            errors=q[["baseline","augmented"]].sub(q.relative,axis=0).abs().groupby(q.signal).mean()
            rows.append(dict(scope=scope,h=h,sample=sample,period=period,months=len(errors),
                             baseline_mae=100*errors.baseline.mean(),augmented_mae=100*errors.augmented.mean(),
                             delta_mae=100*(errors.augmented-errors.baseline).mean(),
                             improved=int(errors.augmented.lt(errors.baseline).sum())))
    output=pd.DataFrame(rows)
    output.to_csv(OUT/"预测误差对照.csv",index=False,encoding="utf-8-sig")
    print(s[s.scope.eq("全目录分类纠正版")].round(3).to_string(index=False))
    print(output[output.scope.eq("全目录分类纠正版")].round(3).to_string(index=False))


if __name__=="__main__":
    main()
