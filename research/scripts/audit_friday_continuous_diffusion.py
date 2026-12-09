"""Equal-style weighted Friday share diffusion and common-date ranking tests."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from audit_low_breadth_a_paths import RESULTS
from audit_friday_share_expanded_universe import ORIGINAL


OUT=RESULTS/"research_friday_continuous_diffusion_results"
POOLS=["七指数","十六指数"]
Y="tue_to_wed"
STYLES=["大盘及综合","中小盘","成长板"]


def metrics(a):
    values=a[POOLS+[Y]].to_numpy()
    pearson=np.corrcoef(values.T)[:2,2]
    spearman=np.corrcoef(rankdata(values,axis=0).T)[:2,2]
    return np.r_[pearson,spearman,pearson[1]-pearson[0],spearman[1]-spearman[0]]


def calendar_bootstrap(a):
    block=6
    calendar=pd.period_range(a.date.min(),a.date.max(),freq="M")
    groups=[np.flatnonzero(a.date.dt.to_period("M").eq(m)) for m in calendar]
    rng=np.random.default_rng(42)
    results=[]
    for _ in range(3000):
        first=rng.integers(0,len(calendar),size=int(np.ceil(len(calendar)/block)))
        months=((first[:,None]+np.arange(block))%len(calendar)).ravel()[:len(calendar)]
        selected=np.concatenate([groups[i] for i in months])
        if len(selected)>5: results.append(metrics(a.iloc[selected]))
    return np.nanquantile(results,[.025,.975],axis=0)


def main():
    expanded=RESULTS/"research_friday_share_expanded_universe_results"
    indexes=pd.read_csv(expanded/"逐指数一票.csv",parse_dates=["date"])
    indexes["up"]=indexes.net.gt(0)
    parts=[]
    for pool,z in [(POOLS[0],indexes[indexes.benchmark_id.isin(ORIGINAL)]),(POOLS[1],indexes)]:
        detail=z.groupby(["date","family"]).up.agg(["mean","count"]).unstack()
        rate=detail["mean"].reindex(columns=STYLES)
        count=detail["count"].reindex(columns=STYLES).add_suffix("_指数数")
        result=rate.join(count)
        result["扩散度"]=rate.mean(axis=1,skipna=False)
        result["指数数"]=count.sum(axis=1)
        result["pool"]=pool
        parts.append(result.reset_index())
    features=pd.concat(parts,ignore_index=True)
    base=pd.read_csv(RESULTS/"research_friday_share_amount_vs_breadth_results/共同日期扩散及金额.csv",
                     parse_dates=["date"])
    diag=features.merge(base[["date",Y,"weighted_up"]],on="date",validate="many_to_one")
    wide=diag.pivot(index="date",columns="pool",values="扩散度").dropna().reset_index()
    common=base.merge(wide,on="date",validate="one_to_one").sort_values("date")
    assert common[POOLS].ge(0).all().all() and common[POOLS].le(1).all().all()
    OUT.mkdir(exist_ok=True)
    diag.to_csv(OUT/"逐周三风格占比与覆盖.csv",index=False,encoding="utf-8-sig")
    common.to_csv(OUT/"七与十六指数共同周.csv",index=False,encoding="utf-8-sig")
    stats=[]; layers=[]
    for sample,z in [("全部共同周",common),("剔除2026年",common[common.year.lt(2026)]),
                     ("2020至2025",common[common.year.between(2020,2025)]),
                     ("净申购为正",common[common.weighted_up.eq(1)])]:
        actual=metrics(z)
        interval=calendar_bootstrap(z)
        for i,key in enumerate(["七指数IC","十六指数IC","七指数RankIC","十六指数RankIC","IC差","RankIC差"]):
            stats.append(dict(sample=sample,n=len(z),stat=key,value=actual[i],
                              lo=interval[0,i],hi=interval[1,i]))
        for pool in POOLS:
            ranks=z[pool].rank(method="average",pct=True)
            for name,values in [("固定等宽",z[pool]),("按平均秩三分组",ranks)]:
                b=pd.cut(values,[-1e-12,1/3,2/3,1],labels=["低","中","高"],include_lowest=True)
                by=z.assign(layer=b).groupby("layer",observed=False)
                for label,frame in by:
                    layers.append(dict(sample=sample,pool=pool,method=name,layer=label,n=len(frame),
                                       min_diffusion=frame[pool].min(),max_diffusion=frame[pool].max(),
                                       mean_return=frame[Y].mean(),median_return=frame[Y].median(),
                                       win=frame[Y].gt(0).mean()))
    s=pd.DataFrame(stats); l=pd.DataFrame(layers)
    s.to_csv(OUT/"IC与配对区间.csv",index=False,encoding="utf-8-sig")
    l.to_csv(OUT/"分层收益.csv",index=False,encoding="utf-8-sig")
    print(s.round(3).to_string(index=False))
    print(l[l["sample"].eq("全部共同周")].round(3).to_string(index=False))
    print("signals",common[POOLS].corr(method="spearman").iloc[0,1],
          common.date.min(),common.date.max(),len(base)-len(common))


if __name__=="__main__":
    main()
