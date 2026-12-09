"""Observable buying-pressure signatures in archived ETF history."""
import numpy as np
import pandas as pd
from research_fast_slow_A import ROOT, STORE, EXT, END

OUT=ROOT/'research/results/diagnose_etf_flow_signatures_results'
BENCH='510300.SH'


def main():
    OUT.mkdir(exist_ok=True)
    reps=pd.read_parquet(EXT/'industry_representatives.parquet')
    reps=reps[reps.scope.eq('原720重建遗留版')&reps.entry.ge('2020-01-01')]
    market=pd.read_parquet(STORE/f'daily/{BENCH}.parquet').set_index('date').sort_index().loc[:END]
    days=market.index
    r=market.adj_close.pct_change(fill_method=None)
    amount=market.amount
    z=r/r.rolling(60).std().shift()
    surge=z.ge(2)
    relative_amount=amount/amount.rolling(20).mean().shift()
    up_active=(r.gt(0)&relative_amount.gt(1)).rolling(5).sum().shift()
    clv=(market.close-market.low)/(market.high-market.low).replace(0,np.nan)
    raw={c:pd.read_parquet(STORE/f'daily/{c}.parquet').set_index('date').adj_close.reindex(days)
         for c in reps.code.unique()}
    ret=pd.DataFrame(raw).pct_change(fill_method=None)
    rows=[]
    months=sorted(reps.entry.unique())
    for month,stop in zip(months,months[1:]+[END+pd.Timedelta(days=1)]):
        members=reps.loc[reps.entry.eq(month),'code'].tolist()
        for day in days[(days>=month)&(days<stop)&surge.to_numpy()]:
            i=days.get_loc(day)
            daily=ret.loc[day,members].dropna()
            if daily.empty or not np.isfinite([relative_amount.at[day],up_active.at[day],clv.at[day]]).all():continue
            breadth=daily.gt(0).mean()
            record=dict(date=day,year=day.year,month=month,eligible=len(members),valid=len(daily),
                        r_shock=r.at[day],z_shock=z.at[day],market_prior20=market.adj_close.iloc[i-1]/market.adj_close.iloc[i-21]-1,
                        pre_active_days=up_active.at[day],amount_ratio=relative_amount.at[day],
                        close_location=clv.at[day],breadth=breadth,industry_median=daily.median(),
                        prep=up_active.at[day]>=3,narrow=breadth<2/3,
                        fade=(relative_amount.at[day]>1 and clv.at[day]<=.5),
                        prior_weak=market.adj_close.iloc[i-1]<market.adj_close.iloc[i-21])
            for h in [1,5,10]:
                record[f'future{h}']=market.adj_close.iloc[i+1+h]/market.adj_close.iloc[i+1]-1 if i+1+h<len(days) else np.nan
            rows.append(record)
    e=pd.DataFrame(rows)
    e.to_csv(OUT/'events.csv',index=False)
    records=[]
    for scope,g in [('全部',e),('此前宽基走弱',e[e.prior_weak]),('历史至2025',e[e.year.le(2025)]),('2026',e[e.year.eq(2026)])]:
        for feature in ['prep','narrow','fade']:
            for flag,h in g.groupby(feature):
                rec=dict(scope=scope,feature=feature,flag=flag,events=len(h))
                for n in [1,5,10]:
                    w=h[f'future{n}'].dropna()
                    rec.update({f'n{n}':len(w),f'mean{n}':w.mean(),f'median{n}':w.median()})
                records.append(rec)
    pd.DataFrame(records).to_csv(OUT/'summary.csv',index=False)
    print(f'{len(e)} surge days, {reps.code.nunique()} archive ETFs, {reps.category.nunique()} industries; {e.valid.min()}–{e.valid.max()} valid per event')


if __name__=='__main__':
    main()
