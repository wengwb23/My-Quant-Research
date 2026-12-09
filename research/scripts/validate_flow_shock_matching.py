"""Matched shock diagnostics and volume's incremental contribution."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from diagnose_etf_flow_signatures import OUT, STORE, BENCH


def main():
    events=pd.read_csv(OUT/'events.csv',parse_dates=['date'])
    price=pd.read_parquet(STORE/f'daily/{BENCH}.parquet').set_index('date').sort_index()
    daily=price.adj_close.pct_change(fill_method=None)
    events['up_days']=daily.gt(0).rolling(5).sum().shift().reindex(events.date).to_numpy()
    events['up5']=price.adj_close.shift(1).div(price.adj_close.shift(6)).sub(1).reindex(events.date).to_numpy()
    events['price_only']=events.up_days.ge(3)
    results=[]
    for rule in ['prep','price_only','volume_increment']:
        sample=events.dropna(subset=['future5','up5'])
        if rule=='volume_increment':
            sample=sample[sample.price_only]
        flag='prep' if rule=='volume_increment' else rule
        for era,g in [('全部',sample),('去掉2020',sample[sample.year.ne(2020)]),
                      ('此前弱市',sample[sample.prior_weak])]:
            for limit in [1.,.5]:
                a=g[g[flag]];b=g[~g[flag]]
                if a.empty or b.empty:continue
                dz=np.abs(a.z_shock.to_numpy()[:,None]-b.z_shock.to_numpy())
                trend=np.abs(a.market_prior20.to_numpy()[:,None]-b.market_prior20.to_numpy())
                fast=np.abs(a.up5.to_numpy()[:,None]-b.up5.to_numpy())
                same_days=a.up_days.to_numpy()[:,None]==b.up_days.to_numpy()
                valid=(dz<=limit)&(trend<=.05*limit)&(fast<=.03*limit)
                if rule=='volume_increment':valid&=same_days
                ai,bi=linear_sum_assignment(np.where(valid,dz+trend/.05+fast/.03,1e6))
                for i,j in zip(ai,bi):
                    if not valid[i,j]:continue
                    x,y=a.iloc[i],b.iloc[j]
                    results.append(dict(rule=rule,era=era,caliper=limit,treated=x.date,control=y.date,
                                        shock_gap=dz[i,j],prior20_gap=trend[i,j],prior5_gap=fast[i,j],
                                        **{f'diff{h}':x[f'future{h}']-y[f'future{h}'] for h in [1,5,10]}))
    match=pd.DataFrame(results)
    match.to_csv(OUT/'matched_shock_events.csv',index=False)
    s=match.groupby(['rule','era','caliper']).agg(pairs=('diff5','size'),
        mean5=('diff5','mean'),median5=('diff5','median'),positive5=('diff5',lambda x:int(x.gt(0).sum())),
        mean1=('diff1','mean'),mean10=('diff10','mean')).reset_index()
    s.to_csv(OUT/'matched_shock_summary.csv',index=False)
    print(s.to_string(index=False))


if __name__=='__main__':
    main()
