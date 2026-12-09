"""Exposure-preserving gross monthly randomization; mechanism diagnostic, not executable account results."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from research_risk_budget_broad_validation import OUT,STORE,END,JOINT,SEP,ROBUST

def main():
    base=pd.read_parquet(OUT/'base_targets.parquet');a=pd.read_csv(OUT/'risk_estimates.csv',parse_dates=['entry','signal']);cs=sorted(base.code.unique());px=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet',columns=['date','ts_code','adj_close']) for c in cs]).pivot(index='date',columns='ts_code',values='adj_close')
    labels=[]
    for pool,g in base.groupby('pool'):
        months=list(g.groupby('entry'))
        for i,(entry,z) in enumerate(months):
            stop=months[i+1][0] if i+1<len(months) else END
            for name,end in [('历史截至2025',pd.Timestamp('2025-12-31')),('共同2022至2025',pd.Timestamp('2025-12-31'))]:
                if entry>end or (name.startswith('共同') and entry<pd.Timestamp('2022-01-01')):continue
                endmark=min(stop,end);active=z[z.weight.gt(0)]
                r=0. if active.empty else float(sum(row.weight*(px.at[endmark,row.code]/px.at[entry,row.code]-1) for row in active.itertuples()))
                assert np.isfinite(r)
                labels.append(dict(pool=pool,sample=name,entry=entry,mark_end=endmark,base_gross_return=r))
    labels=pd.DataFrame(labels);labels.to_csv(OUT/'monthly_fractional_labels.csv',index=False);rng=np.random.default_rng(20261127);rows=[];trials=1999
    def metrics(c,r):
        nav=np.cumprod(1+c*r,axis=-1);initial=np.ones((*nav.shape[:-1],1));withinitial=np.concatenate([initial,nav],axis=-1);dd=withinitial/np.maximum.accumulate(withinitial,axis=-1)-1;return nav[...,-1]-1,dd.min(axis=-1)
    for (pool,sample),g in labels.groupby(['pool','sample']):
        for model in [JOINT,SEP,ROBUST]:
            q=g.merge(a[a.pool.eq(pool)&a.rule.eq(model)][['entry','asset','exposure']],on='entry',validate='one_to_one').sort_values('entry');c=q.exposure.to_numpy();r=q.base_gross_return.to_numpy();observed,draw=metrics(c,r)
            for mode in ['同资产类随机置换','同资产类循环移位']:
                shuffled=np.repeat(c[None,:],trials,axis=0)
                for asset in ['行业ETF','黄金']:
                    where=np.flatnonzero(q.asset.eq(asset));v=c[where]
                    if not len(v):continue
                    if mode.startswith('同资产类随机'):
                        for j in range(trials):shuffled[j,where]=rng.permutation(v)
                    else:
                        shifts=rng.integers(0,len(v),trials)
                        for j,k in enumerate(shifts):shuffled[j,where]=np.roll(v,k)
                    assert np.allclose(shuffled[:,where].mean(axis=1),v.mean())
                rr,dd=metrics(shuffled,r);rows.append(dict(pool=pool,sample=sample,rule=model,diagnostic=mode,months=len(q),trials=trials,observed_fractional_gross_return=float(observed),random_median_gross_return=float(np.median(rr)),return_percentile=float((np.sum(rr<observed)+.5*np.sum(np.isclose(rr,observed)))/trials),observed_monthly_drawdown=float(draw),random_median_monthly_drawdown=float(np.median(dd)),drawdown_percentile=float((np.sum(dd<draw)+.5*np.sum(np.isclose(dd,draw)))/trials)))
    pd.DataFrame(rows).to_csv(OUT/'exposure_preserving_randomization.csv',index=False)
    (OUT/'randomization_protocol.json').write_text(json.dumps(dict(seed=20261127,trials=trials,scope='Oldhistory only;assetclass-specific budget multisets preserved,randomorder andcircularshift;cashmonths unchanged',interpretation='Fractional adjustedclose monthlyreturn diagnostic;no fees/lot/dividendpaytiming;not cashaccount backtest;conditional ranks not causal significance;rules explored on same history;overlapping histories not independent'),indent=2),encoding='utf-8');print('RISK_TIMING_DIAGNOSTIC_READY',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
