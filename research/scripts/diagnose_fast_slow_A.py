"""Time-paired descriptive component evidence, not executable portfolio returns."""
import json,sys
import numpy as np
import pandas as pd
from research_fast_slow_A import OUT,END,PREV,BASE,FULL,ROOT,STORE

def main():
    f=pd.read_parquet(OUT/'weekly_components.parquet')
    calendar_weeks=pd.DatetimeIndex(sorted(f.signal.unique()))
    prefix='selected_' if '--selected' in sys.argv else ''
    if prefix:
        t=pd.read_parquet(PREV/'targets.parquet')
        t=t[t.pool.eq(FULL)&t.rule.eq(BASE)&t.weight.gt(0)]
        eligible=t.groupby('entry').code.nunique();t=t[t.entry.isin(eligible[eligible.eq(5)].index)]
        membership=pd.MultiIndex.from_frame(t[['entry','code']])
        f=f[pd.MultiIndex.from_frame(f[['month_entry','code']]).isin(membership)].copy()
    f['period']=np.where(f.signal.dt.year.le(2025),'旧历史至2025','2026')
    f['regime']=np.where(f.breadth.ge(.7),'高广度','低广度')
    summaries=[]
    periods=[('完整历史',pd.Timestamp('2018-06-01'),END),('历史截至2025',pd.Timestamp('2018-06-01'),pd.Timestamp('2025-12-31')),('共同2020至2025',pd.Timestamp('2020-01-01'),pd.Timestamp('2025-12-31')),('2026年内',pd.Timestamp('2026-01-01'),END),('2026六月起',pd.Timestamp('2026-06-01'),END)]
    for label,start,stop in periods:
        z=f[f.signal.between(start,stop)&f.known]
        for phase,h in [('全部',z),('低广度',z[z.regime.eq('低广度')]),('高广度',z[z.regime.eq('高广度')])]:
            for state,g in h.groupby('state'):
                rec=dict(period=label,regime=phase,state=state,events=len(g),weeks=g.signal.nunique(),etfs=g.code.nunique())
                for horizon in [5,20]:
                    y=g[f'future{horizon}'];x=g[f'excess{horizon}']
                    daily=g.groupby('signal')[[f'future{horizon}',f'excess{horizon}']].mean()
                    rec.update({f'valid{horizon}':int(y.notna().sum()),f'mean{horizon}':y.mean(),f'excess{horizon}':x.mean(),f'positive{horizon}':y.gt(0)[y.notna()].mean(),f'date_equal_mean{horizon}':daily[f'future{horizon}'].mean(),f'date_equal_excess{horizon}':daily[f'excess{horizon}'].mean()})
                summaries.append(rec)
    pd.DataFrame(summaries).to_csv(OUT/(prefix+'component_state_summary.csv'),index=False)
    allweeks=calendar_weeks;contrasts=[]
    for slowname,positive in [('慢强',True),('慢弱',False)]:
        z=f[f.known&f.slow15.gt(0).eq(positive)].copy();z['fastpositive']=z.fast5.gt(0)
        for horizon in [5,20]:
            for phase in ['全部','低广度','高广度']:
                h=z if phase=='全部' else z[z.regime.eq(phase)]
                means=h.groupby(['signal','fastpositive'])[f'excess{horizon}'].mean().unstack().reindex(columns=[False,True])
                a=(means[True]-means[False]).reindex(allweeks)
                for d,v in a.items():contrasts.append(dict(signal=d,slow=slowname,regime=phase,horizon=horizon,spread=v))
    c=pd.DataFrame(contrasts);c.to_csv(OUT/(prefix+'within_week_spreads.csv'),index=False)
    rng=np.random.default_rng(20261127);rows=[]
    for (slow,phase,horizon),g in c.groupby(['slow','regime','horizon']):
        g=g.set_index('signal').sort_index()
        for label,start,stop in periods:
            x=g.loc[start:stop,'spread'].to_numpy();valid=int(np.isfinite(x).sum())
            for length in [4,13]:
                rec=dict(period=label,slow=slow,regime=phase,horizon=horizon,block_weeks=length,calendar_weeks=len(x),paired_valid_weeks=valid,spread=np.nanmean(x) if valid else np.nan,status='complete' if valid>=12 else 'too_few_paired_weeks')
                if valid>=12:
                    starts=rng.integers(0,len(x),size=(1999,int(np.ceil(len(x)/length))))
                    ids=(starts[:,:,None]+np.arange(length)[None,None,:])%len(x);ids=ids.reshape(1999,-1)[:,:len(x)]
                    sample=x[ids];counts=np.isfinite(sample).sum(axis=1)
                    values=np.divide(np.nansum(sample,axis=1),counts,out=np.full(1999,np.nan),where=counts>0);values=values[np.isfinite(values)]
                    rec['valid_bootstrap_draws']=len(values)
                    rec['lower'],rec['upper']=np.quantile(values,[.025,.975])
                rows.append(rec)
    pd.DataFrame(rows).to_csv(OUT/(prefix+'paired_block_intervals.csv'),index=False)
    cov=f.groupby('month_entry').agg(representatives=('code','nunique'),index_keys=('index_key','nunique'),industries=('category','nunique'),checkpoints=('signal','nunique'),known_events=('known','sum'),events=('known','size')).reset_index()
    cov.to_csv(OUT/(prefix+'monthly_component_coverage.csv'),index=False)
    stats=dict(etfs=int(f.code.nunique()),index_keys=int(f.index_key.nunique()),industries=int(f.category.nunique()),weeks=int(f.signal.nunique()),events=len(f),unknown_components=int((~f.known).sum()),signal_first=str(f.signal.min().date()),signal_last=str(f.signal.max().date()),forward5_missing=int(f.future5.isna().sum()),forward20_missing=int(f.future20.isna().sum()),bootstrap_replicates=1999,blocks=[4,13],pure_diagnostics_not_accounts=True,no_newOOS=True)
    stats['scope']='monthly A stock shortlist only' if prefix else 'all available industry representatives'
    stats['calendar_weeks']=len(calendar_weeks)
    if not prefix:
        days=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet').index
        unknown=[]
        for c,g in f[~f.known].groupby('code'):
            raw=pd.read_parquet(STORE/f'daily/{c}.parquet').set_index('date');price=raw.adj_close.reindex(days)
            for row in g.itertuples():
                i=days.get_loc(row.signal);w=price.iloc[i-20:i+1];bad=w.index[w.isna()]
                unknown.append(dict(code=c,signal=row.signal,missing_price_dates=','.join(str(d.date()) for d in bad),missing_count=len(bad),reason='Stored quote absent near known split; suspension not independently verified; no fabricated return'))
        pd.DataFrame(unknown).to_csv(OUT/'unknown_component_audit.csv',index=False)
    (OUT/(prefix+'component_coverage.json')).write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    print('FASTSLOW_DIAGNOSTICS_READY',flush=True)

if __name__=='__main__':main()
