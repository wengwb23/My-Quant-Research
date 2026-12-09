"""Reconstruct heat and separate turnover levels, growth, and calendar-order references."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from a_share_store import AShareStore
OUT=ROOT/'research/results/research_heat_memory_mechanism_results'
N_NULL=100

def main():
    OUT.mkdir(exist_ok=True)
    (OUT/'protocol.json').write_text(json.dumps(dict(universe='Same1870catalogscreen,354ETF/112textgroups/20industry; raw stock rebuild on same sector-signal keys,10plus20 cohort.',
        measures='H=median(log(currentweekmean/prior20mean)); L=median(log(currentweekmean)); G=median(log(currentweekmean/priorcalendarweekmean)), same current stocks, priorweek >=4sessions and complete. Centre H,L,G by own sector past52calendarweek mean with >=26observations, all data strictly past.',
        null='100 synchronized within-calendar-quarter daily turnover row permutations, independently per year loaded warmup+year. Recompute rolling20 baseline and weeknumerator, keep actual stock cohorts fixed. Preserves daily crossstock comovement and stock distributions withinquarters; breaks daily order but retains slow regime shifts and shared rolling measurement. Uses future rows only for synthetic diagnostic, not prediction. Missing data not filled; null coverage audited. Not a causal attribution or exact randomization pvalue.',
        inference='Exact adjacent weeks and identical complete H,L,G,Hc,Lc,Gc commonsectorpanel. Sixcalendar-month bootstrap5000; yearly and leave-one-sector. Null100 merely reference, no global multiple correction. No account/livechanges.'),indent=2))
    p=pd.read_parquet(ROOT/'research/results/research_coordinate_market_reference_results/absolute_relative_panel.parquet')
    needed=p[['signal','period','sector','H']].drop_duplicates();assert not needed.duplicated(['signal','sector']).any()
    mem=pd.read_parquet(ROOT/'data/industry/membership_history.parquet');mem['start']=pd.to_datetime(mem.in_date);mem['finish']=pd.to_datetime(mem.out_date)
    store=AShareStore();rng=np.random.default_rng(2026111906);features=[];nullrows=[];audit=[]
    for year,u in needed.groupby(needed.signal.dt.year):
        end=min(pd.Timestamp(f'{year}-12-31'),pd.Timestamp('2026-11-13'))
        d=store.bars(start=f'{year-1}-10-01',end=str(end.date()),columns=['ts_code','date','close','pre_close','up_limit','down_limit','turnover_rate'])
        def wide(col):return d.pivot(index='date',columns='ts_code',values=col).sort_index()
        cl=wide('close');pr=wide('pre_close');up=wide('up_limit');dn=wide('down_limit');turn=wide('turnover_rate');calendar=cl.index;cohorts=[]
        values=turn.to_numpy();colid={code:j for j,code in enumerate(turn.columns)}
        for signal,g in u.groupby('signal'):
            period=g.period.iloc[0];week=np.flatnonzero((calendar>=pd.Period(period,'W-FRI').start_time)&(calendar<=signal));a=week[0];b=week[-1]+1
            lastperiod=pd.Period(period,'W-FRI')-1;prev=np.flatnonzero((calendar>=lastperiod.start_time)&(calendar<=lastperiod.end_time))
            ratio=up.loc[signal]/pr.loc[signal]-1;tol=.005/pr.loc[signal]+.0001;band=((ratio-.1).abs()<=tol)|((ratio-.2).abs()<=tol);validband=band&up.loc[signal].gt(dn.loc[signal])&dn.loc[signal].gt(0)&pr.loc[signal].gt(0)
            m=mem[mem.start.lt(signal)&(mem.finish.isna()|mem.finish.gt(signal))];amb=m.groupby('ts_code').l1_code.nunique();m=m[~m.ts_code.isin(amb[amb>1].index)].drop_duplicates('ts_code');by=m.groupby('l1_code').ts_code.apply(list)
            for q in g.itertuples():
                codes=pd.Index(by[q.sector]).intersection(turn.columns);cc=codes[validband.reindex(codes).fillna(False)];known=cl.iloc[week][cc].notna().all()&up.iloc[week][cc].gt(dn.iloc[week][cc]).all()&dn.iloc[week][cc].gt(0).all();hit=((cl.iloc[week][cc]*100).round()==(up.iloc[week][cc]*100).round()).any();cc=cc[known&~hit]
                daily=cl.iloc[week][cc]/pr.iloc[week][cc]-1;prior=turn.iloc[a-20:a][cc];base=prior.mean().where(prior.notna().sum()>=15);cur=turn.iloc[week][cc];w=cur.mean().where(cur.notna().all());h=np.log(w/base).replace([np.inf,-np.inf],np.nan);valid=daily.notna().all()&h.notna();cc=cc[valid];h=h[cc];w=w[cc]
                assert len(cc)>=5 and np.isclose(h.median(),q.H,atol=1e-12)
                previous=turn.iloc[prev][cc] if len(prev)>=4 else pd.DataFrame(columns=cc)
                pv=previous.mean().where(previous.notna().all()) if len(prev) else pd.Series(np.nan,index=cc)
                growth=np.log((w/pv).astype(float)).replace([np.inf,-np.inf],np.nan);gg=growth.notna();G=growth[gg].median() if gg.sum()>=5 and gg.mean()>=.8 else np.nan
                features.append(dict(signal=signal,period=period,sector=q.sector,H=q.H,L=np.log(w).replace([np.inf,-np.inf],np.nan).median(),G=G,n=len(cc),G_n=int(gg.sum())))
                cohorts.append((signal,q.sector,a,b,np.array([colid[c] for c in cc])))
        quarters=calendar.to_period('Q');blocks=[np.flatnonzero(quarters==q) for q in quarters.unique()]
        for sim in range(N_NULL):
            permutation=np.arange(len(calendar))
            for block in blocks:permutation[block]=rng.permutation(block)
            v=values[permutation];finite=np.isfinite(v);sums=np.vstack([np.zeros((1,v.shape[1])),np.cumsum(np.where(finite,v,0),axis=0)]);counts=np.vstack([np.zeros((1,v.shape[1]),dtype=np.int32),np.cumsum(finite,axis=0,dtype=np.int32)])
            for signal,sector,a,b,cols in cohorts:
                w=(sums[b,cols]-sums[a,cols])/(b-a);den=counts[a,cols]-counts[a-20,cols];baseline=np.divide(sums[a,cols]-sums[a-20,cols],den,out=np.full(len(cols),np.nan),where=den>0)
                good=(counts[b,cols]-counts[a,cols]==b-a)&(den>=15)&(w>0)&(baseline>0)
                val=np.median(np.log(w[good]/baseline[good])) if good.sum()>=5 and good.mean()>=.8 else np.nan
                nullrows.append(dict(simulation=sim,signal=signal,sector=sector,H_null=val))
                audit.append(dict(year=year,simulation=sim,valid_fraction=good.mean()))
            if sim%25==0:print('YEAR',year,'NULL',sim,flush=True)
        print('YEAR',year,'DONE',flush=True)
    f=pd.DataFrame(features);f.to_parquet(OUT/'sector_features.parquet',index=False);pd.DataFrame(nullrows).to_parquet(OUT/'synthetic_heat.parquet',index=False)
    pd.DataFrame(audit).groupby(['year','simulation']).valid_fraction.agg(['mean','min']).to_csv(OUT/'null_coverage.csv')
    (OUT/'checks.json').write_text(json.dumps(dict(original_H_exactly_reconstructed=True,no_live_change=True,synthetic_permutations=N_NULL,sector_weeks=len(f)),indent=2))
    print('FEATURES',len(f),flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
