"""Frozen descriptive H/D transition study. No new trading or future-labelled selection."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2];SOURCE=ROOT/'research/results/research_A_component_accounts_results';OUT=ROOT/'research/results/research_A_disagreement_results';STORE=ROOT/'data/etf_full_history_2010';HORIZONS=[1,5,10,20,40]

def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(end='2026-11-13 frozen common cutoff',no_live_change=True,no_new_OOS=True,new_account_backtests=False,horizons=HORIZONS,primary_sample='Same signal dates with40actual future trading sessions inside frozen calendar; never filter by outcome sign',primary_transition='current H versus pool median; previous D frozen at its own t-20 model versus median of same current eligible peer set; current D versus current median',controls=['Prior D re-estimated with current model, matching original A','Absolute model-score zero signs for H and D'],not_assumed='H-high is relative not fundamental quality; D rising is not raw price up; neither is future trend known',measurement='Adjusted close diagnostic; no new cash portfolio, no fee-less tradable performance claims',path_gaps='Never execute on a filled quote; descriptive paths carry previous adjusted quote only with flags, endpoint outcomes require real quotes. Fully quoted path subset reported separately.',selection_data_hash=hashlib.sha256((SOURCE/'component_features.parquet').read_bytes()).hexdigest(),inference='Monthly equal-weight industry cell diagnostics; overlapping40day horizons not independent; joint6month block intervals exploratory and not selection-adjusted')
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    f=pd.read_parquet(SOURCE/'component_features.parquet').copy();f['D_old_frozen']=f.prior_frozen_A-f.H_pre
    cs=sorted(set(f.code)|{'510300.SH','510500.SH'});raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet',columns=['date','ts_code','adj_close']) for c in cs],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
    cal=pd.read_parquet(STORE/'trade_calendar.parquet');days=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open.astype(int).eq(1),'cal_date'])).sort_values();days=days[(days>='2010-01-01')&(days<='2026-11-13')];px=raw.pivot(index='date',columns='ts_code',values='adj_close').reindex(days)
    outcomes=[];exclusions=[];daily=[]
    for row in f[f.pool.eq('动态全行业')].itertuples():
        i=days.get_loc(row.entry);available=len(days)-1-i
        if available<40:exclusions.append(dict(entry=row.entry,code=row.code,reason='calendar_horizon40_not_mature',available_sessions=available));continue
        dates=days[i:i+41];p=px.loc[dates,row.code];assert pd.notna(p.iloc[0]) and p.iloc[0]>0
        missing=p.isna();marks=p.ffill();market=px.loc[dates,'510300.SH']/px.at[row.entry,'510300.SH']-1;style=px.loc[dates,'510500.SH']/px.at[row.entry,'510500.SH']-1-market;R=marks/marks.iloc[0]-1;U=R-row.beta_market*market-row.beta_size*style
        rec=dict(entry=row.entry,code=row.code,path_missing_days=int(missing.sum()),raw_price_rise20=bool(R.iloc[20]>0) if not missing.iloc[20] else None)
        for h in HORIZONS:
            ok=not missing.iloc[h];rec[f'quoted_{h}']=ok;rec[f'R_{h}']=float(R.iloc[h]) if ok else np.nan;rec[f'U_{h}']=float(U.iloc[h]) if ok else np.nan;rec[f'V_{h}']=float(U.iloc[h]-h/20*row.H) if ok else np.nan
        rec['late5to20']=rec['U_20']-rec['U_5'];rec['late20to40']=rec['U_40']-rec['U_20']
        valid=np.isfinite([rec['U_5'],rec['U_20']]).all();rec['two_positive_segments']=float(rec['U_5']>0 and rec['late5to20']>0) if valid else np.nan;rec['positive5_then_giveback']=float(rec['U_5']>0 and rec['late5to20']<0) if valid else np.nan;rec['positive5_then_negative20']=float(rec['U_5']>0 and rec['U_20']<0) if valid else np.nan;rec['positive_residual20']=float(rec['U_20']>0) if valid else np.nan
        rec['minimum_residual20']=float(U.iloc[:21].min());rec['maximum_residual20']=float(U.iloc[:21].max());outcomes.append(rec)
        for h,date in enumerate(dates):daily.append(dict(entry=row.entry,code=row.code,date=date,h=h,R=float(R.iloc[h]),U=float(U.iloc[h]),quoted=not missing.iloc[h],any_missing_in40=bool(missing.any())))
    y=pd.DataFrame(outcomes);y.to_parquet(OUT/'fixed_horizon_outcomes.parquet',index=False);pd.DataFrame(exclusions).to_csv(OUT/'calendar_exclusions.csv',index=False);pd.DataFrame(daily).to_parquet(OUT/'fixed_horizon_paths.parquet',index=False)
    f=f.merge(y,on=['entry','code'],how='left',validate='many_to_one');labels=[];agreement=[]
    for (pool,entry),g in f.groupby(['pool','entry']):
        current_high=g.D.gt(g.D.median());old_frozen=g.D_old_frozen.gt(g.D_old_frozen.median());old_reestimated=g.priorD.gt(g.priorD.median())
        agreement.append(dict(pool=pool,entry=entry,industries=len(g),prior_classification_changes=int((old_frozen!=old_reestimated).sum()),old_frozen_old_reestimated_rank_corr=g.D_old_frozen.rank().corr(g.priorD.rank()),current_change_numeric_disagreement=int(((current_high&~old_frozen)&g.D.le(g.D_old_frozen)).sum()),horizon40_mature=entry in set(y.entry)))
        for convention in ['相对分位_旧模型冻结','相对分位_当前模型重估','零值符号_旧模型冻结','零值符号_当前模型重估']:
            relative=convention.startswith('相对');old=g.D_old_frozen if convention.endswith('旧模型冻结') else g.priorD
            hh=g.H.gt(g.H.median() if relative else 0);dd=g.D.gt(g.D.median() if relative else 0);pp=old.gt(old.median() if relative else 0)
            z=g.copy();z['convention']=convention;z['H_group']=np.where(hh,'H高','H低');z['D_transition']=np.select([pp&dd,~pp&dd,pp&~dd],['持续较高','由低转高','由高转低'],default='持续较低');z['state']=np.where(z.breadth.ge(.7),'高广度','低广度');z['past_market_state']=np.where(z.past_market.gt(0),'此前市场上涨','此前市场未涨');z['D_numeric_change']=g.D-old;labels.append(z)
    long=pd.concat(labels,ignore_index=True);long.to_parquet(OUT/'labelled_observations.parquet',index=False);pd.DataFrame(agreement).to_csv(OUT/'transition_definition_agreement.csv',index=False)
    # Every mature observation appears exactly once in each predefined convention.
    assert not long.duplicated(['pool','entry','code','convention']).any()
    cv=f.groupby(['pool','entry']).agg(ETF=('code','nunique'),indexes=('canonical_index','nunique'),industries=('category','nunique'),horizon40_mature=('quoted_40',lambda a:a.notna().all())).reset_index();cv.to_csv(OUT/'monthly_coverage.csv',index=False)
    cols=[f'{v}_{h}' for h in HORIZONS for v in ['R','U','V']]+['late5to20','late20to40','two_positive_segments','positive5_then_giveback','positive5_then_negative20','positive_residual20','minimum_residual20','maximum_residual20']
    monthly=[]
    for (pool,convention,entry,state,hgroup,transition),g in long[long.quoted_40.notna()].groupby(['pool','convention','entry','state','H_group','D_transition']):
        r=dict(pool=pool,convention=convention,entry=entry,state=state,H_group=hgroup,D_transition=transition,industry_observations=len(g),clean_paths=int(g.path_missing_days.eq(0).sum()),known20=int(g.U_20.notna().sum()),known40=int(g.U_40.notna().sum()),past_market_state=g.past_market_state.iloc[0],numeric_change_mean=g.D_numeric_change.mean(),mean_beta_market=g.beta_market.mean(),mean_beta_size=g.beta_size.mean(),mean_vol20=g.vol20.mean(),mean_H=g.H.mean(),mean_D=g.D.mean())
        for c in cols:r[c]=g[c].mean()
        for h in [5,20,40]:r[f'U_{h}_clean']=g.loc[g.path_missing_days.eq(0),f'U_{h}'].mean()
        monthly.append(r)
    pd.DataFrame(monthly).to_csv(OUT/'monthly_transition_outcomes.csv',index=False)
    print('MATURE_ETF_TIMES',len(y),'ETF',y.code.nunique(),'SIGNALS',y.entry.nunique(),'CALENDAR_EXCLUDED',len(exclusions),'DAILY_QUOTE_GAPS',int(y.path_missing_days.sum()))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
