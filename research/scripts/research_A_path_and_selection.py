"""Frozen A mechanism diagnostics: intercept, shocks, compounding, beta restatement and paths.

No new trading rule, no changed live holdings. Diagnostics are NOT cash-account returns.
"""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2];SOURCE=ROOT/'research/results/research_A_economic_mechanism_results';OUT=ROOT/'research/results/research_A_path_selection_results';STORE=ROOT/'data/etf_full_history_2010'

def fit(design,returns,i):
    X=design[i-251:i+1];y=returns[i-251:i+1];ok=np.isfinite(X).all(axis=1)&np.isfinite(y)
    if len(y)!=252 or ok.sum()<200 or ok[-60:].sum()<50:return np.full(3,np.nan)
    return (np.linalg.lstsq(X[ok],y[ok],rcond=None)[0]+np.linalg.lstsq(X[-60:][ok[-60:]],y[-60:][ok[-60:]],rcond=None)[0])/2

def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(end='2026-11-13 frozen common cutoff',main_sample='all previously eligible dynamic sector representatives, not a chosen successful subset',cohort='same ex-ante 2020initial11category control',new_account_backtests=False,new_signals_traded=False,no_live_change=True,no_new_OOS=True,hypotheses=['Does A contain fitted intercept, recent surprises, and compounding?','Does re-estimating beta restate previous-window strength?','Which sector/date replacement decisions explain A minus raw momentum?','Do pre-entry and later paths reveal jump concentration rather than smooth continuation?'],future_day_deletion='ex post fragility diagnostic only; no tradable filter, no re-ranking',inputs={s:hashlib.sha256((SOURCE/s).read_bytes()).hexdigest() for s in ['monthly_features.parquet','gross_sleeve_decomposition.csv','matched_budget_targets.parquet']})
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    allf=pd.read_parquet(SOURCE/'monthly_features.parquet');base=allf[allf.pool.eq('动态全行业')].copy();codes=sorted(set(base.code)|{'510300.SH','510500.SH'})
    raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet',columns=['date','ts_code','adj_close']) for c in codes],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
    cal=pd.read_parquet(STORE/'trade_calendar.parquet');days=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open.astype(int).eq(1),'cal_date'])).sort_values();days=days[(days>='2010-01-01')&(days<='2026-11-13')]
    px=raw.pivot(index='date',columns='ts_code',values='adj_close').reindex(days);ret=px.pct_change(fill_method=None);market=ret['510300.SH'];spread=ret['510500.SH']-market;design=np.column_stack([np.ones(len(days)),market,spread]);rows=[]
    with threadpool_limits(limits=1):
        for row in base.itertuples():
            i=days.get_loc(row.signal);y=ret[row.code].to_numpy();coef=fit(design,y,i);previous=fit(design,y,i-20);assert np.allclose(coef[1:],[row.beta_market,row.beta_size],atol=1e-10)
            r=y[i-19:i+1];m=market.iloc[i-19:i+1].to_numpy();s=spread.iloc[i-19:i+1].to_numpy();valid=np.isfinite(np.r_[r,m,s]).all()
            e=r-coef[1]*m-coef[2]*s;eps=e-coef[0];pos=np.maximum(e,0);totalpos=pos.sum();e_abs=np.abs(e).sum()
            R=px.at[row.signal,row.code]/px.iloc[i-20][row.code]-1;M=px.at[row.signal,'510300.SH']/px.iloc[i-20]['510300.SH']-1;S=px.at[row.signal,'510500.SH']/px.iloc[i-20]['510500.SH']-1-M
            comp=(R-r.sum())-coef[1]*(M-m.sum())-coef[2]*(S-s.sum());alpha20=20*coef[0];surprise=eps.sum()
            if valid:assert np.isclose(row.A20,alpha20+surprise+comp,atol=1e-10)
            oldM=px.iloc[i-20]['510300.SH']/px.iloc[i-40]['510300.SH']-1;oldS=px.iloc[i-20]['510500.SH']/px.iloc[i-40]['510500.SH']-1-oldM
            priorR=px.iloc[i-20][row.code]/px.iloc[i-40][row.code]-1;frozen_old=priorR-previous[1]*oldM-previous[2]*oldS;restatement=row.priorA20-frozen_old
            if np.isfinite(previous).all():assert np.isclose(restatement,-(coef[1]-previous[1])*oldM-(coef[2]-previous[2])*oldS,atol=1e-10)
            rows.append(dict(entry=row.entry,signal=row.signal,code=row.code,history_complete20=valid,fitted_daily_intercept=coef[0],intercept20=alpha20 if valid else np.nan,recent_surprise20=surprise if valid else np.nan,compounding20=comp if valid else np.nan,daily_sum20=e.sum() if valid else np.nan,positive_day_fraction=float((e>0).mean()) if valid else np.nan,path_efficiency=float(e.sum()/e_abs) if valid and e_abs>0 else np.nan,largest_positive_day_share=float(pos.max()/totalpos) if valid and totalpos>0 else np.nan,top3_positive_day_share=float(np.sort(pos)[-3:].sum()/totalpos) if valid and totalpos>0 else np.nan,A_without_largest_positive_day=float(row.A20-max(e.max(),0)) if valid else np.nan,prior_frozen_A=frozen_old,prior_restatement=restatement,previous_beta_market=previous[1],previous_beta_size=previous[2]))
    decomposition=pd.DataFrame(rows);decomposition.to_parquet(OUT/'A_components.parquet',index=False);f=allf.merge(decomposition,on=['entry','signal','code'],validate='many_to_one');f['state']=np.where(f.breadth.ge(.7),'高广度','低广度')
    persist=[];correlations=[];ics=[]
    for (pool,entry),z in f.groupby(['pool','entry']):
        now=z.A20.gt(z.A20.median());old=z.priorA20.gt(z.priorA20.median());frozen=z.prior_frozen_A.gt(z.prior_frozen_A.median());assert z.prior_frozen_A.notna().all()
        persist.append(dict(pool=pool,entry=entry,breadth=z.breadth.iloc[0],n=len(z),original_persistent=int((now&old).sum()),frozen_persistent=int((now&frozen).sum()),changed_flags=int(((now&old)!=(now&frozen)).sum()),changed_old_half=int((old!=frozen).sum()),restatement_median_abs=float(z.prior_restatement.abs().median()),restatement_max_abs=float(z.prior_restatement.abs().max())))
        for component in ['intercept20','recent_surprise20','compounding20','daily_sum20','path_efficiency','largest_positive_day_share','prior_restatement']:
            correlations.append(dict(pool=pool,entry=entry,state=z.state.iloc[0],component=component,rank_corr_A=z.A20.rank().corr(z[component].rank())))
        if z.forward_complete.all():
            for factor in ['A20','intercept20','recent_surprise20','compounding20','path_efficiency','largest_positive_day_share','prior_restatement']:
                for outcome in ['forward_return','forward_residual']:ics.append(dict(pool=pool,entry=entry,state=z.state.iloc[0],factor=factor,outcome=outcome,IC=z[factor].rank().corr(z[outcome].rank()),n=z[[factor,outcome]].dropna().shape[0]))
    pd.DataFrame(persist).to_csv(OUT/'previous_window_restatement.csv',index=False);pd.DataFrame(correlations).to_csv(OUT/'A_component_rank_correlations.csv',index=False);pd.DataFrame(ics).to_csv(OUT/'component_forward_IC.csv',index=False);f.to_parquet(OUT/'features_with_components.parquet',index=False)
    # Same stock sleeve weights as the frozen mechanism experiment. Not actual rounded cash positions.
    selected=pd.read_csv(SOURCE/'gross_sleeve_decomposition.csv',parse_dates=['entry']);selected=selected[selected.rule.isin(['A持续排序','原始动量持续排序'])].merge(f[['pool','entry','code','signal','category','A20','beta_market','beta_size','state','intercept20','recent_surprise20','compounding20','positive_day_fraction','path_efficiency','largest_positive_day_share','top3_positive_day_share']],on=['pool','entry','code'],suffixes=('','_feature'),validate='many_to_one')
    selected.to_parquet(OUT/'selected_signal_components.parquet',index=False)
    paths=[];differences=[];turnover=[];quote_gaps=[];entries=sorted(pd.Timestamp(x) for x in base.entry.unique());nextentry=dict(zip(entries[:-1],entries[1:]));basis=f.set_index(['pool','entry','code'])
    for (pool,entry),g in selected[selected.complete].groupby(['pool','entry']):
        stop=nextentry[entry];dates=days[(days>=entry)&(days<=stop)];state=g.state.iloc[0];Sbudget=g.stock_budget.iloc[0];gapcount=0
        a=g[g.rule.eq('A持续排序')].set_index('code');b=g[g.rule.eq('原始动量持续排序')].set_index('code');union=sorted(set(a.index)|set(b.index));pa=[];pb=[]
        for c in union:
            z=basis.loc[(pool,entry,c)];wa=float(a.at[c,'stock_sleeve_weight']) if c in a.index else 0.;wb=float(b.at[c,'stock_sleeve_weight']) if c in b.index else 0.;dw=wa-wb
            price=px.loc[dates,c];assert price.iloc[[0,-1]].gt(0).all(),('Missing real endpoint quote',c,entry)
            missing=price.index[price.isna()];gapcount+=len(missing);quote_gaps.extend(dict(pool=pool,entry=entry,code=c,date=d) for d in missing);price=price.ffill();assert price.gt(0).all()
            R=price/price.iloc[0]-1;M=px.loc[dates,'510300.SH']/px.at[entry,'510300.SH']-1;Style=px.loc[dates,'510500.SH']/px.at[entry,'510500.SH']-1-M;U=R-z.beta_market*M-z.beta_size*Style
            kind='共同持仓权重差' if wa>0 and wb>0 else 'A新增行业' if wa>0 else 'A避开的动量行业'
            differences.append(dict(pool=pool,entry=entry,state=state,code=c,category=z.category,kind=kind,weight_A=wa,weight_raw=wb,delta_weight=dw,gross_difference=dw*R.iloc[-1],residual_difference=dw*U.iloc[-1],market_difference=dw*z.beta_market*M.iloc[-1],spread_difference=dw*z.beta_size*Style.iloc[-1],budgeted_gross_difference=Sbudget*dw*R.iloc[-1],stock_budget=Sbudget))
            pa.append((wa*R.to_numpy(),wa*U.to_numpy()));pb.append((wb*R.to_numpy(),wb*U.to_numpy()))
        assert np.isclose(sum(a.stock_sleeve_weight),1.)
        assert np.isclose(sum(b.stock_sleeve_weight),1.)
        for rule,seq in [('A持续排序',pa),('原始动量持续排序',pb)]:
            grosspath=sum(v[0] for v in seq);respath=sum(v[1] for v in seq)
            for j,date in enumerate(dates):paths.append(dict(pool=pool,entry=entry,date=date,held_sessions=j,state=state,rule=rule,cumulative_gross=grosspath[j],cumulative_residual=respath[j],stock_budget=Sbudget,path_has_missing_quote=gapcount>0))
        turnover.append(dict(pool=pool,entry=entry,state=state,overlap_count=len(set(a.index)&set(b.index)),half_weight_distance=float(sum(abs((a.at[c,'stock_sleeve_weight'] if c in a.index else 0)-(b.at[c,'stock_sleeve_weight'] if c in b.index else 0)) for c in union)/2)))
    diff=pd.DataFrame(differences);diff.to_csv(OUT/'A_minus_raw_sector_decisions.csv',index=False);pd.DataFrame(paths).to_parquet(OUT/'forward_paths.parquet',index=False);pd.DataFrame(turnover).to_csv(OUT/'ranking_overlap.csv',index=False)
    pd.DataFrame(quote_gaps,columns=['pool','entry','code','date']).to_csv(OUT/'path_quote_gaps.csv',index=False)
    # Frozen pairwise contrast must reproduce the previous gross sleeve diagnostic exactly.
    original=selected[selected.complete].groupby(['pool','rule','entry']).future_stock.sum().unstack('rule');target=original['A持续排序']-original['原始动量持续排序'];rebuilt=diff.groupby(['pool','entry']).gross_difference.sum();assert np.allclose(target.sort_index(),rebuilt.sort_index(),atol=1e-10)
    print('FEATURE_ROWS',len(base),'ETF',base.code.nunique(),'SIGNALS',base.entry.nunique(),'DECISIONS',len(diff),flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
