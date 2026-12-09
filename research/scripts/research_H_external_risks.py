"""Interpret H using same-parent style and separate commodity/gold/government ETF proxies."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2];SOURCE=ROOT/'research/results/research_A_identity_controls_results';OUT=ROOT/'research/results/research_H_external_risks_results';STORE=ROOT/'data/etf_full_history_2010';EXTRA=ROOT/'data/A_macro_proxy_20261113'
PROXIES={'metal_futures':'159980.SZ','energy_chemical_futures':'159981.SZ','meal_futures':'159985.SZ','gold_price':'518880.SH','government_bond_price':'511010.SH'}
MODELS={'风格3因子':['market','spread','growth_value'],'扩展8因子':['market','spread','growth_value',*PROXIES]}

def estimate(y,F,i,columns):
    results=[]
    for length,minimum in [(252,200),(60,50)]:
        X=np.column_stack([np.ones(length),F[columns].iloc[i-length+1:i+1].to_numpy()]);Y=y[i-length+1:i+1];ok=np.isfinite(X).all(axis=1)&np.isfinite(Y)
        if len(Y)!=length or ok.sum()<minimum:return None
        X=X[ok];Y=Y[ok];base=X[:,:3];ext=np.linalg.lstsq(X,Y,rcond=None)[0];original=np.linalg.lstsq(base,Y,rcond=None)[0];projection=np.linalg.lstsq(base,X[:,3:],rcond=None)[0]
        assert np.allclose(original,ext[:3]+projection@ext[3:],atol=1e-8)
        style=np.linalg.lstsq(X[:,:4],Y,rcond=None)[0]
        c=20*ext[3:]*projection[0];fmean=X[:,1:].mean(axis=0);centered_intercept=ext[0]+ext[1:]@fmean
        assert np.isclose(centered_intercept,Y.mean(),atol=1e-10)
        pred=ext[0]+X[:,1:]@ext[1:];cpred=centered_intercept+(X[:,1:]-fmean)@ext[1:];assert np.allclose(pred,cpred,atol=1e-10)
        results.append(dict(ext=ext,base=original,style=style,contributions=c,n=int(ok.sum()),r2base=1-np.sum((Y-base@original)**2)/np.sum((Y-Y.mean())**2),r2style=1-np.sum((Y-X[:,:4]@style)**2)/np.sum((Y-Y.mean())**2),r2ext=1-np.sum((Y-X@ext)**2)/np.sum((Y-Y.mean())**2),H_centered=20*centered_intercept,rank=int(np.linalg.matrix_rank(X)),columns=X.shape[1]))
    return results

def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(end='2026-11-13 frozen common quote cutoff',signal_sample='same81mature sector signals2020Jan..2026Sep',new_cash_backtests=False,no_live_change=True,no_new_OOS=True,models=MODELS,proxy_map=PROXIES,style='000918 CSI300growth minus000919 CSI300value price-index returns; same parent universe, not pure Barra Growth/Value or a traded short leg',macro='Observed ETF price return proxies, not physical spot commodities or direct yield shocks; futuresETF includes roll/collateral/fee/premium effects',fit='252/60OLS averaged, minima200/50; for each model both baseline2 and extended use EXACT same valid dates',H_identity='base intercept=extended intercept + sum(extra beta * intercept of extra-factor regression on baseline2); exact but coordinate-dependent, not causal risk premia',forward_test='Betas fitted beforeentry; reconstruct following20day industry daily returns conditional on realised factors, not a future-factor forecast or tradable prediction',coordinate_check='Center past factors, adjust intercept and verify predictions/residuals unchanged; never substitute centered intercept into live H',download_manifest=str((EXTRA/'manifest.json').relative_to(ROOT)),input_hash=hashlib.sha256((SOURCE/'inputs.parquet').read_bytes()).hexdigest())
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    f=pd.read_parquet(SOURCE/'inputs.parquet');base=f[f.pool.eq('动态全行业')].copy();cs=sorted(set(base.code)|set(PROXIES.values())|{'510300.SH','510500.SH'})
    raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet',columns=['date','ts_code','adj_close','amount']) for c in cs],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last');cal=pd.read_parquet(STORE/'trade_calendar.parquet');days=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open.astype(int).eq(1),'cal_date'])).sort_values();days=days[(days>='2010-01-01')&(days<='2026-11-13')]
    prices=raw.pivot(index='date',columns='ts_code',values='adj_close').reindex(days);returns=prices.pct_change(fill_method=None);F=pd.DataFrame({'market':returns['510300.SH'],'spread':returns['510500.SH']-returns['510300.SH']},index=days)
    styleprices={}
    for c,name in [('000918','growth'),('000919','value')]:
        d=pd.read_parquet(EXTRA/f'{c}.parquet').set_index('date').close.reindex(days);styleprices[name]=d;F[name]=d.pct_change(fill_method=None)
    F['growth_value']=F.growth-F.value
    for name,code in PROXIES.items():F[name]=returns[code]
    F.to_parquet(OUT/'daily_factor_proxies.parquet')
    inventory=[];meta=pd.read_parquet(STORE/'catalog.parquet').set_index('ts_code')
    for name,code in PROXIES.items():
        d=raw[raw.ts_code.eq(code)];inventory.append(dict(factor=name,code=code,name=meta.at[code,'name'],rows=len(d),first=str(d.date.min().date()),last=str(d.date.max().date()),median_amount=d.amount.median(),zero_return_fraction=float(returns[code].eq(0).sum()/returns[code].notna().sum())))
    pd.DataFrame(inventory).to_csv(OUT/'proxy_inventory.csv',index=False)
    rows=[];excluded=[];explain=[]
    with threadpool_limits(limits=1):
        for row in base.itertuples():
            i=days.get_loc(row.signal);e=days.get_loc(row.entry);y=returns[row.code].to_numpy()
            for model,columns in MODELS.items():
                fit=estimate(y,F,i,columns)
                if fit is None:excluded.append(dict(entry=row.entry,signal=row.signal,code=row.code,model=model,reason='fewer_than200long_or50short_joint_observations'));continue
                long,short=fit;be=(long['ext']+short['ext'])/2;bb=(long['base']+short['base'])/2;bs=(long['style']+short['style'])/2;c=(long['contributions']+short['contributions'])/2
                Hbase=20*bb[0];Hext=20*be[0];assert np.isclose(Hbase-Hext,c.sum(),atol=1e-8)
                future=F[columns].iloc[e+1:e+21].to_numpy();yy=y[e+1:e+21];valid=np.isfinite(future).all(axis=1)&np.isfinite(yy);assert valid.any()
                pred2=bb[0]+future[valid,:2]@bb[1:];predext=be[0]+future[valid]@be[1:];predstyle=bs[0]+future[valid,:3]@bs[1:];msebase=np.mean((yy[valid]-pred2)**2);mseext=np.mean((yy[valid]-predext)**2);msestyle=np.mean((yy[valid]-predstyle)**2)
                R300=prices.at[row.signal,'510300.SH']/prices.iloc[i-20]['510300.SH']-1;R500=prices.at[row.signal,'510500.SH']/prices.iloc[i-20]['510500.SH']-1
                past=dict(market=R300,spread=R500-R300,growth_value=(styleprices['growth'].iloc[i]/styleprices['growth'].iloc[i-20]-1)-(styleprices['value'].iloc[i]/styleprices['value'].iloc[i-20]-1))
                past.update({k:prices.iloc[i][v]/prices.iloc[i-20][v]-1 for k,v in PROXIES.items()})
                Acommon=row.return20-bb[1:]@np.array([R300,R500-R300]);Aextended=row.return20-be[1:]@np.array([past[k] for k in columns]);assert np.isfinite([Acommon,Aextended]).all()
                r=dict(entry=row.entry,signal=row.signal,code=row.code,model=model,H_original=row.H,H_common=Hbase,H_extended=Hext,H_style_common=20*bs[0],H_mask_difference=row.H-Hbase,H_removed=Hbase-Hext,H_centered=(long['H_centered']+short['H_centered'])/2,A_original=row.A20,A_common=Acommon,A_extended=Aextended,train_long_n=long['n'],train_short_n=short['n'],training_R2_base=(long['r2base']+short['r2base'])/2,training_R2_style=(long['r2style']+short['r2style'])/2,training_R2_extended=(long['r2ext']+short['r2ext'])/2,future_days=int(valid.sum()),future_MSE_base=msebase,future_MSE_style=msestyle,future_MSE_extended=mseext,forward_R20=row.R_20,forward_U20_old=row.U_20)
                for j,name in enumerate(columns[2:]):r['contribution_'+name]=c[j];r['beta_'+name]=be[j+3]
                rows.append(r)
                explain.extend(dict(entry=row.entry,code=row.code,model=model,window=L,n=z['n'],rank=z['rank'],columns=z['columns']) for L,z in [(252,long),(60,short)])
    result=pd.DataFrame(rows);result.to_parquet(OUT/'H_risk_decomposition.parquet',index=False);pd.DataFrame(excluded,columns=['entry','signal','code','model','reason']).to_csv(OUT/'model_history_exclusions.csv',index=False);pd.DataFrame(explain).to_csv(OUT/'regression_rank_and_history_audit.csv',index=False)
    out=f.merge(result,on=['entry','signal','code'],how='inner');out.to_parquet(OUT/'sector_features_with_external_risks.parquet',index=False)
    # Explicitly retain qualified source rows excluded by insufficient proxy history.
    audit=[]
    for (pool,model,entry),g in out.groupby(['pool','model','entry']):
        source=f[f.pool.eq(pool)&f.entry.eq(entry)];audit.append(dict(pool=pool,model=model,entry=entry,source_industries=source.category.nunique(),valid_industries=g.category.nunique(),source_ETF=source.code.nunique(),valid_ETF=g.code.nunique(),index_keys=g.canonical_index.nunique(),min_joint_long=g.train_long_n.min(),min_joint_short=g.train_short_n.min()))
    pd.DataFrame(audit).to_csv(OUT/'monthly_coverage.csv',index=False)
    (OUT/'checks.json').write_text(json.dumps(dict(same_dates_for_base_and_extended=True,omitted_variable_identity_verified=True,centering_keeps_predictions_and_residuals=True,forward_betas_fitted_before_entry=True,uses_realised_future_factors_for_risk_attribution_not_prediction=True,no_forward_price_zero_filling=True,no_new_cash_backtests=True,no_live_change=True,no_new_OOS=True),indent=2),encoding='utf-8')
    print('MODELS',result.groupby('model').agg(signals=('entry','nunique'),ETF=('code','nunique'),observations=('code','size')).to_string(),flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
