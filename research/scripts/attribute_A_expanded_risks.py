"""Hold S001 cash ledger fixed; attribute realised PnL with strictly lagged exposures."""
from pathlib import Path
import sys, json, importlib.util
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from research_H_external_risks import estimate, MODELS
from research_etf_frozen_validation import SPLITS

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'research/results/research_extended_price_history_results'
OUT=ROOT/'research/results/research_A_expanded_risk_attribution_results'
STORE=ROOT/'data/etf_full_history_2010'
FACTORS=MODELS['扩展8因子']

def main():
    OUT.mkdir(exist_ok=True)
    scope='原720价格需求版'
    t=pd.read_parquet(SOURCE/'account_targets.parquet')
    t=t[t.scope.eq(scope)&t.rule.eq('原配置')&t.entry.between('2021-11-13','2026-11-13')].copy()
    reps=pd.read_parquet(SOURCE/'industry_representatives.parquet')
    reps=reps[reps.scope.eq(scope)][['entry','code','category','canonical_index','breadth','beta_market','beta_size']]
    F=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet')
    days=F.index[(F.index>='2021-11-13')&(F.index<='2026-11-13')]
    assert F.loc[days,FACTORS].notna().all().all(), 'Unknown daily risk factors must not be zero-filled'
    codes=sorted(t.code.unique())
    raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in codes],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
    close=raw.pivot(index='date',columns='ts_code',values='close').reindex(days).ffill().fillna(0.)
    ret=raw.pivot(index='date',columns='ts_code',values='adj_close').reindex(F.index).pct_change(fill_method=None)
    fits=[]
    with threadpool_limits(limits=1):
        for row in t.itertuples():
            assert row.signal < row.entry
            fit=estimate(ret[row.code].to_numpy(),F,F.index.get_loc(row.signal),FACTORS)
            assert fit is not None, (row.entry,row.code,'insufficient common training history')
            assert all(z['rank']==z['columns'] for z in fit)
            for model,key,columns in [('同样本双因子','base',FACTORS[:2]),('同样本风格三因子','style',FACTORS[:3]),('扩展八因子','ext',FACTORS)]:
                b=np.mean([z[key] for z in fit],axis=0)
                fits.append(dict(entry=row.entry,signal=row.signal,code=row.code,model=model,intercept=b[0],long_n=fit[0]['n'],short_n=fit[1]['n'],**{k:b[j+1] for j,k in enumerate(columns)}))
    betas=pd.DataFrame(fits)
    betas.to_parquet(OUT/'lagged_coefficients.parquet',index=False)
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash'])
    div=div[div.ts_code.isin(codes)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates()
    div.ex_date=pd.to_datetime(div.ex_date);div.pay_date=pd.to_datetime(div.pay_date)
    div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))]
    assert not div.duplicated(['ts_code','ex_date']).any()
    SPLITS[('512040.SH','20231011')]=2.
    spec=importlib.util.spec_from_file_location('expanded_risk_cash',SOURCE/'account_engine.py')
    engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
    nav,trades,pnl,pos=engine.ledger({c:pd.DataFrame({'close':close[c]}) for c in codes},t,days,div)
    old=pd.read_csv(ROOT/'research/results/research_A_economic_mechanism_results/actual_risk_contributions.csv')
    ref=old[old.scope.eq(scope)&old.rule.eq('原配置')&old.account.eq('近五年')].iloc[0]
    assert np.isclose(nav.value.iloc[-1],ref.final,atol=1e-6)
    previous=pd.read_parquet(ROOT/'research/results/research_A_economic_mechanism_results/daily_risk_contributions.parquet')
    previous=previous[previous.scope.eq(scope)&previous.rule.eq('原配置')&previous.account.eq('近五年')].set_index('date')
    assert np.allclose(nav.value,previous.value.reindex(nav.index),atol=1e-6)
    shift=dict(zip(days[:-1],days[1:]))
    prev=pos[pos.date.isin(shift)].copy();prev['previous_date']=prev.date;prev['date']=prev.date.map(shift)
    prev=pd.merge_asof(prev.sort_values('previous_date'),pd.DataFrame({'entry':sorted(t.entry.unique())}),left_on='previous_date',right_on='entry')
    prev=prev.merge(reps,on=['entry','code'],validate='many_to_one')
    assert prev.breadth.notna().all()
    fees=trades.groupby(['date','code']).fee.sum()
    p=pnl.copy();p['fee']=pd.MultiIndex.from_frame(p[['date','code']]).map(fees).fillna(0.).to_numpy();p['gross']=p.pnl+p.fee
    all_daily=[];all_p=[];summary=[];cov=[];episodes=[];yearly=[];states=[];exposures=[];timing=[]
    for model in ['原双因子','同样本双因子','同样本风格三因子','扩展八因子']:
        if model=='原双因子':
            v=prev.copy();v['market']=v.beta_market;v['spread']=v.beta_size;columns=FACTORS[:2]
        else:
            v=prev.merge(betas[betas.model.eq(model)],on=['entry','code'],validate='many_to_one')
            columns=FACTORS if model=='扩展八因子' else FACTORS[:3] if model=='同样本风格三因子' else FACTORS[:2]
        for k in columns:v[k+'_pnl']=v.value*v[k]*v.date.map(F[k])
        for k in columns:
            previous_nav=nav.value.shift().fillna(10000)
            exposure=(v.value*v[k]).groupby(v.date).sum().reindex(days,fill_value=0.)/previous_nav
            exposures.append(pd.DataFrame({'date':days,'model':model,'factor':k,'exposure':exposure.to_numpy()}))
            r=F[k].reindex(days);constant=previous_nav*exposure.mean()*r;varying=previous_nav*(exposure-exposure.mean())*r
            assert np.isclose(constant.sum()+varying.sum(),v[k+'_pnl'].sum())
            timing.append(dict(model=model,factor=k,mean_exposure=exposure.mean(),constant_mean_exposure_pnl=constant.sum(),varying_exposure_pnl=varying.sum(),total_pnl=v[k+'_pnl'].sum(),negative_exposure_fraction=exposure.lt(0).mean(),factor_sum_daily_return=r.sum()))
        cols=[k+'_pnl' for k in columns]
        assert v[cols].notna().all().all()
        q=p.merge(v[['date','code','category','breadth',*cols]],on=['date','code'],how='left',validate='one_to_one')
        q[cols]=q[cols].fillna(0.)
        q['residual_pnl']=q.gross-q[cols].sum(axis=1);q['fees_pnl']=-q.fee
        q['state']=np.where(q.breadth.ge(.7),'高广度旧仓',np.where(q.breadth.notna(),'低广度旧仓','无前日仓位'))
        components=[*cols,'residual_pnl','fees_pnl']
        d=q.groupby('date')[components].sum().reindex(days,fill_value=0.)
        d['net']=d[components].sum(axis=1);d['value']=nav.value
        assert np.allclose(d.net,nav.value.diff().fillna(nav.value.iloc[0]-10000),atol=1e-7)
        summary.append(dict(model=model,final=nav.value.iloc[-1],net=nav.value.iloc[-1]-10000,**d[components].sum().to_dict()))
        for y,g in d.groupby(d.index.year):yearly.append(dict(model=model,year=y,**g[components].sum().to_dict(),net=g.net.sum()))
        for s,g in q.groupby('state'):states.append(dict(model=model,state=s,**g[components].sum().to_dict(),net=g.pnl.sum()))
        for cat,g in q[q.category.notna()].groupby('category'):states.append(dict(model=model,category=cat,**g[components].sum().to_dict(),net=g.pnl.sum()))
        dr=d[components].div(nav.value.shift().fillna(10000),axis=0).iloc[1:]
        actual=d.net.div(nav.value.shift().fillna(10000)).iloc[1:]
        for k in components:cov.append(dict(model=model,component=k,variance_share=dr[k].cov(actual)/actual.var()))
        for label,start,end in [('2022全年','2022-01-01','2022-12-31'),('2023全年','2023-01-01','2023-12-31'),('2026六月以后','2026-06-01','2026-11-13')]:
            g=d.loc[start:end];episodes.append(dict(model=model,episode=label,start=str(g.index[0].date()),end=str(g.index[-1].date()),**g[components].sum().to_dict(),net=g.net.sum()))
        peak=nav.value.cummax().clip(lower=10000);dd=nav.value/peak-1;trough=dd.idxmin()
        pre=nav.loc[:trough,'value'];peakdate=pre.idxmax() if pre.max()>=10000 else None
        g=d.loc[(d.index>peakdate) if peakdate is not None else np.ones(len(d),bool)].loc[:trough]
        episodes.append(dict(model=model,episode='全账户最大回撤峰谷',start=str(peakdate.date()) if peakdate is not None else '初始本金',end=str(trough.date()),drawdown=dd.min(),**g[components].sum().to_dict(),net=g.net.sum()))
        all_daily.append(d.reset_index(names='date').assign(model=model));all_p.append(q.assign(model=model))
        print('ATTRIBUTED',model,round(summary[-1]['net'],2),flush=True)
    pd.DataFrame(summary).to_csv(OUT/'total_pnl_bridge.csv',index=False)
    pd.DataFrame(yearly).to_csv(OUT/'calendar_year_pnl_bridge.csv',index=False)
    pd.DataFrame(episodes).to_csv(OUT/'episode_pnl_bridge.csv',index=False)
    pd.DataFrame(states).to_csv(OUT/'state_and_industry_pnl_bridge.csv',index=False)
    pd.DataFrame(cov).to_csv(OUT/'risk_covariance_shares.csv',index=False)
    pd.concat(exposures).to_parquet(OUT/'daily_lagged_exposures.parquet',index=False)
    pd.DataFrame(timing).to_csv(OUT/'exposure_level_and_covariation.csv',index=False)
    pd.concat(all_daily).to_parquet(OUT/'daily_attribution.parquet',index=False)
    pd.concat(all_p).to_parquet(OUT/'holding_day_attribution.parquet',index=False)
    nav.to_parquet(OUT/'unchanged_account_nav.parquet')
    used=t.merge(reps,on=['entry','code'],validate='one_to_one')
    coverage=used.groupby('entry').agg(ETF=('code','nunique'),indices=('canonical_index','nunique'),industries=('category','nunique'),breadth=('breadth','first'))
    coverage.to_csv(OUT/'monthly_actual_holdings_coverage.csv')
    audit=dict(scope=scope,rule='原配置',start=str(days[0].date()),end=str(days[-1].date()),monthly_signals=t.entry.nunique(),held_ETF=len(codes),held_index_keys=used.canonical_index.nunique(),held_industries=used.category.nunique(),long_n_min=int(betas.long_n.min()),short_n_min=int(betas.short_n.min()),missing_factor_days=0,missing_model_fits=0,original_daily_NAV_identical=True,fee_total=float(trades.fee.sum()),new_strategy_backtest=False,live_rules_unchanged=True,new_out_of_sample=False,common_sample_models=True)
    (OUT/'checks.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(audit,ensure_ascii=False),flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
