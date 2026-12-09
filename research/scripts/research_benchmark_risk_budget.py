"""Post-exit-failure exploratory risk budget: benchmark-anchored exposure, not stop tuning."""
from pathlib import Path
import sys,json,types
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from research_gold_cash_robustness import account
from research_etf_frozen_validation import SPLITS
from research_trend_failure_exits import BASE,END

ROOT=Path(__file__).resolve().parents[2];STORE=ROOT/'data/etf_full_history_2010';PREV=ROOT/'research/results/test_simplified_gold_cash_strategy_results';EXITS=ROOT/'research/results/research_trend_failure_exits_results';EXT=ROOT/'research/results/research_extended_price_history_results';OUT=ROOT/'research/results/research_benchmark_risk_budget_results'
MODELS=['仅行业按宽基风险限仓','行业黄金均按宽基风险限仓']

def main():
    OUT.mkdir(exist_ok=True)
    (OUT/'protocol.json').write_text(json.dumps(dict(date='2026-11-27',stage='Exploration after all three trend-exit rules failed; not preregistered ornewOOS',models=MODELS,rule='monthly c=min(1,sigmaMarket/sigmaPortfolio);unchanged selectedETF/order/rank weights;cash remainder,no leverage;252/60LedoitWolfjointcovarianceaverage,min200/50;market510300',hypothesis='Do not allow estimated same-horizon total volatility to exceed broad-market reference;no expected-return model;relative risk not absolute crash cap',sample_cutoff=str(END.date()),no_live_change=True),ensure_ascii=False,indent=2),encoding='utf-8')
    t=pd.read_parquet(PREV/'verified_targets.parquet');t=t[t.rule.eq(BASE)].copy()
    cs=sorted(set(t.code)|{'510300.SH'});raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in cs],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last');by={c:g.set_index('date').sort_index() for c,g in raw.groupby('ts_code')}
    F=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet');days=F.index[F.index<=END];adj=raw.pivot(index='date',columns='ts_code',values='adj_close').reindex(days);ret=adj.pct_change(fill_method=None);rc=raw.pivot(index='date',columns='ts_code',values='close').reindex(days);close=rc.ffill().fillna(0.)
    cat=pd.read_parquet(STORE/'catalog.parquet');gold=set(cat.loc[cat.name.str.contains('黄金ETF|上海金ETF',na=False),'ts_code'])
    plans=[];audit=[]
    for (pool,entry),z in t.groupby(['pool','entry']):
        active=z[z.weight.gt(0)];signal=z.signal.iloc[0];i=days.get_loc(signal);isgold=bool(len(active) and active.code.isin(gold).all());c=1.;estp=0.;estm=0.;counts=[]
        if len(active):
            codes=list(active.code)+['510300.SH'];covs=[]
            for length,minimum in [(252,200),(60,50)]:
                x=ret[codes].iloc[i-length+1:i+1].dropna();assert len(x)>=minimum,(entry,codes,len(x));covs.append(LedoitWolf().fit(x).covariance_);counts.append(len(x))
            cov=np.mean(covs,axis=0);w=active.weight.to_numpy();vp=float(w@cov[:-1,:-1]@w);vm=float(cov[-1,-1]);estp=np.sqrt(vp*252);estm=np.sqrt(vm*252);c=min(1.,np.sqrt(vm/vp));assert c*c*vp<=vm+1e-12
        for model in MODELS:
            scale=c if (not isgold or model==MODELS[1]) else 1.
            plans.extend(z.assign(weight=z.weight*scale,rule=model).to_dict('records'))
            audit.append(dict(pool=pool,rule=model,entry=entry,signal=signal,asset='现金' if not len(active) else '黄金' if isgold else '行业ETF',exposure=scale if len(active) else 0.,original_estimated_vol=estp,benchmark_estimated_vol=estm,scaled_estimated_vol=estp*scale,long_n=counts[0] if counts else None,short_n=counts[1] if counts else None))
    targets=pd.DataFrame(plans);targets.to_parquet(OUT/'targets.parquet',index=False);pd.DataFrame(audit).to_csv(OUT/'risk_budget_audit.csv',index=False);assert targets.signal.lt(targets.entry).all()
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(cs)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates()
    for col in ['ex_date','pay_date']:div[col]=pd.to_datetime(div[col])
    div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))];assert not div.duplicated(['ts_code','ex_date']).any()
    for k,v in {('512040.SH','20231011'):2.,('512690.SH','20210517'):2.,('512070.SH','20210913'):3.,('512760.SH','20200910'):2.,('510230.SH','20200817'):5.}.items():SPLITS[k]=v
    src=(EXT/'account_engine.py').read_text(encoding='utf-8');engines={}
    for fee,code in [('标准费用',src),('双倍费用',src.replace('max(5.,','max(10.,').replace('*.0005','*.001'))]:
        eng=types.ModuleType(fee);exec(compile(code,fee+'.py','exec'),eng.__dict__);engines[fee]=eng
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date')
    old=pd.read_csv(EXITS/'account_metrics.csv');old=old[old.rule.eq(BASE)].copy();results=old.to_dict('records');curves=[];trades=[];pnl=[];count=0
    for (pool,model),g in targets.groupby(['pool','rule']):
        for job in old[old.pool.eq(pool)].itertuples():
            if job.coverage!='complete':
                r=job._asdict();r.pop('Index',None);r['rule']=model;results.append(r);continue
            dd=days[(days>=pd.Timestamp(job.requested_start))&(days<=pd.Timestamp(job.requested_end))];hh=g[g.entry.between(dd[0],dd[-1])];captured={};engine=engines[job.fee_case]
            def wrapped(prices,targets,days,dividends):
                v,tr,p,pos=engine.ledger(prices,targets,days,dividends);captured['pnl']=p;return v,tr,p,pos
            r,nav,tr,missing=account(types.SimpleNamespace(ledger=wrapped),close,rc,by,hh,dd,div,F.market,rates,job.account);assert missing.empty
            if len(tr):
                minimum,rate=(5,.0005) if job.fee_case=='标准费用' else (10,.001);assert np.allclose(tr.fee,np.maximum(minimum,tr.amount*rate))
            vv=np.r_[10000,nav.value];d=vv/np.maximum.accumulate(vv)-1;bt=int(d.argmin());pk=int(np.flatnonzero(vv[:bt+1]==vv[:bt+1].max())[-1])
            r.update(pool=pool,rule=model,account=job.account,fee_case=job.fee_case,kind=job.kind,requested_start=job.requested_start,requested_end=job.requested_end,peak_to_trough_trading_days=bt-pk);results.append(r);count+=1
            if not str(job.kind).startswith('季度'):
                tag=dict(pool=pool,rule=model,account=job.account,fee_case=job.fee_case);curves.append(nav.reset_index().assign(**tag));trades.append(tr.assign(**tag));pnl.append(captured['pnl'].assign(**tag))
        print('BENCHMARK_RISK_BUDGET',pool,model,'new ledgers',count,flush=True)
    m=pd.DataFrame(results);m.to_csv(OUT/'account_metrics.csv',index=False);oldn=pd.read_parquet(PREV/'nav.parquet');oldn=oldn[oldn.rule.eq(BASE)&oldn.fee_case.isin(engines)];n=pd.concat([oldn,*curves],ignore_index=True);n.to_parquet(OUT/'nav.parquet',index=False);tr=pd.concat([x for x in trades if len(x)],ignore_index=True);tr.to_parquet(OUT/'trades.parquet',index=False);pn=pd.concat(pnl,ignore_index=True);pn.to_parquet(OUT/'pnl.parquet',index=False)
    basepn=pd.read_parquet(PREV/'pnl.parquet');basetr=pd.read_parquet(PREV/'trades.parquet');bridge=[]
    for (pool,model,label,fee),z in pn.groupby(['pool','rule','account','fee_case']):
        if label not in ['2020至2025','2026年初起','2026六月起']:continue
        b=basepn[basepn.pool.eq(pool)&basepn.rule.eq(BASE)&basepn.account.eq(label)&basepn.fee_case.eq(fee)];ta=tr[tr.pool.eq(pool)&tr.rule.eq(model)&tr.account.eq(label)&tr.fee_case.eq(fee)];tb=basetr[basetr.pool.eq(pool)&basetr.rule.eq(BASE)&basetr.account.eq(label)&basetr.fee_case.eq(fee)]
        gross={}
        for asset,flag in [('gold',True),('industry',False)]:
            a=z[z.code.isin(gold).eq(flag)];bb=b[b.code.isin(gold).eq(flag)];fa=ta.loc[ta.code.isin(gold).eq(flag),'fee'].sum();fb=tb.loc[tb.code.isin(gold).eq(flag),'fee'].sum();gross[asset+'_gross_delta']=a.pnl.sum()+fa-bb.pnl.sum()-fb
        feeDelta=ta.fee.sum()-tb.fee.sum();net=z.pnl.sum()-b.pnl.sum();assert np.isclose(sum(gross.values())-feeDelta,net,atol=1e-6);bridge.append(dict(pool=pool,rule=model,account=label,fee_case=fee,net_delta=net,fee_delta=feeDelta,**gross))
    pd.DataFrame(bridge).to_csv(OUT/'profit_cost_bridge.csv',index=False)
    standard=m[m.coverage.eq('complete')&m.fee_case.eq('标准费用')];q=standard[standard.kind.fillna('').str.startswith('季度')].pivot(index=['pool','kind','requested_start','requested_end'],columns='rule',values='net_return');rows=[];screens=[]
    for model in MODELS:
        for (pool,kind),z in q.groupby(level=[0,1]):
            delta=z[model]-z[BASE];rows.append(dict(rule=model,pool=pool,horizon=kind,n=len(delta),wins=int(delta.gt(0).sum()),median_increment=delta.median()))
        cells=[r for r in rows if r['rule']==model];total=standard[standard.account.eq('2020至2025')].pivot(index='pool',columns='rule',values='net_return');medians=sum(r['median_increment']>=0 for r in cells);tot=int((total[model]>total[BASE]).sum());screens.append(dict(rule=model,nonnegative_median_cells=medians,positive_old_total_pools=tot,passes_return_screen=bool(medians==4 and tot==2)))
    pd.DataFrame(rows).to_csv(OUT/'old_history_rolling.csv',index=False);pd.DataFrame(screens).to_csv(OUT/'necessary_screen.csv',index=False)
    (OUT/'checks.json').write_text(json.dumps(dict(new_ledgers=count,all_caps_based_on_past_data=True,relative_variance_constraint_checked=True,fees_and_net_profit_reconciled=True,no_held_quote_gaps=True,no_live_change=True,no_new_OOS=True),indent=2),encoding='utf-8')
    for name in ['monthly_pool_coverage.csv','monthly_coverage.csv','monthly_exclusions.csv','catalog_audit.csv']:(OUT/name).write_bytes((PREV/name).read_bytes())
    print('BENCHMARK_RISK_BUDGET_READY',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
