"""Preserve productive gold defense; test idle-cash-only recovery and correlation-aware risk budgets."""
from pathlib import Path
import sys,json,importlib.util
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from research_gold_cash_robustness import account
from research_etf_frozen_validation import SPLITS

ROOT=Path(__file__).resolve().parents[2];STORE=ROOT/'data/etf_full_history_2010';EXT=ROOT/'research/results/research_extended_price_history_results';GOLD=ROOT/'research/results/research_gold_cash_robustness_results';REC=ROOT/'research/results/research_two_layer_stock_recovery_results';HIST=ROOT/'research/results/research_historical_scope_audit_results';OUT=ROOT/'research/results/research_cash_only_risk_budget_results'
RULES={'闲置现金全仓等权':('equal',1.),'闲置现金半仓等权':('equal',.5),'闲置现金全仓风险预算':('risk',1.),'闲置现金半仓风险预算':('risk',.5)}

def risk_weights(cov):
    C=cov/np.trace(cov)*len(cov);n=len(C)
    def objective(z):
        x=np.exp(z);Cx=C@x;return .5*x@Cx-z.mean(),x*Cx-1/n
    initial=np.log(1/np.sqrt(n*np.diag(C)));sol=minimize(objective,initial,jac=True,method='BFGS',options={'gtol':1e-10,'maxiter':500});x=np.exp(sol.x);w=x/x.sum();rc=w*(C@w)/(w@C@w);assert np.max(np.abs(rc-1/n))<1e-5,(sol.message,rc)
    return w,rc

def main():
    OUT.mkdir(exist_ok=True);source=pd.read_parquet(REC/'targets.parquet');source=source[source.rule.eq('周频价格扩散双向')].copy();base=pd.read_parquet(GOLD/'targets.parquet');stock=base[base.rule.eq('原低波')];defense=base[base.rule.eq('黄金趋势20_60')];reps=pd.read_parquet(EXT/'industry_representatives.parquet');reps=reps[reps.scope.eq('全目录分类纠正版')&reps.entry.ge('2019-01-01')];B=reps.groupby('entry').breadth.first()
    cs=sorted(set(source.code)|set(defense.code)|set(stock.code)|{'510300.SH'});raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in cs],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last');bycode={c:z.set_index('date').sort_index() for c,z in raw.groupby('ts_code')};F=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet');days=F.index;adj=raw.pivot(index='date',columns='ts_code',values='adj_close').reindex(days);ret=adj.pct_change(fill_method=None);rawclose=raw.pivot(index='date',columns='ts_code',values='close').reindex(days);close=rawclose.ffill().fillna(0.);wr=[];riskmap={}
    for (pool,month),z in stock.groupby(['pool','entry']):
        if B.at[month]>=.7:continue
        signal=z.signal.iloc[0];i=days.get_loc(signal);codes=list(z.code);covs=[];shrink=[];counts=[]
        for length,minimum in [(252,200),(60,50)]:
            Y=ret[codes].iloc[i-length+1:i+1].dropna().to_numpy();assert len(Y)>=minimum;est=LedoitWolf().fit(Y);covs.append(est.covariance_);shrink.append(est.shrinkage_);counts.append(len(Y))
        cov=np.mean(covs,axis=0);assert np.linalg.eigvalsh(cov).min()>0;w,rc=risk_weights(cov);riskmap[pool,month]=dict(zip(codes,w));old=z.weight.to_numpy();sd0=np.sqrt(old@cov@old)*np.sqrt(252);sd1=np.sqrt(w@cov@w)*np.sqrt(252)
        for j,c in enumerate(codes):wr.append(dict(pool=pool,monthly_entry=month,signal=signal,code=c,weight=w[j],risk_share=rc[j],estimated_vol_equal=sd0,estimated_vol_risk=sd1,long_n=counts[0],short_n=counts[1],long_shrinkage=shrink[0],short_shrinkage=shrink[1]))
    weights=pd.DataFrame(wr);weights.to_csv(OUT/'exante_risk_budget_weights.csv',index=False);plans=[];events=[]
    for pool,g in source.groupby('pool'):
        for rule,(style,budget) in RULES.items():
            previous=None
            for entry,z in g.groupby('entry',sort=True):
                row=z.iloc[0];month=row.monthly_entry;d=defense[defense.pool.eq(pool)&defense.entry.eq(month)];active=bool(row.stock_recovery and d.weight.sum()<1e-10)
                if row.stock_recovery and not active:chosen=d[['code','weight']].copy()
                else:chosen=z[['code','weight']].copy()
                if active:
                    chosen['weight']=chosen.code.map(riskmap[pool,month])*budget if style=='risk' else chosen.weight*budget
                signature=tuple(sorted(zip(chosen.code,chosen.weight.round(12))))
                if not row.is_monthly and signature==previous:continue
                previous=signature;chosen=chosen.assign(entry=entry,signal=row.signal,monthly_entry=month,is_monthly=row.is_monthly,stock_recovery=active,pool=pool,rule=rule);plans.extend(chosen.to_dict('records'));events.append(dict(pool=pool,rule=rule,entry=entry,monthly_entry=month,original_recovery=bool(row.stock_recovery),cash_recovery=active,gold_preserved=bool(row.stock_recovery and not active),stock_budget=budget if active else (float(z.weight.sum()) if B.at[month]>=.7 else 0.),is_monthly=row.is_monthly))
    targets=pd.DataFrame(plans);targets.to_parquet(OUT/'targets.parquet',index=False);pd.DataFrame(events).to_csv(OUT/'allocation_event_audit.csv',index=False);assert targets.signal.lt(targets.entry).all()
    for (pool,rule),g in targets.groupby(['pool','rule']):
        high=set(B[B.ge(.7)].index);a=g[g.monthly_entry.isin(high)][['entry','code','weight']].sort_values(['entry','code']).reset_index(drop=True);b=source[source.pool.eq(pool)&source.monthly_entry.isin(high)][['entry','code','weight']].sort_values(['entry','code']).reset_index(drop=True);assert a.equals(b)
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(cs)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates();div.ex_date=pd.to_datetime(div.ex_date);div.pay_date=pd.to_datetime(div.pay_date);div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))];assert not div.duplicated(['ts_code','ex_date']).any()
    for k,v in {('512040.SH','20231011'):2.,('512690.SH','20210517'):2.,('512070.SH','20210913'):3.,('512760.SH','20200910'):2.,('510230.SH','20200817'):5.}.items():SPLITS[k]=v
    action=[]
    for (pool,rule),g in targets.groupby(['pool','rule']):
        ee=sorted(g.entry.unique());stops=dict(zip(ee,ee[1:]+[pd.Timestamp('2026-11-13')]))
        for row in g[g.weight.gt(0)].itertuples():
            d=bycode[row.code];dates=d.index[d.adj_factor.diff().abs().gt(1e-9)&(d.index>row.entry)&(d.index<=stops[row.entry])]
            for date in dates:action.append(dict(pool=pool,rule=rule,code=row.code,date=date,known=(row.code,date.strftime('%Y%m%d')) in SPLITS or bool((div.ts_code.eq(row.code)&div.ex_date.eq(date)).any())))
    pd.DataFrame(action).to_csv(OUT/'corporate_action_audit.csv',index=False);assert all(x['known'] for x in action)
    path=EXT/'account_engine.py';spec=importlib.util.spec_from_file_location('cash_only_risk_cash',path);eng=importlib.util.module_from_spec(spec);spec.loader.exec_module(eng);s=path.read_text(encoding='utf-8');assert s.count('max(5.,')==3 and s.count('*.0005')==3;s=s.replace('max(5.,','max(10.,').replace('*.0005','*.001');stress=type(sys)('cash_only_risk_stress');exec(compile(s,'cash_only_risk_stress.py','exec'),stress.__dict__)
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date');oldm=pd.read_csv(HIST/'account_metrics.csv');oldn=pd.read_parquet(HIST/'named_period_nav.parquet');controls=['原低波','黄金趋势20_60','周频价格扩散双向'];result=oldm[oldm.rule.isin(controls)].to_dict('records');curves=[oldn[oldn.rule.isin(controls)]];tapes=[];cache={};gaps=[];count=0
    for (pool,rule),g in targets.groupby(['pool','rule']):
        jobs=oldm[oldm.pool.eq(pool)&oldm.rule.eq('黄金趋势20_60')]
        for job in jobs.itertuples():
            if job.coverage!='complete':result.append(dict(pool=pool,rule=rule,account=job.account,requested_start=job.requested_start,requested_end=job.requested_end,fee_case=job.fee_case,coverage=job.coverage,kind=job.kind));continue
            dd=days[(days>=pd.Timestamp(job.requested_start))&(days<=pd.Timestamp(job.requested_end))];first=stock.loc[stock.pool.eq(pool)&stock.entry.ge(dd[0]),'entry'].min();hh=g[g.monthly_entry.ge(first)];key=(pool,rule,str(dd[0]),str(dd[-1]),job.fee_case)
            if key not in cache:
                engine=eng if job.fee_case=='标准费用' else stress;r,nav,tr,missing=account(engine,close,rawclose,bycode,hh,dd,div,F.market,rates,job.account);v=np.r_[10000,nav.value];draw=v/np.maximum.accumulate(v)-1;bt=int(draw.argmin());pk=int(np.flatnonzero(v[:bt+1]==v[:bt+1].max())[-1]);r['peak_to_trough_trading_days']=bt-pk;cache[key]=(r,nav,tr);gaps.extend(missing.assign(pool=pool,rule=rule,account=job.account,fee_case=job.fee_case).to_dict('records'));count+=1
            r,nav,tr=cache[key];a=dict(r);a.update(pool=pool,rule=rule,account=job.account,kind=job.kind,requested_start=job.requested_start,requested_end=job.requested_end,fee_case=job.fee_case,coverage='complete');result.append(a)
            if not job.kind.startswith('季度'):
                curves.append(nav.reset_index()[['date','value','cash','receivable']].assign(pool=pool,rule=rule,account=job.account,fee_case=job.fee_case))
                if len(tr):tapes.append(tr.assign(pool=pool,rule=rule,account=job.account,fee_case=job.fee_case))
        print('CASH_ONLY_RISK',pool,rule,'unique_new_accounts',count,flush=True)
    pd.DataFrame(result).to_csv(OUT/'account_metrics.csv',index=False);pd.concat(curves).to_parquet(OUT/'named_period_nav.parquet',index=False);pd.concat(tapes).to_parquet(OUT/'new_named_period_trades.parquet',index=False);pd.DataFrame(gaps,columns=['date','code','shares','value','pool','rule','account','fee_case']).to_csv(OUT/'held_price_gaps.csv',index=False)
    (OUT/'protocol.json').write_text(json.dumps(dict(date='2026-11-26',quote_cutoff='2026-11-13 frozen',rules=RULES,changes='Monthlygold intact;onlyidlecash may recoverstocks;no intramonth passive duplicate weights;unchanged signal/stock5/highB',risk_model='252/60jointcomplete dailyreturn LedoitWolf covariance average,min200/50;equalpositivevariancecontributions via convex riskbudget,monthlyfrozen',half_budget='Explicit50percent idlecash riskbudget control,not estimatedoptimal',primary='History ends2025,2026JanMay andJune separate;coldvscontinuous both',overfit='No rank/window/threshold search;four factorized candidates,retainfailures;notnewOOS',unique_new_cash_runs=count,no_live_change=True),ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
