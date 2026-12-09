"""One fixed half-exposure control and adverse execution for the provisional risk-budget rule."""
from pathlib import Path
import sys,types
import numpy as np
import pandas as pd
from research_benchmark_risk_budget import ROOT,STORE,PREV,EXT,OUT,MODELS
from research_trend_failure_exits import BASE,END
from research_gold_cash_robustness import account
from research_etf_frozen_validation import SPLITS

def main():
    target=pd.read_parquet(OUT/'targets.parquet');target=target[target.rule.eq(MODELS[1])]
    base=pd.read_parquet(PREV/'verified_targets.parquet');base=base[base.rule.eq(BASE)].assign(rule='固定半仓参照');base['weight']*=.5
    targets=pd.concat([target,base],ignore_index=True);cs=sorted(set(targets.code)|{'510300.SH'})
    raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in cs]).drop_duplicates(['date','ts_code']);by={c:z.set_index('date').sort_index() for c,z in raw.groupby('ts_code')}
    F=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet');days=F.index[F.index<=END];rc=raw.pivot(index='date',columns='ts_code',values='close').reindex(days);close=rc.ffill().fillna(0.)
    div=pd.read_parquet(STORE/'dividends.parquet').dropna(subset=['ex_date','pay_date','div_cash']);div=div[div.ts_code.isin(cs)][['ts_code','ex_date','pay_date','div_cash']].drop_duplicates()
    for c in ['ex_date','pay_date']:div[c]=pd.to_datetime(div[c])
    div=div[~(div.ts_code.eq('512390.SH')&div.ex_date.eq(pd.Timestamp('2024-06-24'))&np.isclose(div.div_cash,.1))]
    for k,v in {('512040.SH','20231011'):2.,('512690.SH','20210517'):2.,('512070.SH','20210913'):3.,('512760.SH','20200910'):2.,('510230.SH','20200817'):5.}.items():SPLITS[k]=v
    src=(EXT/'account_engine.py').read_text(encoding='utf-8');s=src.replace('max(5.,','max(10.,').replace('*.0005','*.001')
    anchor="diff=desired[c]-q[c];price=float(prices[c].at[date,'close'])";assert s.count(anchor)==1
    s=s.replace(anchor,anchor+"*(1.0015 if side=='buy' else .9985)").replace("daily[c]-=fee;trades.append","daily[c]-=diff*(price-float(prices[c].at[date,'close']))+fee;trades.append")
    engines={}
    for label,code in [('标准费用',src),('双费_延迟一日_双边15bp',s)]:
        e=types.ModuleType(label);exec(compile(code,label+'.py','exec'),e.__dict__);engines[label]=e
    rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date')
    metrics=pd.read_csv(OUT/'account_metrics.csv');jobs=metrics[metrics.rule.eq(BASE)&metrics.account.isin(['2020至2025','近5年','近3年','近1年','2026年初起'])&metrics.fee_case.eq('标准费用')]
    results=[];curves=[]
    for (pool,rule),g in targets.groupby(['pool','rule']):
        for job in jobs[jobs.pool.eq(pool)].itertuples():
            dd=days[(days>=pd.Timestamp(job.requested_start))&(days<=pd.Timestamp(job.requested_end))];hh=g[g.entry.between(dd[0],dd[-1])]
            for fee,eng in engines.items():
                if rule==MODELS[1] and fee=='标准费用':continue
                plan=hh.copy()
                if fee!='标准费用':plan['entry']=plan.entry.map(dict(zip(days[:-1],days[1:])));plan=plan[plan.entry.le(dd[-1])]
                r,nav,tr,missing=account(eng,close,rc,by,plan,dd,div,F.market,rates,job.account);assert missing.empty
                if len(tr):
                    minimum,rate=(5,.0005) if fee=='标准费用' else (10,.001);assert np.allclose(tr.fee,np.maximum(minimum,tr.amount*rate))
                    expected=np.array([rc.at[d,c] for d,c in zip(tr.date,tr.code)])
                    if fee!='标准费用':expected*=np.where(tr.side.eq('buy'),1.0015,.9985)
                    assert np.allclose(tr.price,expected)
                r.update(pool=pool,rule=rule,account=job.account,requested_start=job.requested_start,requested_end=job.requested_end,fee_case=fee);results.append(r);curves.append(nav.reset_index().assign(pool=pool,rule=rule,account=job.account,fee_case=fee))
        print('EXTRA_RISK_CHECK',pool,rule,len(results),flush=True)
    # Join only already matched reference accounts, without fabricating extra periods.
    ref=pd.read_csv(PREV/'account_metrics.csv');ref=ref[ref.rule.eq(BASE)&ref.account.isin(jobs.account)&ref.fee_case.isin(engines)]
    candidate=metrics[metrics.rule.eq(MODELS[1])&metrics.account.isin(jobs.account)&metrics.fee_case.eq('标准费用')]
    m=pd.concat([pd.DataFrame(results),ref,candidate],ignore_index=True);assert not m.duplicated(['pool','rule','account','fee_case']).any()
    m.to_csv(OUT/'half_control_and_adverse_execution.csv',index=False);pd.concat(curves).to_parquet(OUT/'extra_execution_nav.parquet',index=False);print('RISK_EXECUTION_READY',len(results),flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
