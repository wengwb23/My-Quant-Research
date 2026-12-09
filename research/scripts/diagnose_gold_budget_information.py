"""Exact cyclic-budget cash diagnostics and paired-month block uncertainty."""
import sys,json
import numpy as np
import pandas as pd
from validate_gold_budget_information import ROOT,STORE,OUT,END,BASE,DYN,AVG,HALF,PURE,LIVE,FULL,CAPITALS,CashContext

def cyclic():
    t=pd.read_parquet(OUT/'targets.parquet');cat=pd.read_parquet(STORE/'catalog.parquet');gold=set(cat.loc[cat.name.str.contains('黄金ETF|上海金ETF',na=False),'ts_code']);ctx=CashContext(sorted(set(t.code)|{'510300.SH'}));rows=[];audit=[]
    for pool,start,stop,label in [(LIVE,'2020-01-01','2025-12-31','旧共同2020至2025'),(FULL,'2020-01-01','2025-12-31','旧共同2020至2025'),(PURE,'2014-06-03','2025-12-31','独立黄金历史至2025')]:
        b=t[t.pool.eq(pool)&t.rule.eq(BASE)&t.entry.between(start,stop)].copy();d=t[t.pool.eq(pool)&t.rule.eq(DYN)&t.entry.between(start,stop)].copy();ge=b[b.code.isin(gold)&b.weight.gt(0)].entry.sort_values().unique();budgets=np.array([float(d.loc[d.entry.eq(e),'weight'].sum()/b.loc[b.entry.eq(e),'weight'].sum()) for e in ge]);assert len(budgets)
        for shift in range(len(budgets)):
            shifted=np.roll(budgets,shift);assert np.isclose(shifted.mean(),budgets.mean());plan=b.copy()
            for entry,c in zip(ge,shifted):plan.loc[plan.entry.eq(entry),'weight']*=c
            if shift==0:pd.testing.assert_frame_equal(plan[['entry','code','weight']].reset_index(drop=True),d[['entry','code','weight']].reset_index(drop=True))
            for capital in CAPITALS:
                r,_,_,_=ctx.run(plan,start,stop,capital,'标准费用',label);r.update(pool=pool,diagnostic='黄金名义预算循环移位',shift=shift,gold_months=len(budgets),mean_gold_budget=float(budgets.mean()),sample_start=start,sample_end=stop);rows.append(r)
        audit.append(dict(pool=pool,gold_months=len(budgets),unique_budget_values=len(np.unique(np.round(budgets,10))),reductions=int((budgets<1-1e-10).sum()),preserved_mean=float(budgets.mean())))
        print('GOLD_CYCLIC_DIAGNOSTIC',pool,'shifts',len(budgets),'accounts',len(rows),flush=True)
    m=pd.DataFrame(rows);m.to_csv(OUT/'cyclic_cash_accounts.csv',index=False);pd.DataFrame(audit).to_csv(OUT/'cyclic_budget_counts.csv',index=False);ranks=[]
    for (pool,capital),g in m.groupby(['pool','capital']):
        original=g[g['shift'].eq(0)].iloc[0];rr=g.net_return.to_numpy();dd=g.max_drawdown.to_numpy();ties=np.isclose(rr,original.net_return,atol=1e-12,rtol=1e-12);dties=np.isclose(dd,original.max_drawdown,atol=1e-12,rtol=1e-12)
        ranks.append(dict(pool=pool,capital=capital,shifts=len(g),original_net_return=original.net_return,cyclic_median_net_return=float(np.median(rr)),net_return_rank=float((((rr<original.net_return)&~ties).sum()+.5*ties.sum())/len(g)),original_max_drawdown=original.max_drawdown,drawdown_rank=float((((dd<original.max_drawdown)&~dties).sum()+.5*dties.sum())/len(g))))
    pd.DataFrame(ranks).to_csv(OUT/'cyclic_conditional_ranks.csv',index=False)
    (OUT/'cyclic_protocol.json').write_text(json.dumps(dict(type='Posthoc conditionalcounterfactual,not executablecausal strategy',scope='Old2025or earlier only;same Gold entry dates/ETF, same industry targets;cycle ONLY gold budgets in eligiblegoldmonth order;mean nominal budget preserved,realizedrisk/capital-weightedexposure notmatched',capitals=CAPITALS,market_samples_not_independent=True,no_hypothesis_significance_claim=True),indent=2),encoding='utf-8')

def bootstrap():
    n=pd.read_parquet(OUT/'nav.parquet');m=pd.read_csv(OUT/'account_metrics.csv');rng=np.random.default_rng(20261127);samples=[(LIVE,'2020至2025'),(LIVE,'共同2020起连续'),(FULL,'2020至2025'),(FULL,'共同2020起连续'),(PURE,'历史截至2025'),(PURE,'可得起点连续'),(PURE,'早期2014至2018')];rows=[];monthly=[]
    for pool,label in samples:
        for capital in CAPITALS:
            series={}
            for rule in [BASE,DYN,AVG,HALF]:
                g=n[n.pool.eq(pool)&n.rule.eq(rule)&n.capital.eq(capital)&n.account.eq(label)&n.fee_case.eq('标准费用')].sort_values('date')
                assert len(g),(pool,label,capital,rule);s=g.set_index('date').value.groupby(g.date.dt.to_period('M').to_numpy()).last();r=s/pd.concat([pd.Series([capital],index=[s.index[0]]),s.iloc[:-1].set_axis(s.index[1:])])-1
                assert np.isclose(np.prod(1+r),s.iloc[-1]/capital);series[rule]=r
            aligned=pd.DataFrame(series);assert aligned.notna().all().all()
            for against in [AVG,HALF,BASE]:
                d=np.log1p(aligned[DYN])-np.log1p(aligned[against]);point=float(np.expm1(12*d.mean()));observed_relative=float(np.expm1(d.sum()))
                monthly.extend(dict(pool=pool,capital=capital,account=label,against=against,month=str(month),paired_log_return_difference=float(value)) for month,value in d.items())
                for block in [1,3,6]:
                    starts=rng.integers(0,len(d),size=(1999,int(np.ceil(len(d)/block))));indices=(starts[:,:,None]+np.arange(block)[None,None,:])%len(d);indices=indices.reshape(1999,-1)[:,:len(d)];boot=np.expm1(12*d.to_numpy()[indices].mean(axis=1));lo,hi=np.quantile(boot,[.025,.975])
                    rows.append(dict(pool=pool,capital=capital,account=label,against=against,months=len(d),block_months=block,trials=1999,observed_relative_terminal_wealth=observed_relative,annualized_relative_loggrowth_point=point,conditional_lower=float(lo),conditional_upper=float(hi),interval_includes_zero=bool(lo<=0<=hi),nonzero_paired_months=int(d.abs().gt(1e-12).sum())))
    pd.DataFrame(rows).to_csv(OUT/'paired_month_bootstrap.csv',index=False);pd.DataFrame(monthly).to_csv(OUT/'paired_month_differences.csv',index=False)
    (OUT/'bootstrap_protocol.json').write_text(json.dumps(dict(seed=20261127,trials=1999,block_months=[1,3,6],paired='same monthly indices across realized actualfee cashreturns;includes firstmonth buildfees via initialcapital anchor',statistic='exp(12*mean(log(1+rDynamic)-log(1+rControl)))-1;relativewealthgrowth not OLSalpha',limits='Conditional resampling of realizedreturns,doesnotrerun share/fee/path memory;not new executablebacktest,not untouchedOOS orcausal futureconfidence;all block choices reported'),indent=2),encoding='utf-8');print('GOLD_INFORMATION_BOOTSTRAP_READY',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    if '--bootstrap' in sys.argv:bootstrap()
    else:cyclic()
