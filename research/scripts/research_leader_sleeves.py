"""Replay frozen sector entries with partial allocations and a matched runner-up."""
import sys
import pandas as pd
from validate_gold_budget_information import CashContext,ROOT,BASE,LIVE,FULL,END
from research_low_breadth_leaders import OUT as PRIOR,PERSIST

OUT=ROOT/'research/results/research_leader_sleeves_results'

def main():
    OUT.mkdir(exist_ok=True)
    t=pd.read_parquet(PRIOR/'targets.parquet')
    t=t[t.pool.isin([LIVE,FULL]) & t.rule.isin([BASE,PERSIST])]
    f=pd.read_parquet(ROOT/'research/results/research_fast_slow_A_results/weekly_components.parquet')
    alternatives={}
    for month,g in f.groupby('month_entry'):
        previous=set()
        for signal,z in g.groupby('signal'):
            current=z[z.slow15.gt(0)&z.fast5.gt(0)].copy()
            current['score']=current.slow15+current.fast5
            alternatives[month,signal]=list(current[current.code.isin(previous)].sort_values(['score','code'],ascending=[False,True]).code)
            previous=set(current.code)
    plans=[]; audit=[]
    for pool,g in t.groupby('pool'):
        base=g[g.rule.eq(BASE)]
        schedules={name:[] for name in ['行业10%','行业20%','行业20%跳过六月首笔']}
        if pool==FULL:schedules.update({'配对第一20%':[],'配对第二20%':[]})
        for month,z in g[g.rule.eq(PERSIST)].groupby('monthly_entry'):
            defense=base[base.entry.eq(month)]
            alt=None; skip=False
            for entry,h in z.groupby('entry'):
                leader=entry!=month and len(h)==1 and h.weight.iloc[0]==1 and h.code.iloc[0] not in set(defense.code)
                signal=h.signal.iloc[0]
                if leader:
                    code=h.code.iloc[0]
                    skip=(month==pd.Timestamp('2026-06-01'))
                    candidates=alternatives.get((month,signal),[])
                    alt=next((c for c in candidates if c!=code),None)
                    audit.append(dict(pool=pool,month=month,entry=entry,signal=signal,leader=code,runner_up=alt if pool==FULL else None))
                for name,rows in schedules.items():
                    use=leader and not (name.endswith('首笔') and skip) and not (name.startswith('配对') and alt is None)
                    if entry!=month and name.startswith('配对') and alt is None: continue
                    if entry!=month and name.endswith('首笔') and skip: continue
                    if use:
                        weight=.1 if name=='行业10%' else .2
                        target=defense[defense.weight.gt(0)].assign(weight=lambda x:x.weight*(1-weight))
                        target=pd.concat([target,h.assign(code=alt if name.startswith('配对第二') else code,weight=weight)])
                    else:target=h
                    rows.append(target.assign(entry=entry,signal=signal,monthly_entry=month,rule=name))
        plans.extend(pd.concat(rows) for rows in schedules.values())
    targets=pd.concat(plans,ignore_index=True)
    assert targets.signal.lt(targets.entry).all()
    assert targets.groupby(['pool','rule','entry']).weight.sum().le(1.000001).all()
    targets.to_parquet(OUT/'targets.parquet',index=False)
    pd.DataFrame(audit).to_csv(OUT/'entry_audit.csv',index=False)
    ctx=CashContext(sorted(set(targets.code)))
    jobs=pd.read_csv(PRIOR/'account_metrics.csv')
    jobs=jobs[jobs.rule.eq(BASE)&jobs.pool.isin([LIVE,FULL])]
    results=[]; curves=[]; orders=[]
    for (pool,rule),g in targets.groupby(['pool','rule']):
        cache={}
        for j in jobs[jobs.pool.eq(pool)].itertuples():
            tags=dict(pool=pool,rule=rule,account=j.account,capital=j.capital,fee_case=j.fee_case,coverage=j.coverage,requested_start=j.requested_start,requested_end=j.requested_end)
            if j.coverage!='complete':
                results.append(tags)
                continue
            first=g.loc[g.monthly_entry.ge(pd.Timestamp(j.requested_start)),'monthly_entry'].min()
            key=(j.requested_start,j.requested_end,j.capital,j.fee_case)
            if key not in cache:
                cache[key]=ctx.run(g[g.monthly_entry.ge(first)],j.requested_start,j.requested_end,j.capital,j.fee_case,j.account)
            r,n,tr,_=cache[key]
            results.append(dict(r,**{k:v for k,v in tags.items() if k not in r},baseline_return=j.net_return,increment=r['net_return']-j.net_return))
            results[-1]['account']=j.account
            if j.account in ['共同2020起连续','2026六月起'] and j.fee_case=='标准费用':
                curves.append(n.reset_index().assign(**tags))
                if len(tr):orders.append(tr.assign(**tags))
        print(pool,rule,len(results),flush=True)
        pd.DataFrame(results).to_csv(OUT/'account_metrics.csv',index=False)
    m=pd.DataFrame(results)
    assert m.groupby(['pool','rule','account','fee_case']).capital.nunique().eq(2).all()
    pd.concat(curves).to_parquet(OUT/'nav.parquet',index=False)
    pd.concat(orders).to_parquet(OUT/'trades.parquet',index=False)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
