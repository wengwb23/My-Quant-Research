"""Frozen monthly selection, separate daily/weekly exit and gold-refresh experiments."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from validate_gold_budget_information import CashContext,ROOT,STORE,END,BASE,LIVE,FULL,CAPITALS,DUAL,PREV

OUT=ROOT/'research/results/research_multiscale_execution_results'
RULES=[BASE,'周复核提前退出','日复核提前退出','周复核黄金切换','日复核黄金切换']

def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(cutoff=str(END.date()),date='2026-11-27',
        hypothesis='Monthly sector selection is slow; test faster execution separately, not faster reranking.',
        rules=RULES,exit='Original monthly stock or gold targets remain. At completed week/daily close, exit each still-active monthly stock if adjusted R20<=0, or gold if R20/R60 not both positive. Hold proceeds as cash until next monthly allocation; other actual shares untouched.',
        goldrefresh='Only low-breadth monthly branch: freeze most-liquid eligible spotgold at monthly signal, re-evaluate original R20>0 and R60>0 weekly/daily; change target only on gold/cash state transition; monthly high-breadth stock targets untouched.',
        observation='Next trading close, never signal close. Weekly exchange last session W-SUN, including holiday-shortened weeks. No intraday/minute evidence.',
        start='Every account starts cash, waits for its first scheduled monthly allocation. No inherited intramonth state. Monthly windows/weights unchanged; no500filter, no dynamicgoldriskcap.',
        cost='Two independent capitals10000/100000,lot100;eachside.0005 minimum5,ETFstamp0;cashinterest0;no terminal liquidation. Doublecost .001 minimum10; adverse additionally one trading session delay and buy+15bp/sell-15bp.',
        scope='Five inherited historical pools including actualarchive, expanded catalog, three fixed cohorts. Monthly universe and representatives frozen; not daily reconstitution of all ETF candidates.',
        exclusions='Unknown required return endpoints block new gold entry, not interpreted as zero. Exit unknown endpoints do not force liquidation. Missing execution quote/zero volume defers relevant order.',
        no_live_change=True,no_newOOS=True,selection='Exploratory candidates selected before this run; old history already repeatedly examined, not untouched out-of-sample.')
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    source=pd.read_parquet(PREV/'targets.parquet')
    base=source[source.rule.eq(BASE)].copy()
    cat=pd.read_parquet(STORE/'catalog.parquet')
    gold=cat[cat.name.str.contains('黄金ETF|上海金ETF',na=False)].copy()
    codes=sorted(set(base.code)|set(gold.ts_code)|{'510300.SH'})
    ctx=CashContext(codes);days=ctx.days
    adj=pd.concat([z.adj_close.rename(c) for c,z in ctx.by.items()],axis=1).reindex(days)
    r20=adj/adj.shift(20)-1;r60=adj/adj.shift(60)-1
    weekends=set(pd.Series(days,index=days).groupby(days.to_period('W-SUN')).last())
    nextday=dict(zip(days[:-1],days[1:]))
    months={};gold_audit=[]
    for signal in sorted(base.signal.unique()):
        signal=pd.Timestamp(signal);i=days.get_loc(signal);eligible=[]
        for row in gold.itertuples():
            listed=pd.to_datetime(row.list_date,errors='coerce');ended=pd.to_datetime(row.delist_date,errors='coerce')
            q=ctx.by[row.ts_code].reindex(days[i-19:i+1])
            if pd.isna(listed) or listed>signal or (pd.notna(ended) and ended<=signal):continue
            if not (q.close.notna()&q.vol.gt(0)).all():continue
            eligible.append((float(q.amount.mean()),row.ts_code))
        assert eligible
        code=sorted(eligible,key=lambda a:(-a[0],a[1]))[0][1];months[signal]=code
        gold_audit.append(dict(signal=signal,gold=code,eligible=len(eligible)))
    pd.DataFrame(gold_audit).to_csv(OUT/'gold_monthly_representatives.csv',index=False)
    targets=[];exitrows=[];stateaudit=[]
    for pool,g in base.groupby('pool'):
        entries=sorted(g.entry.unique())
        for j,entry in enumerate(entries):
            entry=pd.Timestamp(entry);stop=pd.Timestamp(entries[j+1]) if j+1<len(entries) else END+pd.Timedelta(days=1)
            z=g[g.entry.eq(entry)].copy();signal=z.signal.iloc[0];gc=months[signal]
            active=z[z.weight.gt(0)];isstock=bool(len(active) and not active.code.isin(gold.ts_code).all())
            if len(active) and not isstock:assert active.code.eq(gc).all()
            for rule in RULES:
                targets.extend(z.assign(rule=rule,monthly_entry=entry).to_dict('records'))
                if rule==BASE:continue
                weekly=rule.startswith('周');refresh='黄金切换' in rule
                state=bool(len(active));alive=set(active.code)
                for d in days[(days>=entry)&(days<stop)]:
                    if d not in nextday or nextday[d]>=stop or (weekly and d not in weekends):continue
                    execution=nextday[d]
                    if refresh:
                        if isstock:continue
                        a,b=r20.at[d,gc],r60.at[d,gc];known=bool(np.isfinite([a,b]).all())
                        desired=bool(known and a>0 and b>0)
                        if not known:continue
                        if desired!=state:
                            targets.append(dict(pool=pool,rule=rule,entry=execution,signal=d,code=gc,weight=float(desired),monthly_entry=entry))
                            stateaudit.append(dict(pool=pool,rule=rule,signal=d,entry=execution,monthly_entry=entry,code=gc,action='gold_entry' if desired else 'gold_exit',R20=a,R60=b))
                            state=desired
                    else:
                        for c in sorted(alive.copy()):
                            a=r20.at[d,c];b=r60.at[d,c]
                            known=bool(np.isfinite(a) and (isstock or np.isfinite(b)))
                            leave=known and (a<=0 if isstock else not (a>0 and b>0))
                            if leave:
                                exitrows.append(dict(pool=pool,rule=rule,signal=d,entry=execution,monthly_entry=entry,code=c,R20=a,R60=b))
                                alive.remove(c)
        print('SCHEDULE',pool,flush=True)
    t=pd.DataFrame(targets);ex=pd.DataFrame(exitrows);audit=pd.DataFrame(stateaudit)
    assert t.signal.lt(t.entry).all() and ex.signal.lt(ex.entry).all()
    t.to_parquet(OUT/'targets.parquet',index=False);ex.to_csv(OUT/'early_exit_signals.csv',index=False);audit.to_csv(OUT/'gold_switch_signals.csv',index=False)
    old=pd.read_csv(DUAL/'account_metrics.csv')
    old=old[old.rule.eq(BASE)&old.execution.eq('严格调仓')].copy()
    # Same interval menu for every candidate. Reuse baseline only, never scale equity paths.
    allowed=['2010请求','近五年','近三年','近一年','2020至2025','2026年内','六月起']
    print('AVAILABLE_ACCOUNTS',sorted(old.account.unique()),flush=True)
    selected=old[(old.fee_case.eq('标准费用'))|old.pool.isin([LIVE,FULL])]
    results=[];navs=[];trades=[];counts=0;deferred=[];corporate_unknown=[]
    for (pool,rule),g in t.groupby(['pool','rule'],sort=False):
        jobs=selected[selected.pool.eq(pool)]
        for job in jobs.itertuples():
            tags=dict(pool=pool,rule=rule,capital=int(job.capital),account=job.account,fee_case=job.fee_case)
            if job.coverage!='complete':
                results.append(dict(**tags,coverage=job.coverage,requested_start=job.requested_start,requested_end=job.requested_end));continue
            start=pd.Timestamp(job.requested_start);stop=pd.Timestamp(job.requested_end)
            dd=days[(days>=start)&(days<=stop)]
            first=base.loc[base.pool.eq(pool)&base.entry.ge(dd[0]),'entry'].min()
            gg=g[g.monthly_entry.ge(first)].copy()
            e=ex[ex.pool.eq(pool)&ex.rule.eq(rule)&ex.monthly_entry.ge(first)&ex.entry.between(dd[0],dd[-1])].copy()
            # All intended active old/new targets must have real tradable quotations.
            scheduled={d:z for d,z in gg.groupby('entry')};pending=None;last=set();plans=[]
            for d in days[(days>=first)&(days<=stop)]:
                if d in scheduled:pending=scheduled[d].copy()
                if pending is None:continue
                needed=last|set(pending.loc[pending.weight.gt(0),'code'])
                ok=all(pd.notna(ctx.rc.at[d,c]) and ctx.by[c].at[d,'vol']>0 for c in needed)
                if not ok:deferred.append(dict(**tags,date=d,kind='target'));continue
                pending['entry']=d;plans.extend(pending.to_dict('records'))
                last=set(pending.loc[pending.weight.gt(0),'code']);pending=None
            gg=pd.DataFrame(plans);assert len(gg)
            early={}
            for row in e.itertuples():
                due=row.entry
                if job.fee_case.startswith('双费_'):due=nextday.get(due,END+pd.Timedelta(days=1))
                while due<=stop and (pd.isna(ctx.rc.at[due,row.code]) or ctx.by[row.code].at[due,'vol']<=0):
                    deferred.append(dict(**tags,date=due,kind='exit',code=row.code));due=nextday.get(due,END+pd.Timedelta(days=1))
                # New monthly allocation supersedes an expired old exit.
                nextmonthly=base.loc[base.pool.eq(pool)&base.entry.gt(row.monthly_entry),'entry'].min()
                if due<=stop and (pd.isna(nextmonthly) or due<nextmonthly):early.setdefault(due,[]).append(row.code)
            engine=ctx.engines[int(job.capital),job.fee_case];original=engine.ledger;positions=[]
            def capture(*args,**kwargs):
                v=original(*args,**kwargs,early_exits=early);positions.append(v[3]);return v
            engine.ledger=capture
            try:r,nav,tr,p=ctx.run(gg,start,stop,int(job.capital),job.fee_case,job.account)
            finally:engine.ledger=original
            # Validate adjustment events only when a position existed before that session.
            pos=positions[0]
            if len(pos):
                from research_etf_frozen_validation import SPLITS
                for c,h in pos.groupby('code'):
                    held=set(h.date);z=ctx.by[c]
                    for d in z.index[z.adj_factor.diff().abs().gt(1e-9)&z.index.isin(dd)]:
                        loc=days.get_loc(d)
                        if loc and days[loc-1] in held:
                            known=(c,d.strftime('%Y%m%d')) in SPLITS or ((ctx.div.ts_code.eq(c))&ctx.div.ex_date.eq(d)).any()
                            if not known:corporate_unknown.append(dict(**tags,date=d,code=c))
            counts+=1
            r.update(tags,coverage='complete',requested_start=job.requested_start,requested_end=job.requested_end,first_monthly_allocation=str(first.date()),early_exit_days=len(early))
            results.append(r)
            # Full per-day accounts for all scenarios; detail PnL already reconciled in CashContext.
            navs.append(nav.reset_index().assign(**tags));trades.append(tr.assign(**tags))
            if rule==BASE:
                assert np.isclose(r['final'],job.final,atol=1e-6),(tags,r['final'],job.final)
        pd.DataFrame(results).to_csv(OUT/'account_metrics.csv',index=False)
        print('ACCOUNTS',pool,rule,counts,flush=True)
    m=pd.DataFrame(results);n=pd.concat(navs);tr=pd.concat([z for z in trades if len(z)])
    n.to_parquet(OUT/'nav.parquet',index=False);tr.to_parquet(OUT/'trades.parquet',index=False)
    pd.DataFrame(deferred).to_csv(OUT/'execution_deferrals.csv',index=False)
    pd.DataFrame(corporate_unknown).to_csv(OUT/'unknown_corporate_actions.csv',index=False)
    assert not corporate_unknown,corporate_unknown[:3]
    keys=['pool','rule','account','fee_case'];assert m.groupby(keys).capital.nunique().eq(2).all()
    assert not m.duplicated(keys+['capital']).any()
    checks=dict(unique_account_runs=counts,independent_capitals=CAPITALS,every_scenario_two_capitals=True,all_monthly_baselines_exactly_reproduced=True,all_profit_fees_quotes_checked=True,all_held_corporate_actions_explained=True,signals_strictly_before_execution=True,no_live_change=True,no_newOOS=True)
    (OUT/'checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
    print('MULTISCALE_ACCOUNTS_READY',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
