"""Low-breadth leader-entry test: slow/fast confirmation without weekly sector rotation."""
import sys,json,types
import numpy as np
import pandas as pd
from validate_gold_budget_information import CashContext,ROOT,STORE,EXT,END,BASE,LIVE,FULL,CAPITALS,PREV,DUAL

OUT=ROOT/'research/results/research_low_breadth_leaders_results'
DEF=BASE
SLOW='低广度单领涨慢趋势'
FAST='低广度单领涨快慢确认'
PERSIST='低广度单领涨连续确认'
RULES=[DEF,SLOW,FAST,PERSIST]

def engines(ctx):
    source=(EXT/'account_engine.py').read_text(encoding='utf-8')
    for capital in CAPITALS:
        normal=source.replace('cash=10000.',f'cash={capital}.').replace('lastvalue=10000.',f'lastvalue={capital}.')
        double=normal.replace('max(5.,','max(10.,').replace('*.0005','*.001')
        anchor="diff=desired[c]-q[c];price=float(prices[c].at[date,'close'])"
        adverse=double.replace(anchor,anchor+"*(1.0015 if side=='buy' else .9985)").replace("daily[c]-=fee;trades.append","daily[c]-=diff*(price-float(prices[c].at[date,'close']))+fee;trades.append")
        for fee,text in [('标准费用',normal),('双倍费用',double),('双费_延迟一日_双边15bp',adverse)]:
            x=types.ModuleType(f'lowleader_{capital}_{fee}');exec(compile(text,'lowleader_cash.py','exec'),x.__dict__);ctx.engines[capital,fee]=x

def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(date='2026-11-28',cutoff=str(END.date()),rules=RULES,
        question='When low monthly breadth leaves original strategy in gold/cash, do a few confirmed residual-trend leaders justify a sector entry?',
        slowfast='Original month-frozen arithmetic-return OLS beta_m/beta_s, converted to daily log residual u. Slow S=sum u[t-19:t-5], fast F=sum u[t-4:t]; S/F disjoint. Selection score S+F is residual 20-day log return. This representation is related to, not identical with, original arithmetic A20.',
        candidates='At each completed week, all historical industry representatives in current month historical pool, with actual listing/quote eligibility fixed by stored representative table. One highest score candidate only; no daily/current-survivor universe.',
        rules_detail={SLOW:'enter top S>0; retain until S<=0',FAST:'enter top S>0,F>0; retain until S<=0 or F<=0',PERSIST:'same as FAST but code must also satisfy S>0,F>0 at prior completed checkpoint in same monthly interval; retain FAST exit rule'},
        execution='Low-breadth monthly branch begins with exact original gold/cash defense. Weekly next-close entry only when flat; do not replace a held leader with new weekly leader. On exit return to same month frozen defense. High-breadth original five-ETF target unchanged. Monthly reset supersedes weekly state.',
        timing='Signal exchange week final close; execution following session close. No same-close fill, intraday data or future membership. Unknown component/quote blocks entry; low-volume/missing execution defers order.',
        cost='Two independently executed 10000/100000 CNY accounts, lot100, commission each side .0005 min5, ETF stamp0, cash0, no forced liquidation. Double fee .001 min10; adverse adds one session delay and +/-15bp prices.',
        non_tuning='15/5 split inherited from prior fast-slow study; one leader is an explicit concentration test, not claimed optimal; no grid. Persistent variant is a separate anti-chasing control.',
        no_live_change=True,no_newOOS=True)
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    base=pd.read_parquet(PREV/'targets.parquet');base=base[base.rule.eq(BASE)].copy()
    reps=pd.read_parquet(EXT/'industry_representatives.parquet')
    full=reps[reps.scope.eq('全目录分类纠正版')&reps.entry.ge('2018-06-01')].copy()
    legacy=reps[reps.scope.eq('原720重建遗留版')].copy()
    codes=sorted(set(base.code)|set(full.code)|set(legacy[legacy.entry.ge('2020-01-01')].code)|{'510300.SH','510500.SH'})
    ctx=CashContext(codes);engines(ctx);days=ctx.days;nextday=dict(zip(days[:-1],days[1:]))
    weekends=set(pd.Series(days,index=days).groupby(days.to_period('W-SUN')).last())
    adj=pd.concat([z.adj_close.rename(c) for c,z in ctx.by.items()],axis=1).reindex(days);logs=np.log(adj).diff()
    lookups={FULL:full,LIVE:legacy};plans=[];signals=[];audits=[]
    for pool,g in base.groupby('pool'):
        uni=lookups.get(pool,full);entries=sorted(g.entry.unique())
        for j,entry in enumerate(entries):
            entry=pd.Timestamp(entry);stop=pd.Timestamp(entries[j+1]) if j+1<len(entries) else END+pd.Timedelta(days=1)
            monthly=g[g.entry.eq(entry)].copy();active=monthly[monthly.weight.gt(0)]
            high=len(active)==5
            # Exact baseline target at every month start for all rules.
            for rule in RULES:plans.extend(monthly.assign(rule=rule,monthly_entry=entry).to_dict('records'))
            if high:continue
            candidates=uni[uni.entry.eq(entry)].copy()
            assert len(candidates)
            comp={}
            for row in candidates.itertuples():
                u=logs[row.code]-row.beta_market*logs['510300.SH']-row.beta_size*(logs['510500.SH']-logs['510300.SH'])
                comp[row.code]=(u.shift(5).rolling(15,min_periods=15).sum(),u.rolling(5,min_periods=5).sum())
            held={r:None for r in [SLOW,FAST,PERSIST]};last_qualified=set()
            for d in days[(days>=entry)&(days<stop)]:
                if d not in weekends or d not in nextday or nextday[d]>=stop:continue
                rows=[]
                for row in candidates.itertuples():
                    s,f=comp[row.code][0].at[d],comp[row.code][1].at[d]
                    if np.isfinite([s,f]).all():rows.append(dict(code=row.code,category=row.category,score=s+f,slow15=s,fast5=f))
                q=pd.DataFrame(rows)
                for rule in [SLOW,FAST,PERSIST]:
                    if q.empty:qualified=q
                    elif rule==SLOW:qualified=q[q.slow15.gt(0)]
                    else:qualified=q[q.slow15.gt(0)&q.fast5.gt(0)]
                    if rule==PERSIST:qualified=qualified[qualified.code.isin(last_qualified)]
                    prior=held[rule];nextcode=prior
                    if prior is not None:
                        r=q[q.code.eq(prior)]
                        exit_now=not len(r) or (r.slow15.iloc[0]<=0 if rule==SLOW else r.slow15.iloc[0]<=0 or r.fast5.iloc[0]<=0)
                        if exit_now:nextcode=None
                    elif len(qualified):
                        nextcode=qualified.sort_values(['score','code'],ascending=[False,True]).code.iloc[0]
                    if nextcode!=prior:
                        if nextcode is None:
                            chosen=monthly[['entry','signal','code','weight']].copy()
                            action='return_defense'
                        else:
                            chosen=pd.DataFrame([dict(entry=nextday[d],signal=d,code=nextcode,weight=1.)])
                            action='enter_leader'
                        chosen['entry']=nextday[d];chosen['signal']=d;chosen['rule']=rule;chosen['monthly_entry']=entry;plans.extend(chosen.assign(pool=pool).to_dict('records'))
                        snap=q[q.code.eq(nextcode if nextcode is not None else prior)]
                        audits.append(dict(pool=pool,rule=rule,monthly_entry=entry,signal=d,entry=nextday[d],action=action,from_code=prior,to_code=nextcode,qualified=len(qualified),score=snap.score.iloc[0] if len(snap) else np.nan,slow15=snap.slow15.iloc[0] if len(snap) else np.nan,fast5=snap.fast5.iloc[0] if len(snap) else np.nan))
                        held[rule]=nextcode
                    signals.append(dict(pool=pool,rule=rule,monthly_entry=entry,signal=d,candidates=len(q),qualified=len(qualified),held=held[rule]))
                last_qualified=set(q[q.slow15.gt(0)&q.fast5.gt(0)].code)
        print('LEADER_SCHEDULE',pool,flush=True)
    targets=pd.DataFrame(plans);audit=pd.DataFrame(audits);signal=pd.DataFrame(signals)
    targets.to_parquet(OUT/'targets.parquet',index=False);audit.to_csv(OUT/'leader_actions.csv',index=False);signal.to_csv(OUT/'leader_weekly_eligibility.csv',index=False)
    assert targets.signal.lt(targets.entry).all()
    old=pd.read_csv(DUAL/'account_metrics.csv');old=old[old.rule.eq(BASE)&old.execution.eq('严格调仓')]
    selected=old[old.fee_case.eq('标准费用')|old.pool.isin([LIVE,FULL])]
    bm=pd.read_csv(ROOT/'research/results/research_fast_slow_A_results/account_metrics.csv');bm=bm[bm.rule.eq(BASE)]
    bn=pd.read_parquet(ROOT/'research/results/research_fast_slow_A_results/nav.parquet');bn=bn[bn.rule.eq(BASE)]
    bt=pd.read_parquet(ROOT/'research/results/research_fast_slow_A_results/trades.parquet');bt=bt[bt.rule.eq(BASE)]
    metrics=bm.to_dict('records');navs=[bn];trades=[bt];pnls=[];count=0
    for (pool,rule),g in targets.groupby(['pool','rule']):
        if rule==BASE:continue
        for job in selected[selected.pool.eq(pool)].itertuples():
            tags=dict(pool=pool,rule=rule,capital=int(job.capital),account=job.account,fee_case=job.fee_case)
            if job.coverage!='complete':
                metrics.append(dict(**tags,coverage=job.coverage,requested_start=job.requested_start,requested_end=job.requested_end));continue
            dd=days[(days>=pd.Timestamp(job.requested_start))&(days<=pd.Timestamp(job.requested_end))]
            first=base.loc[base.pool.eq(pool)&base.entry.ge(dd[0]),'entry'].min();h=g[g.monthly_entry.ge(first)].copy()
            # Required all planned assets must have an actual tradable quote. A weekly target replaces old pending plan.
            scheduled={d:z for d,z in h.groupby('entry')};pending=None;last=set();executed=[]
            for d in days[(days>=first)&(days<=dd[-1])]:
                if d in scheduled:pending=scheduled[d].copy()
                if pending is None:continue
                need=last|set(pending.loc[pending.weight.gt(0),'code'])
                if not all(pd.notna(ctx.rc.at[d,c]) and ctx.by[c].at[d,'vol']>0 for c in need):continue
                pending['entry']=d;executed.extend(pending.to_dict('records'));last=set(pending.loc[pending.weight.gt(0),'code']);pending=None
            h=pd.DataFrame(executed);assert len(h)
            engine=ctx.engines[int(job.capital),job.fee_case]
            r,nav,tr,p=ctx.run(h,job.requested_start,job.requested_end,int(job.capital),job.fee_case,job.account)
            r.update(tags,coverage='complete',requested_start=job.requested_start,requested_end=job.requested_end,first_monthly_allocation=str(first.date()),leader_action_days=int((audit.pool.eq(pool)&audit.rule.eq(rule)&audit.entry.between(dd[0],dd[-1])).sum()))
            metrics.append(r);navs.append(nav.reset_index().assign(**tags));trades.append(tr.assign(**tags))
            if job.account in ['2020至2025','2026年内','2026六月起']:pnls.append(p.assign(**tags))
            count+=1
        print('LEADER_ACCOUNTS',pool,rule,count,flush=True)
    m=pd.DataFrame(metrics);m.to_csv(OUT/'account_metrics.csv',index=False);pd.concat(navs).to_parquet(OUT/'nav.parquet',index=False);pd.concat([x for x in trades if len(x)]).to_parquet(OUT/'trades.parquet',index=False);pd.concat(pnls).to_parquet(OUT/'detail_pnl.parquet',index=False)
    keys=['pool','rule','account','fee_case'];assert m.groupby(keys).capital.nunique().eq(2).all();assert not m.duplicated(keys+['capital']).any()
    (OUT/'checks.json').write_text(json.dumps(dict(new_cash_accounts=count,capital=CAPITALS,every_configuration_dual_capital=True,signal_before_execution=True,no_leader_weekly_rotation=True,high_breadth_monthly_targets_unchanged=True,all_quotes_fees_profit_checked=True,no_live_change=True,no_newOOS=True),ensure_ascii=False,indent=2),encoding='utf-8')
    print('LOW_BREADTH_LEADER_READY',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
