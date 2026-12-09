"""Nine frozen combinations of monthly defense and weekly exit intensity."""
import sys
import numpy as np
import pandas as pd
from validate_gold_budget_information import CashContext,ROOT,PREV,DUAL,LIVE,FULL,BASE,END
from research_fast_slow_A import OUT as FAST, EXIT

OUT=ROOT/'research/results/research_exit_defense_combinations_results'
DEFENSES=['原广度择势',BASE,'仅黄金风险限仓']


def main():
    shape_test='--shape-gate' in sys.argv
    budget_test='--gold-budget-controls' in sys.argv
    downside_test='--gold-downside-budget' in sys.argv
    delay_test='--gold-entry-timing' in sys.argv
    gold_exit_test='--gold-exit-timing' in sys.argv
    blend_test='--gold-low-blend' in sys.argv
    relative_test='--relative-gold' in sys.argv or blend_test
    output=ROOT/'research/results/research_gold_downside_budget_results' if downside_test else ROOT/'research/results/research_gold_budget_exit_controls_results' if budget_test else ROOT/'research/results/research_gold_exit_timing_results' if gold_exit_test else ROOT/'research/results/research_gold_entry_timing_results' if delay_test else ROOT/'research/results/research_gold_low_blend_results' if blend_test else ROOT/'research/results/research_relative_gold_results' if relative_test else (
        ROOT/'research/results/research_exit_shape_gate_results' if shape_test else OUT)
    output.mkdir(exist_ok=True)
    targets=pd.read_parquet(PREV/'targets.parquet')
    targets=targets[targets.pool.isin([LIVE,FULL])&targets.rule.isin(DEFENSES)]
    events=pd.read_csv(FAST/'weekly_actions.csv',parse_dates=['monthly_entry','signal','entry'])
    events=events[events.rule.eq(EXIT)]
    jobs=pd.read_csv(DUAL/'account_metrics.csv')
    jobs=jobs[jobs.execution.eq('严格调仓')&jobs.pool.isin([LIVE,FULL])&jobs.rule.isin(DEFENSES)]
    if shape_test:
        targets=targets[targets.pool.eq(LIVE)&targets.rule.eq(BASE)]
        jobs=jobs[jobs.pool.eq(LIVE)&jobs.rule.eq(BASE)]
        shapes=pd.read_csv(ROOT/'research/results/diagnose_archived_exit_shapes_results/events.csv',
                           parse_dates=['month','signal'])
        keys=['monthly_entry','signal','code']
        events=events[events.pool.eq(LIVE)].merge(
            shapes.rename(columns={'month':'monthly_entry'})[keys+['market_median','loss_concentration']],
            on=keys,how='left',validate='one_to_one')
        events['gate']=events.market_median.ge(0)&events.loss_concentration.gt(.5)
        events.to_csv(output/'gate_audit.csv',index=False)
        events=events[events.gate]
    original_targets=targets
    codes=set(targets.code)
    expanded=None
    if relative_test:
        from validate_gold_budget_information import EXT
        expanded=pd.read_parquet(EXT/'industry_representatives.parquet')
        expanded=expanded[expanded.scope.eq('全目录分类纠正版')&expanded.entry.isin(targets.entry)]
        codes.update(expanded.code)
    ctx=CashContext(sorted(codes))
    if downside_test:
        cap=targets[targets.rule.eq(DEFENSES[2])].copy()
        full=targets[targets.rule.eq(BASE)&targets.weight.gt(0)]
        gold=full[full.groupby(['pool','entry']).code.transform('size').eq(1)]
        audit=[]
        for row in gold.itertuples():
            returns=ctx.by[row.code].adj_close.reindex(ctx.days).pct_change(fill_method=None).loc[:row.signal].tail(20)
            energy=returns.pow(2)
            valid=len(returns)==20 and returns.notna().all() and energy.sum()>0
            share=energy[returns.lt(0)].sum()/energy.sum() if valid else np.nan
            mask=cap.pool.eq(row.pool)&cap.entry.eq(row.entry)&cap.code.eq(row.code)
            assert mask.sum()==1
            old=cap.loc[mask,'weight'].iloc[0]
            if valid and share<=.5:cap.loc[mask,'weight']=1.
            audit.append(dict(pool=row.pool,entry=row.entry,signal=row.signal,code=row.code,
                              downside_share=share,original_budget=old,new_budget=cap.loc[mask,'weight'].iloc[0]))
        pd.DataFrame(audit).to_csv(output/'signal_audit.csv',index=False)
        targets=cap.assign(rule='仅下跌主导时限仓')
        jobs=jobs[jobs.rule.eq(BASE)].assign(rule='仅下跌主导时限仓')
    if budget_test:
        from validate_gold_budget_information import OUT as CONTROL, AVG, HALF
        controls=pd.read_parquet(CONTROL/'targets.parquet')
        controls=controls[controls.pool.isin([LIVE,FULL])&controls.rule.isin([AVG,HALF])]
        cap=targets[targets.rule.eq(DEFENSES[2])].copy()
        march=cap.entry.eq(pd.Timestamp('2026-03-02'))
        assert march.sum()==2 and cap.loc[march,'weight'].between(0,1,inclusive='neither').all()
        cap.loc[march,'weight']=1.
        cap['rule']='动态限仓但三月满仓'
        targets=pd.concat([controls,cap],ignore_index=True)
        reference=jobs[jobs.rule.eq(BASE)]
        jobs=pd.concat([reference.assign(rule=name) for name in targets.rule.unique()])
        targets.to_parquet(output/'targets.parquet',index=False)
    if delay_test or gold_exit_test:
        builder=gold_exit_timing_targets if gold_exit_test else gold_entry_timing_targets
        targets,audit=builder(targets,ctx)
        audit.to_csv(output/'signal_audit.csv',index=False)
        targets.to_parquet(output/'targets.parquet',index=False)
        reference=jobs[jobs.rule.eq(BASE)]
        jobs=pd.concat([reference.assign(rule=name) for name in targets.rule.unique()])
    if relative_test:
        targets,audit=relative_targets(targets,ctx,expanded,blend_test)
        audit.to_csv(output/'signal_audit.csv',index=False)
        targets.to_parquet(output/'targets.parquet',index=False)
        reference=jobs[jobs.rule.eq(BASE)]
        jobs=pd.concat([reference.assign(rule=name) for name in targets.rule.unique()])
    next_day=dict(zip(ctx.days[:-1],ctx.days[1:]))
    anchor='if c in desired:desired[c]=0'
    results=[]; curves=[]; gross_actions=[]
    for (pool,defense),g in targets.groupby(['pool','rule']):
        monthly=list(sorted(g.entry.unique()))
        stop_for=dict(zip(monthly,monthly[1:]+[END+pd.Timedelta(days=1)]))
        high=original_targets[original_targets.pool.eq(pool)&original_targets.rule.eq(BASE)&original_targets.weight.gt(0)]
        high=high[high.groupby('entry').code.transform('size').eq(5)]
        expected=set(zip(high.entry,high.code))
        actual=g[g.weight.gt(0)]
        harmonized=not expected.issubset(set(zip(actual.entry,actual.code)))
        if harmonized:
            assert defense==DEFENSES[0]
            g=pd.concat([g[~g.entry.isin(high.entry)],high.assign(rule=defense)])
        actions=events[events.pool.eq(pool)]
        assert all((a.monthly_entry,a.code) in expected for a in actions.itertuples())
        cohort=jobs[jobs.pool.eq(pool)&jobs.rule.eq(defense)]
        for fraction in ([1.] if shape_test or relative_test or delay_test or gold_exit_test or budget_test or downside_test else [0.,.5,1.]):
            cache={}
            for j in cohort.itertuples():
                tags=dict(pool=pool,defense=defense,exit_fraction=fraction,capital=j.capital,account=j.account,fee_case=j.fee_case,coverage=j.coverage,requested_start=j.requested_start,requested_end=j.requested_end,high_targets_harmonized=harmonized)
                if j.coverage!='complete':
                    results.append(tags)
                    continue
                start,stop=map(pd.Timestamp,[j.requested_start,j.requested_end])
                key=(start,stop,j.capital,j.fee_case)
                if fraction==0 and not harmonized:
                    results.append(dict(j._asdict(),**tags))
                    continue
                if key not in cache:
                    early={}
                    for a in actions.itertuples():
                        if fraction==0 or a.monthly_entry<start:continue
                        due=next_day.get(a.entry) if j.fee_case.startswith('双费_') else a.entry
                        if due is None or not start<=due<=stop or due>=stop_for[a.monthly_entry]:continue
                        assert pd.notna(ctx.rc.at[due,a.code]) and ctx.by[a.code].at[due,'vol']>0
                        early.setdefault(due,[]).append(a.code)
                    engine=ctx.engines[j.capital,j.fee_case]
                    original=engine.ledger
                    source=source_for(j.capital,j.fee_case)
                    assert source.count(anchor)==1
                    # Half sells whole lots rounded down. Full sells any remaining odd lot too.
                    replacement=anchor if fraction==1 else 'if c in desired:desired[c]=q[c]-(q[c]//200)*100'
                    scope={}
                    exec(compile(source.replace(anchor,replacement),'exit_combo_ledger.py','exec'),scope)
                    engine.ledger=lambda *args, **kw:scope['ledger'](*args,**kw,early_exits=early)
                    try:
                        eligible=g[g.monthly_entry.ge(start)] if delay_test or gold_exit_test else g
                        r,n,tr,_=ctx.run(eligible,start,stop,j.capital,j.fee_case,j.account)
                    finally:
                        engine.ledger=original
                    cache[key]=(r,n,tr)
                r,n,tr=cache[key]
                results.append({**r,**tags})
                if j.account=='共同2020起连续' and j.fee_case=='标准费用':
                    curves.append(n.reset_index().assign(**tags))
                    gross_actions.append(tr.assign(**tags))
            print(pool,defense,fraction,len(results),flush=True)
            if not shape_test:pd.DataFrame(results).to_csv(output/'account_metrics_in_progress.csv',index=False)
    result=pd.DataFrame(results)
    assert result.groupby(['pool','defense','exit_fraction','account','fee_case']).capital.nunique().eq(2).all()
    result.to_csv(output/'account_metrics.csv',index=False)
    pd.concat(curves).to_parquet(output/'nav.parquet',index=False)
    pd.concat(gross_actions).to_parquet(output/'trades.parquet',index=False)
    if shape_test or relative_test or delay_test or gold_exit_test or budget_test or downside_test:return
    check=pd.read_csv(FAST/'account_metrics.csv')
    keys=['pool','capital','account','fee_case']
    reference=check[check.rule.eq(EXIT)&check.coverage.eq('complete')]
    probe=result[result.defense.eq(BASE)&result.exit_fraction.eq(1)&result.coverage.eq('complete')]
    paired=probe.merge(reference,on=keys,validate='one_to_one')
    assert len(paired)==len(probe)
    assert np.allclose(paired.final_x,paired.final_y,rtol=0,atol=1e-6)


def gold_exit_timing_targets(targets,ctx):
    """Freeze the monthly gold entry and permit at most one weekly exit."""
    rules={'黄金周退出任一非正':lambda x,y:(x<=0)|(y<=0),
           '黄金周退出两窗非正':lambda x,y:(x<=0)&(y<=0)}
    plans=[]; audit=[]
    weeks=set(pd.Series(ctx.days,index=ctx.days).groupby(ctx.days.to_period('W-SUN')).last())
    for pool,g in targets[targets.rule.eq(BASE)].groupby('pool'):
        entries=sorted(g.entry.unique())
        for entry,stop in zip(entries,entries[1:]+[END+pd.Timedelta(days=1)]):
            z=g[g.entry.eq(entry)].assign(monthly_entry=entry)
            active=z[z.weight.gt(0)]
            for name,condition in rules.items():
                plans.append(z.assign(rule=name))
                if len(active)!=1:continue
                code=active.code.iloc[0]
                q=ctx.by[code].adj_close.reindex(ctx.days)
                short=q/q.shift(20)-1
                long=q/q.shift(60)-1
                watch=ctx.days[(ctx.days>=entry)&(ctx.days<stop)&ctx.days.isin(weeks)]
                valid=short.loc[watch].notna()&long.loc[watch].notna()
                candidates=watch[valid&condition(short.loc[watch],long.loc[watch])]
                signal=pd.NaT; due=pd.NaT
                if len(candidates):
                    signal=candidates[0]
                    i=ctx.days.get_loc(signal)
                    if i+1<len(ctx.days) and ctx.days[i+1]<stop:
                        due=ctx.days[i+1]
                        plans.append(active.assign(rule=name,signal=signal,entry=due,weight=0.))
                audit.append(dict(pool=pool,rule=name,monthly_entry=entry,code=code,signal=signal,
                                  entry=due,exit_next_month=stop,checkpoints=len(watch),
                                  missing_observations=(~valid).sum(),r20=short.get(signal),
                                  r60=long.get(signal)))
    plans=pd.concat(plans,ignore_index=True)
    assert plans.signal.lt(plans.entry).all()
    return plans,pd.DataFrame(audit)


def gold_entry_timing_targets(targets,ctx):
    plans=[]; audit=[]
    for pool,g in targets[targets.rule.eq(BASE)].groupby('pool'):
        entries=sorted(g.entry.unique())
        for entry,stop in zip(entries,entries[1:]+[END+pd.Timedelta(days=1)]):
            z=g[g.entry.eq(entry)].copy().assign(monthly_entry=entry)
            active=z[z.weight.gt(0)]
            for name in ['固定等五日','五日内首跌后买']:
                if len(active)!=1:
                    plans.append(z.assign(rule=name))
                    continue
                plans.append(z.assign(rule=name,weight=0.))
                code=active.code.iloc[0]
                i=ctx.days.get_loc(entry)
                q=ctx.by[code].adj_close.reindex(ctx.days)
                observe=ctx.days[i+1:i+6]
                down=q.pct_change(fill_method=None).reindex(observe)
                negative=down[down.lt(0)]
                signal=ctx.days[i+4] if name=='固定等五日' and i+4<len(ctx.days) else (
                    negative.index[0] if name=='五日内首跌后买' and len(negative) else pd.NaT)
                due=pd.NaT
                if pd.notna(signal):
                    k=ctx.days.get_loc(signal)
                    if k+1<len(ctx.days) and ctx.days[k+1]<stop:
                        due=ctx.days[k+1]
                        plans.append(active.assign(rule=name,signal=signal,entry=due))
                audit.append(dict(pool=pool,rule=name,monthly_entry=entry,code=code,signal=signal,entry=due,
                                  observed=len(observe),missing_observations=down.isna().sum()))
    plans=pd.concat(plans,ignore_index=True)
    assert plans.signal.lt(plans.entry).all()
    return plans,pd.DataFrame(audit)


def relative_targets(targets,ctx,expanded,blend=False):
    """Evaluate a frozen 20-day relative hurdle on the original gold signal."""
    plans=[]; audit=[]
    for pool,g in targets.groupby('pool'):
        base=g[g.rule.eq(BASE)]
        original=g[g.rule.eq(DEFENSES[0])]
        for entry,z in base.groupby('entry'):
            positive=z[z.weight.gt(0)]
            if len(positive)==5:
                for name in (['黄金低波各半'] if blend else ['相对黄金否则低波','相对黄金否则现金']):
                    plans.append(z.assign(rule=name))
                continue
            low=original[original.entry.eq(entry)&original.weight.gt(0)]
            reconstructed=len(low)!=5 or not np.allclose(low.weight,.2)
            if reconstructed:
                assert pool==FULL
                low=expanded[expanded.entry.eq(entry)].sort_values(['vol20','code']).head(5)[['entry','signal','code']].assign(weight=.2,pool=pool)
                assert len(low)==5
            assert low.signal.eq(z.signal.iloc[0]).all()
            signal=z.signal.iloc[0]
            i=ctx.days.get_loc(signal)
            prior=ctx.days[i-20]
            def ret(code):
                q=ctx.by[code].adj_close
                return q.get(signal,np.nan)/q.get(prior,np.nan)-1
            low_return=sum(ret(r.code)*r.weight for r in low.itertuples())
            gold_return=ret(positive.code.iloc[0]) if len(positive) else np.nan
            assert np.isclose(low.weight.sum(),1)
            switch=bool(np.isfinite(low_return) and gold_return>low_return)
            if blend:
                allocation=pd.concat([z.assign(weight=z.weight*.5),low.assign(weight=low.weight*.5)]) if len(positive) else z
                plans.append(allocation.assign(rule='黄金低波各半'))
            else:
                for name,fallback in [('相对黄金否则低波',low),('相对黄金否则现金',z.assign(weight=0.))]:
                    plans.append((z if switch else fallback).assign(rule=name))
            audit.append(dict(pool=pool,entry=entry,signal=signal,original_gold=bool(len(positive)),
                              gold20=gold_return,low20=low_return,switch=switch,
                              low_codes=';'.join(low.code),reconstructed_low=reconstructed))
    return pd.concat(plans,ignore_index=True),pd.DataFrame(audit)


def source_for(capital,fee):
    from validate_gold_budget_information import EXT
    source=(EXT/'account_engine.py').read_text(encoding='utf-8')
    source=source.replace('cash=10000.',f'cash={capital}.').replace('lastvalue=10000.',f'lastvalue={capital}.')
    if fee!='标准费用':
        source=source.replace('max(5.,','max(10.,').replace('*.0005','*.001')
    if fee.startswith('双费_'):
        anchor="diff=desired[c]-q[c];price=float(prices[c].at[date,'close'])"
        source=source.replace(anchor,anchor+"*(1.0015 if side=='buy' else .9985)").replace(
            'daily[c]-=fee;trades.append',"daily[c]-=diff*(price-float(prices[c].at[date,'close']))+fee;trades.append")
    return source


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
