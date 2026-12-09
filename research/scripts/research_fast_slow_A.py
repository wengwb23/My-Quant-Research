"""Disjoint slow/fast residual components and weekly hysteresis; research only."""
import json,sys,types,hashlib
import numpy as np
import pandas as pd
from validate_gold_budget_information import CashContext,ROOT,STORE,EXT,END,BASE,LIVE,FULL,CAPITALS,PREV,DUAL

OUT=ROOT/'research/results/research_fast_slow_A_results'
CONTROL='仅股票周价格退出'
EXIT='快慢同弱周退出'
TWO='快慢双向无缓冲'
BAND='快慢双向一波动缓冲'
RESIDUAL='仅残差20周退出'
RULES=[CONTROL,EXIT,TWO,BAND]

def update_state(rule,held,slow,fast,noise,price_return):
    if not np.isfinite([slow,fast,noise]).all() or noise<=0:return held
    if rule==CONTROL:return bool(held and not price_return<=0)
    if rule==RESIDUAL:return bool(held and not slow+fast<0)
    threshold=noise if rule==BAND else 0.
    if held and slow<0 and fast<-threshold:return False
    if not held and rule in [TWO,BAND] and slow>0 and fast>threshold:return True
    return held

def make_engines(ctx):
    source=(EXT/'account_engine.py').read_text(encoding='utf-8')
    old="for c in early_exits[date]:\n                        if c in desired:desired[c]=0"
    new="for c,w in early_exits[date].items():\n                        if c in desired:desired[c]=int(equity*w/float(prices[c].at[date,'close'])/100+1e-10)*100"
    assert source.count(old)==1
    source=source.replace(old,new)
    for capital in CAPITALS:
        normal=source.replace('cash=10000.',f'cash={capital}.').replace('lastvalue=10000.',f'lastvalue={capital}.')
        double=normal.replace('max(5.,','max(10.,').replace('*.0005','*.001')
        anchor="diff=desired[c]-q[c];price=float(prices[c].at[date,'close'])"
        adverse=double.replace(anchor,anchor+"*(1.0015 if side=='buy' else .9985)").replace("daily[c]-=fee;trades.append","daily[c]-=diff*(price-float(prices[c].at[date,'close']))+fee;trades.append")
        for fee,text in [('标准费用',normal),('双倍费用',double),('双费_延迟一日_双边15bp',adverse)]:
            module=types.ModuleType(f'fastslow_{capital}_{fee}');exec(compile(text,'fastslow_cash.py','exec'),module.__dict__)
            ctx.engines[capital,fee]=module

def main():
    OUT.mkdir(exist_ok=True)
    extra='--residual-control' in sys.argv
    rules=[RESIDUAL] if extra else RULES
    protocol=dict(date='2026-11-27',cutoff=str(END.date()),rules=RULES,
        monthly='Original A selection, historical pool, B70%,weights,timing and goldcash unchanged; monthly coefficients frozen within month, no new sector entry outside monthly stock shortlist.',
        factors='u_i,d = log(P_i,d/P_i,d-1)-beta_m(month)*log(P_300,d/P_300,d-1)-beta_s(month)*(log(P_500,d/P_500,d-1)-log(P_300,d/P_300,d-1)); slow=sum u(t-19:t-5), fast=sum u(t-4:t), exact disjoint log decomposition. Original beta estimated on arithmetic returns; log version is a related new representation, NOT identity to original simple cumulative A.',
        decisions='Completed tradingweek close, next tradingclose. Monthly baseline buy unchanged. Pricecontrol exits stocksR20<=0,no reentry; slowfast exits only if slow<0 and fast<0; two-way additionally restores original monthly targetweight if slow>0 and fast>0; band exit slow<0,zfast<-1,reentry slow>0,zfast>1. Neutral holds actual existing shares.',
        buffer='zfast=fast/(sqrt5*std last60 daily residual,>=50 nonmissing). One volatility unit is a declared heuristic, not derived optimum or confidence threshold; serial dependence not assumed away. No grid choose best.',
        account='Two independent capitals10000/100000; fees/lots/cash/dividends/SPLITS exact. Restoring one sleeve targets monthlyweight*current tradable equity, other shares untouched; cash constraint can reduce fill; no leverage/no borrowing. No500filter, no gold risk cap.',
        diagnostics='Full historical industry representatives in expanded scope, monthly frozen membership. Forward5/20 returns from NEXT sessionclose; rightcensored retained missing. Descriptive signals not executable portfolios; no fictitious account metrics or capitals for these diagnostics.',
        inference='Within-date fastpositive-minus-fastnegative comparisons conditional on slow sign, paired future market-adjusted return; all declared4/13-week circular block intervals,1999 resamples. Not causal, not untouchedOOS.',
        no_live_change=True,no_newOOS=True)
    if extra:
        protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
        protocol['additional_control_reason']='Added after observing initial old-pool improvements: isolate residual coordinates versus disjoint-component interaction, not tune a threshold.'
        protocol['rules']=RULES+[RESIDUAL]
        protocol['residual_control']='Weekly exit if slow15+fast5<0, no within-month reentry. Same frozen beta/log-coordinate as fastslow, same monthly stock shortlist; gold unchanged.'
    protocol['reproduction']=['python run.py research_fast_slow_A.py','python run.py research_fast_slow_A.py --residual-control','python run.py diagnose_fast_slow_A.py','python run.py build_fast_slow_A_review.py']
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    base=pd.read_parquet(PREV/'targets.parquet');base=base[base.rule.eq(BASE)].copy()
    reps=pd.read_parquet(EXT/'industry_representatives.parquet')
    full=reps[reps.scope.eq('全目录分类纠正版')&reps.entry.ge('2018-06-01')].copy()
    legacy=reps[reps.scope.eq('原720重建遗留版')].copy()
    codes=sorted(set(base.code)|set(full.code)|set(legacy[legacy.entry.ge('2020-01-01')].code)|{'510300.SH','510500.SH'})
    ctx=CashContext(codes);make_engines(ctx);days=ctx.days;nextday=dict(zip(days[:-1],days[1:]))
    weekends=set(pd.Series(days,index=days).groupby(days.to_period('W-SUN')).last())
    adj=pd.concat([z.adj_close.rename(c) for c,z in ctx.by.items()],axis=1).reindex(days)
    logs=np.log(adj).diff();r20=adj/adj.shift(20)-1
    entries=sorted(full.entry.unique());features=[];cache={}
    # One full representative per historical industry; neither current survivor nor future winner selection.
    for j,entry in enumerate(entries):
        z=full[full.entry.eq(entry)];stop=pd.Timestamp(entries[j+1]) if j+1<len(entries) else END+pd.Timedelta(days=1)
        for row in z.itertuples():
            b1,b2=row.beta_market,row.beta_size;c=row.code
            u=logs[c]-b1*logs['510300.SH']-b2*(logs['510500.SH']-logs['510300.SH'])
            slow=u.shift(5).rolling(15,min_periods=15).sum();fast=u.rolling(5,min_periods=5).sum()
            noise=u.rolling(60,min_periods=50).std()*np.sqrt(5)
            for d in days[(days>=entry)&(days<stop)]:
                if d not in weekends or d not in nextday:continue
                i=days.get_loc(d);execution=nextday[d]
                rec=dict(month_entry=entry,month_signal=row.signal,signal=d,entry=execution,code=c,category=row.category,index_key=row.canonical_index,breadth=row.breadth,monthly_A20=row.A20,slow15=slow.at[d],fast5=fast.at[d],noise5=noise.at[d],zfast=fast.at[d]/noise.at[d] if noise.at[d]>0 else np.nan,R20=r20.at[d,c],beta_market=b1,beta_size=b2)
                rec['known']=bool(np.isfinite([rec['slow15'],rec['fast5'],rec['zfast']]).all())
                rec['state']=('慢强快强' if rec['fast5']>0 else '慢强快弱') if rec['slow15']>0 else ('慢弱快强' if rec['fast5']>0 else '慢弱快弱')
                if not rec['known']:rec['state']='未知'
                for horizon in [5,20]:
                    e=i+1;end=e+horizon
                    future=adj.iloc[end,codes.index(c)]/adj.iloc[e,codes.index(c)]-1 if end<len(days) else np.nan
                    market=adj.iloc[end]['510300.SH']/adj.iloc[e]['510300.SH']-1 if end<len(days) else np.nan
                    rec[f'future{horizon}']=future;rec[f'excess{horizon}']=future-market
                features.append(rec);cache[entry,d,c]=rec
    f=pd.DataFrame(features);f.to_parquet(OUT/'weekly_components.parquet',index=False)
    # Held legacy/fixed codes may differ from the expanded representative; use their own saved beta.
    lookups={FULL:full,LIVE:legacy}
    events=[];component_audit=[]
    for pool,g in base.groupby('pool'):
        universe=lookups.get(pool,full);monthentries=sorted(g.entry.unique())
        for j,entry in enumerate(monthentries):
            entry=pd.Timestamp(entry);stop=pd.Timestamp(monthentries[j+1]) if j+1<len(monthentries) else END+pd.Timedelta(days=1)
            z=g[g.entry.eq(entry)];active=z[z.weight.gt(0)]
            if len(active)!=5:continue  # Low breadth gold/cash remains exactly monthly.
            state={rule:{c:True for c in active.code} for rule in rules}
            for row in active.itertuples():
                q=universe[universe.entry.eq(entry)&universe.code.eq(row.code)];assert len(q)==1,(pool,entry,row.code)
                beta=q.iloc[0];u=logs[row.code]-beta.beta_market*logs['510300.SH']-beta.beta_size*(logs['510500.SH']-logs['510300.SH'])
                slow=u.shift(5).rolling(15,min_periods=15).sum();fast=u.rolling(5,min_periods=5).sum();noise=u.rolling(60,min_periods=50).std()*np.sqrt(5)
                assert np.allclose((slow+fast).dropna(),u.rolling(20,min_periods=20).sum().dropna(),atol=1e-12)
                for d in days[(days>=entry)&(days<stop)]:
                    if d not in weekends or d not in nextday or nextday[d]>=stop:continue
                    s,a,n=slow.at[d],fast.at[d],noise.at[d];known=bool(np.isfinite([s,a,n]).all() and n>0)
                    component_audit.append(dict(pool=pool,month_entry=entry,signal=d,code=row.code,known=known,slow15=s,fast5=a,zfast=a/n if known else np.nan))
                    if not known:continue
                    for rule in rules:
                        old=state[rule][row.code];new=update_state(rule,old,s,a,n,r20.at[d,row.code])
                        state[rule][row.code]=new
                        if new!=old:events.append(dict(pool=pool,rule=rule,monthly_entry=entry,signal=d,entry=nextday[d],code=row.code,weight=row.weight if new else 0.,action='恢复' if new else '退出',slow15=s,fast5=a,zfast=a/n))
        print('FASTSLOW_SCHEDULE',pool,flush=True)
    ev=pd.DataFrame(events)
    if extra:ev=pd.concat([pd.read_csv(OUT/'weekly_actions.csv',parse_dates=['monthly_entry','signal','entry']),ev],ignore_index=True)
    ev.to_csv(OUT/'weekly_actions.csv',index=False);pd.DataFrame(component_audit).to_csv(OUT/'held_component_audit.csv',index=False)
    assert ev.signal.lt(ev.entry).all()
    old=pd.read_csv(DUAL/'account_metrics.csv');old=old[old.rule.eq(BASE)&old.execution.eq('严格调仓')]
    selected=old[old.fee_case.eq('标准费用')|old.pool.isin([LIVE,FULL])]
    # Exact already independently executed monthly baselines, not rescaled NAV.
    previous=OUT if extra else ROOT/'research/results/research_multiscale_execution_results'
    bm=pd.read_csv(previous/'account_metrics.csv');bn=pd.read_parquet(previous/'nav.parquet');bt=pd.read_parquet(previous/'trades.parquet')
    if not extra:bm=bm[bm.rule.eq(BASE)];bn=bn[bn.rule.eq(BASE)];bt=bt[bt.rule.eq(BASE)]
    if extra:assert not bm.rule.eq(RESIDUAL).any(),'Residual control already present; regenerate primary first.'
    metrics=bm.to_dict('records');navs=[bn];trades=[bt];bridges=pd.read_csv(OUT/'asset_profit.csv').to_dict('records') if extra else [];count=json.loads((OUT/'checks.json').read_text())['new_cash_runs'] if extra else 0
    for pool,g in base.groupby('pool'):
        entries=sorted(g.entry.unique());nextmonth=dict(zip(entries,entries[1:]))
        for rule in rules:
            actions=ev[ev.pool.eq(pool)&ev.rule.eq(rule)]
            for job in selected[selected.pool.eq(pool)].itertuples():
                tags=dict(pool=pool,rule=rule,capital=int(job.capital),account=job.account,fee_case=job.fee_case)
                if job.coverage!='complete':
                    metrics.append(dict(**tags,coverage=job.coverage,requested_start=job.requested_start,requested_end=job.requested_end));continue
                dd=days[(days>=pd.Timestamp(job.requested_start))&(days<=pd.Timestamp(job.requested_end))]
                first=g.loc[g.entry.ge(dd[0]),'entry'].min()
                gg=g[g.entry.ge(first)].copy();early={};a=actions[actions.monthly_entry.ge(first)&actions.entry.between(dd[0],dd[-1])]
                for row in a.itertuples():
                    due=nextday.get(row.entry,END+pd.Timedelta(days=1)) if job.fee_case.startswith('双费_') else row.entry
                    following=nextmonth.get(row.monthly_entry,END+pd.Timedelta(days=1))
                    if due>dd[-1] or due>=following:continue
                    assert pd.notna(ctx.rc.at[due,row.code]) and ctx.by[row.code].at[due,'vol']>0
                    early.setdefault(due,{})[row.code]=row.weight
                engine=ctx.engines[int(job.capital),job.fee_case];original=engine.ledger;positions=[]
                def capture(*args,**kwargs):
                    out=original(*args,**kwargs,early_exits=early);positions.append(out[3]);return out
                engine.ledger=capture
                try:r,nav,tr,p=ctx.run(gg,job.requested_start,job.requested_end,int(job.capital),job.fee_case,job.account)
                finally:engine.ledger=original
                tr['weekly_action']=tr['early_exit'] if 'early_exit' in tr else False
                tr['early_exit']=tr.weekly_action&tr.side.eq('sell')
                # Corporate actions must explain every adjusted jump with an existing position.
                from research_etf_frozen_validation import SPLITS
                pos=positions[0]
                if len(pos):
                    for c,h in pos.groupby('code'):
                        held=set(h.date);q=ctx.by[c]
                        for d in q.index[q.adj_factor.diff().abs().gt(1e-9)&q.index.isin(dd)]:
                            loc=days.get_loc(d)
                            if loc and days[loc-1] in held:assert (c,d.strftime('%Y%m%d')) in SPLITS or (ctx.div.ts_code.eq(c)&ctx.div.ex_date.eq(d)).any(),(c,d)
                r.update(tags,coverage='complete',requested_start=job.requested_start,requested_end=job.requested_end,first_monthly_allocation=str(first.date()),weekly_action_dates=len(early))
                metrics.append(r);navs.append(nav.reset_index().assign(**tags))
                if len(tr):trades.append(tr.assign(**tags))
                if job.account in ['2020至2025','2026年内','2026六月起']:
                    bridges.extend(p.groupby('code').pnl.sum().reset_index().assign(**tags).to_dict('records'))
                count+=1
            pd.DataFrame(metrics).to_csv(OUT/'account_metrics.csv',index=False)
            print('FASTSLOW_ACCOUNTS',pool,rule,count,flush=True)
    m=pd.DataFrame(metrics);m.to_csv(OUT/'account_metrics.csv',index=False)
    pd.concat(navs).to_parquet(OUT/'nav.parquet',index=False);pd.concat(trades).to_parquet(OUT/'trades.parquet',index=False)
    pd.DataFrame(bridges).to_csv(OUT/'asset_profit.csv',index=False)
    keys=['pool','rule','account','fee_case'];assert m.groupby(keys).capital.nunique().eq(2).all();assert not m.duplicated(keys+['capital']).any()
    (OUT/'checks.json').write_text(json.dumps(dict(new_cash_runs=count,baseline_independently_reused=True,two_capitals_every_configuration=True,all_signals_before_fill=True,disjoint_log_decomposition_verified=True,all_net_profit_quotes_fees_corporate_actions_checked=True,neutral_state_no_orders=True,no_live_change=True,no_newOOS=True),indent=2),encoding='utf-8')
    print('FASTSLOW_READY',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
