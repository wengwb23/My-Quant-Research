"""Research-only audit of gold stress, whole-lot cash and S003 candidate overlap."""
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from track_s002_equal_gold_shadow import gold_schedule, weights
from research_s002_four_improvements import load_data, candidate_target, ensure, performance_files
from etf_frozen_tracking import rebalance
from etf_research_execution import rebalance_with_slippage

R=ROOT/'research/results'
SHADOW=R/'research_s002_equal_gold_shadow_results'
OUT=R/'research_s002_s003_execution_defense_audit_results'
CAPITALS=(10000,100000)


def save(data,name):
    pd.DataFrame(data).to_csv(OUT/name,index=False,encoding='utf-8-sig')


def money_and_signals():
    money=pd.read_csv(R/'research_s003_cash_money_etf_results/货币ETF历史覆盖.csv')
    rows=[]
    for x in money.itertuples():
        p=ROOT/'data/etf_full_history_2010/daily'/f'{x.code}.parquet'
        z=pd.read_parquet(p,columns=['date','close','vol']).query('close>0 and vol>0')
        rows.append(dict(code=x.code,name=x.name,first=z.date.min(),last=z.date.max(),
                         last_unit=z.close.iloc[-1],lowest_unit=z.close.min(),median=z.close.median(),
                         last_lot=z.close.iloc[-1]*100,low_face=bool(z.close.median()<2)))
    save(rows,'货币ETF面值和一手门槛.csv')
    for w,start in [('六月起','2026-06-01'),('近三月','2026-09-04')]:
        calendar_days=(pd.Timestamp('2026-12-04')-pd.Timestamp(start)).days
        for capital in CAPITALS:
            for annual in (.01,.015):
                value=capital*((1+annual)**(calendar_days/365)-1)
                rows.append(dict(window=w,capital=capital,days=calendar_days,annual=annual,gross=value))
    save([r for r in rows if 'window'in r],'现金利息情景.csv')
    top=pd.read_csv(R/'research_s003_top2_accounts_results/逐月信号核对.csv')
    count=pd.read_csv(R/'research_s003_lifecycle_variants_results/现金月扩散与原信号.csv')
    fit=pd.read_csv(R/'research_s003_weak_style_mechanism_results/现金月事前信号与事后差异.csv')
    fit=fit[['signal','entry','closed','status','score_gap','sh_forward','lv_forward']]
    z=top.merge(count[['signal','positive_independent_indices']],on='signal',validate='one_to_one').merge(
        fit,on='signal',validate='one_to_one')
    z['A_skip_top2']=z.original&~z.top2
    z['B_skip_two_indices']=z.original&z.positive_independent_indices.lt(2)
    z['C_swap_industry']=z.original&z.status.eq('ok')&np.where(z.score_gap.gt(0),
                                     z.leader.ne('512890.SH'),z.leader.ne('510880.SH'))
    z['industry_code']=np.where(z.C_swap_industry,np.where(z.score_gap.gt(0),'512890.SH','510880.SH'),z.leader)
    ref=pd.read_csv(R/'research_s003_long_timer_results/逐月同标的账本.csv')
    rr=ref[(ref.scope.eq('原档现金月'))&ref.error.isna()]
    for cap in CAPITALS:
        s=rr[rr.capital.eq(cap)].drop_duplicates('signal').set_index('signal').reference_net
        z[f'original_fill_net_{cap}']=z.signal.map(s).where(z.original)
    save(z,'S003三条候选逐月交集.csv')


def cash_case(panel,cal,gold,latest,prior):
    raw=panel[panel.ts_code.isin(set(gold.index)|{'510300.SH'})]
    prices=raw.pivot(index='date',columns='ts_code',values='adj_close').reindex(cal)
    dates=prices.index[prices.index<=latest]
    byweek=pd.Series(dates,index=dates).groupby(dates.to_period('W-FRI')).last()
    base_row=prior.query('window=="long" and strategy=="base" and capital==10000 and bps==0').iloc[0]
    base=ROOT/base_row.source
    h=pd.read_parquet(base/'holdings.parquet')
    nav=pd.read_parquet(base/'daily_nav.parquet').set_index('date').value
    weekly=pd.read_csv(SHADOW/'黄金事件_shadow.csv',parse_dates=['entry','signal','exit'])
    rows=[]
    for (last,close) in zip(byweek.iloc[:-1],byweek.iloc[1:]):
        if last<nav.index[0]:
            continue
        entry=h.loc[h.entry.le(last),'entry'].max()
        if pd.isna(entry):
            continue
        selected=h[h.entry.eq(entry)]
        if len(selected)!=1 or selected.iloc[0].code not in gold.index:
            continue
        # Cash months do not appear in holdings; demand the same target reset month at both endpoints.
        if not (entry.to_period('M')==last.to_period('M')==close.to_period('M')):
            continue
        code=selected.iloc[0].code
        q=prices.loc[[last,close],[code,'510300.SH']]
        if not q.gt(0).all().all():
            continue
        rets=q.iloc[1]/q.iloc[0]-1
        g=weekly[weekly.entry.eq(entry)].iloc[0]
        rows.append(dict(prev_end=last,end=close,code=code,stock=rets['510300.SH'],gold=rets[code],
                         s002=nav.at[close]/nav.at[last]-1,gold_signal=g.signal,gold_exit=g.exit,
                         e007_outcome='本周前已退出' if pd.notna(g.exit) and g.exit<=last else
                         '本周内成交' if pd.notna(g.exit) and g.exit<=close else
                         '本周结束后才退出' if pd.notna(g.exit) else '本月未周退'))
    save(rows,'黄金持仓完整周与双杀.csv')


def sweep(day,cash,positions,prices,targets,fees,bps,*,rule,log):
    executor=partial(rebalance_with_slippage,bps=bps) if bps else rebalance
    cash,positions,fills=executor(cash,positions,prices,targets,fees)
    if len(targets)!=2:
        return cash,positions,fills
    nav=cash+sum(shares*prices[code] for code,shares in positions.items())
    before=nav+sum(f['commission']+f['shares']*(f['price']-prices[f['code']]) for f in fills)
    ideal_tail=before-sum(int(before*w/prices[c]/100+1e-10)*100*prices[c] for c,w in targets.items())
    second=list(targets)[1]
    previous=cash
    additional=0
    fills2=[f for f in fills if f['code']==second and f['shares']>0]
    if rule=='sweep' and fills2:
        f=fills2[0]
        # Use at most the first sleeve's own nominal round-lot remainder, with current available cash.
        first=list(targets)[0]
        first_budget=before*targets[first]
        first_remainder=first_budget-int(first_budget/prices[first]/100+1e-10)*100*prices[first]
        spending=min(cash,first_remainder)
        units=int(spending/f['price']/100+1e-10)*100
        while units>0:
            fee=max(fees['minimum_commission'],(f['shares']+units)*f['price']*fees['commission'])
            incremental=units*f['price']+fee-f['commission']
            if incremental<=spending+1e-8:
                cash-=incremental
                positions[second]+=units
                f['shares']+=units
                f['commission']=fee
                additional=units
                break
            units-=100
    log.append(dict(date=day,rule=rule,pretrade_nav=before,cash_before_adding=previous,cash_after=cash,
                    nominal_roundlot_tail=ideal_tail,incremental_second_shares=additional,
                    rank1=list(targets)[0],rank2=second))
    return cash,positions,fills


def run():
    OUT.mkdir(exist_ok=True)
    money_and_signals()
    _,panel,gold,cal,latest=load_data()
    cal=cal.union(pd.DatetimeIndex(panel.date.unique())).sort_values()
    prior=pd.read_csv(SHADOW/'区间与压力账户.csv')
    cash_case(panel,cal,gold,latest,prior)
    series={c:z.set_index('date').sort_index() for c,z in panel[panel.ts_code.isin(gold.index)].groupby('ts_code')}
    cache,signals={},{}
    def model(t,p,g):
        day=t['signal_date']
        if day not in cache:
            cache[day]=weights(candidate_target(t,p,g))
        return cache[day]
    out,monthly,audits=[],[],[]
    audit_file=OUT/'E007整手现金逐次核对.csv'
    old_audits=pd.read_csv(audit_file) if audit_file.is_file() else pd.DataFrame()
    windows={'long':pd.Timestamp('2020-01-01'),
             **{f'{n}y':latest-pd.DateOffset(years=n) for n in (5,3,1)},
             'june':pd.Timestamp('2026-06-01')}
    for window,start in windows.items():
        for rule in ('reference','sweep'):
            for bps in ((0,15) if window in ('long','june') else (0,)):
                for cap in CAPITALS:
                    path=OUT/'ledgers'/f'{window}_{rule}_{cap}_{bps}'
                    log=[]
                    addon=gold_schedule(series,cal,latest,start,None,[])
                    st=ensure(panel,latest,gold=gold,calendar=cal,capital=cap,start=start,
                              signals=signals,research_output=path,target_transform=model,additional_plans=addon,
                              slippage_bps=bps,research_monthly_execution=partial(sweep,rule=rule,log=log))
                    if rule=='reference':
                        old=prior.query('window==@window and strategy=="shadow" and capital==@cap and bps==@bps').iloc[0]
                        assert np.isclose(st['final'],old.final) and np.isclose(st['fees'],old.fees)
                    stats,nav=performance_files(window,start,cap,rule,1,st,path)
                    out.append(dict(stats,bps=bps,source=str(path.relative_to(ROOT))))
                    if log:
                        audits.extend(dict(window=window,capital=cap,bps=bps,**r) for r in log)
                    elif not old_audits.empty:
                        audits.extend(old_audits.query('window==@window and rule==@rule and capital==@cap and bps==@bps')
                                      .to_dict('records'))
                    if window=='june' and bps==0:
                        monthly.extend(dict(capital=cap,rule=rule,month=str(m),balance=v)
                                       for m,v in nav.value.groupby(nav.index.to_period('M')).last().items())
            print(window,rule,flush=True)
    save(out,'双本金整手回放.csv')
    save(audits,'E007整手现金逐次核对.csv')
    save(monthly,'六月起月末余额.csv')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
