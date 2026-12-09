"""Test two nonoverlapping relative-to-cash windows on S003's original cash months."""
import json

import pandas as pd
from threadpoolctl import threadpool_limits

from etf_dividend_backtest import dividend_backtest_inputs
from etf_dividend_shadow import exposure, read_snapshot
from etf_review_candidate import candidate_target
from research_current_gold_defense import ROOT, ensure, plt
from research_s003_dividend_diversification import load_data, performance_files
from research_s003_share_confirmation import pools_and_calendar


RESULTS=ROOT/'research/results'
OUT=RESULTS/'research_s003_monthly_persistence_results'
PRIOR=RESULTS/'research_s003_leader_relay_results'
CASH, ALWAYS, BASE, SLOW, BOTH, UNION='留现金','每个现金月配红利','原红利接力','双20日持续','放量与持续并存','原版加持续补位'
RULES=(CASH,ALWAYS,BASE,SLOW,BOTH,UNION)


def price_panel(store, base, pools):
    codes=set().union(*pools.values())|{'510300.SH','510500.SH'}
    fields=['date','ts_code','adj_close','close','adj_factor','vol','amount']
    cache=ROOT/'data/etf_daily_updates'
    archives=[store/'daily'/f'{c}.parquet' for c in sorted(codes)]
    archives+=sorted((cache/'expanded_cash').glob('*.parquet'))+sorted((cache/'dividend_shadow_quotes').glob('*.parquet'))
    historic=[pd.read_parquet(f,columns=fields).loc[lambda x:x.ts_code.isin(codes)]
              for f in archives if f.is_file()]
    quotes=pd.concat([*historic,base],ignore_index=True)
    return quotes[quotes.date.isin(base.date)].drop_duplicates(['date','ts_code'],keep='last')


def audit_signals(panel,pools,latest):
    dates=pd.DatetimeIndex(sorted(panel.date.unique()))
    codes=set().union(*pools.values())|{'510300.SH','510500.SH'}
    prices=panel[panel.ts_code.isin(codes)][['date','ts_code','adj_close']].copy()
    frozen=[]
    for path in sorted((ROOT/'etf_daily_output/dividend_shadow').glob('[0-9]'*8+'.json')):
        snap=read_snapshot(path)
        frozen.extend(dict(date=pd.Timestamp(snap['signal_date']),ts_code=r['code'],adj_close=r['adj_close'])
                      for r in snap.get('pool',[]) if r['representative'])
    if frozen:
        prices=pd.concat([prices,pd.DataFrame(frozen)]).drop_duplicates(['date','ts_code'],keep='last')
    close=prices.pivot(index='date',columns='ts_code',values='adj_close').reindex(dates)
    rates=pd.read_parquet(ROOT/'data/china_cgb_1y.parquet')
    extra=ROOT/'etf_dashboard_backtest_results/rates.parquet'
    if extra.is_file():
        rates=pd.concat([rates,pd.read_parquet(extra)]).drop_duplicates('date',keep='last')
    calendar=pd.DataFrame({'date':dates,'known_date':pd.Series(dates).shift()}).dropna()
    joined=pd.merge_asof(calendar,rates.sort_values('date').rename(columns={'date':'rate_date'}),
                         left_on='known_date',right_on='rate_date',direction='backward',tolerance=pd.Timedelta(days=14))
    daily_cash=((1+joined.set_index('date').yield_pct/100)**(1/252)).reindex(dates)
    event=pd.read_csv(PRIOR/'龙头相对强弱逐月.csv',parse_dates=['signal'])
    observations=[]
    for row in event[event.signal.lt(latest)].itertuples():
        peers=pools[row.signal]
        if len(peers)!=row.indexes or row.leader not in peers:
            raise ValueError(f'{row.signal.date()} 红利池未对齐')
        window=close.loc[:row.signal,peers+['510300.SH']].tail(41)
        terminal=window.iloc[[0,20,40]]
        prev=terminal.iloc[1]/terminal.iloc[0]-1
        recent=terminal.iloc[2]/terminal.iloc[1]-1
        early_cash=daily_cash.reindex(window.index[1:21]).prod(min_count=20)-1
        late_cash=daily_cash.reindex(window.index[21:]).prod(min_count=20)-1
        present=terminal[peers].gt(0).all()
        early=prev[peers].median() if present.all() else float('nan')
        late=recent[peers].median() if present.all() else float('nan')
        ready=pd.notna(early_cash) and pd.notna(late_cash) and present.all()
        slow=bool(ready and early>early_cash and late>late_cash)
        observations.append(dict(signal=row.signal,leader=row.leader,indexes=len(peers),valid=int(present.sum()),
                                 data_ready=ready,volume=row.trigger,slow=slow,early_red=early,late_red=late,
                                 early_cash=early_cash,late_cash=late_cash,
                                 early_red_vs_300=early-prev['510300.SH'],late_red_vs_300=late-recent['510300.SH'],
                                 archived_month_gross=row.leader_month_gross,archived_exit_gross=row.archived_exit_gross))
    return pd.DataFrame(observations),close


def run():
    OUT.mkdir(exist_ok=True)
    store,base,gold,calendar,latest=load_data()
    pools,_=pools_and_calendar()
    panel=price_panel(store,base,pools)
    audit,close=audit_signals(panel,pools,latest)
    audit.to_csv(OUT/'现金月慢信号.csv',index=False,encoding='utf-8-sig')
    print(pd.crosstab([audit.volume,audit.data_ready],audit.slow).to_string(),flush=True)
    print(audit.loc[(~audit.volume&audit.slow)|audit.signal.eq(audit.signal.max())].to_string(index=False),flush=True)
    panel,original=dividend_backtest_inputs(ROOT,panel,latest)
    selected={r.signal:dict(code=r.leader,target_weight=1.,**exposure(close.loc[:r.signal].tail(253),r.leader))
              for r in audit.itertuples()}
    by_date=audit.set_index('signal')
    signals,originals,bases={}, {}, {}

    def transform_for(name):
        def transform(target,p,g):
            dt=pd.Timestamp(target['signal_date'])
            if dt not in originals:
                originals[dt]=original(target,p,g)
                bases[dt]=candidate_target(target,p,g)
            old,baseline=originals[dt],bases[dt]
            if dt not in by_date.index or baseline['branch']!='cash':
                return old
            rec=by_date.loc[dt]
            if name==CASH:
                return baseline
            if name==BASE:
                return old
            if name==ALWAYS:
                enter=True
            elif name==SLOW:
                enter=rec.slow
            elif name==BOTH:
                enter=rec.slow and rec.volume
            else:
                enter=rec.slow or rec.volume
            if not enter:
                return baseline
            if old['branch']=='dividend_research':
                return old
            item=selected[dt]
            return {**baseline,'branch':'dividend_research','targets':[item],
                    'research_weekly_exit':item['weekly_exit_ready']}
        return transform

    windows={'2020起':pd.Timestamp('2020-01-01'),
             **{f'近{n}年':latest-pd.DateOffset(years=n) for n in (5,3,1)},
             '2026六月起':pd.Timestamp('2026-06-01')}
    recent=pd.read_csv(PRIOR/'三方案完整账户指标.csv')
    gold_runs=RESULTS/'research_gold_weak_sizing_results'
    results,paths=[],{}
    transforms={name:transform_for(name) for name in RULES}
    for name in RULES:
        for window,start in windows.items():
            for cap in (10000,100000):
                folder=OUT/f'{window}_{name}_{cap}'
                previous=gold_runs/f'黄金防守_{window}_1_原仓位_{cap}' if name==CASH else None
                if name==BASE:
                    found=recent[recent.window.eq(window)&recent.capital.eq(cap)&recent.strategy.eq(BASE)]
                    if len(found)==1:
                        previous=ROOT/found.iloc[0].source
                if previous is not None and (previous/'summary.json').is_file():
                    cached=json.loads((previous/'summary.json').read_text(encoding='utf8'))
                    if cached['end']==str(latest.date()) and cached['requested_start']==str(start.date()):
                        folder=previous
                if folder==previous:
                    stats=cached
                else:
                    stats=ensure(panel,latest,gold=gold,calendar=calendar,capital=cap,start=start,
                                 signals=signals,research_output=folder,target_transform=transforms[name])
                row,nav=performance_files(window,start,cap,name,1,stats,folder)
                results.append(dict(row,source=str(folder.relative_to(ROOT))))
                paths[window,name,cap]=nav.value
                print(window,name,cap,f'{stats["net_return"]:+.2%}',flush=True)
    pd.DataFrame(results).to_csv(OUT/'账户指标.csv',index=False,encoding='utf-8-sig')
    fig,axes=plt.subplots(3,2,figsize=(13,9),layout='constrained')
    monthly,years=[],[]
    for i,cap in enumerate((10000,100000)):
        for name,label in zip(RULES,('Cash','All cash months','Original','Two 20d windows','Both signals','Original + slow'),strict=True):
            nav=paths['2020起',name,cap]
            june=paths['2026六月起',name,cap]
            for ax,series in zip(axes[:,i],[nav,(nav/nav.cummax().clip(lower=cap)-1)*100,june],strict=True):
                ax.plot(series,label=label);ax.grid(alpha=.15)
            monthly.extend(dict(capital=cap,rule=name,month=str(m),balance=v)
                           for m,v in june.groupby(june.index.to_period('M')).last().items())
            last=nav.groupby(nav.index.year).last()
            years.extend(dict(capital=cap,rule=name,year=t,net=v)
                         for t,v in (last/last.shift(fill_value=cap)-1).items())
        axes[0,i].set_title(f'CNY {cap:,} | From 2020')
        axes[0,i].legend(frameon=False,fontsize=8)
        axes[1,i].set_title('Drawdown (%)')
        axes[2,i].set_title('June 2026 | Cash start')
    fig.savefig(OUT/'净值与回撤.png',dpi=135)
    plt.close(fig)
    pd.DataFrame(monthly).to_csv(OUT/'六月起月末余额.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(years).to_csv(OUT/'连续账户逐年.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
