"""Compare an advance-scheduled month-end red exit with S003's standard overlap."""
import json

import pandas as pd
from threadpoolctl import threadpool_limits

from etf_dividend_backtest import dividend_backtest_inputs
from etf_dividend_shadow import exposure
from research_current_gold_defense import ROOT, ensure, plt
from research_s003_dividend_diversification import load_data, performance_files
from research_s003_monthly_persistence import ALWAYS, BASE, UNION, price_panel, pools_and_calendar


RESULTS = ROOT/'research/results'
PRIOR = RESULTS/'research_s003_monthly_persistence_results'
OUT = RESULTS/'research_s003_month_end_exit_results'
NEXT, MONTHEND = '下月首日再平衡', '当月末清仓'
CASES = (BASE, UNION, ALWAYS)


def main():
    OUT.mkdir(exist_ok=True)
    store,base,gold,calendar,latest = load_data()
    pools,_ = pools_and_calendar()
    p = price_panel(store,base,pools)
    inputs = pd.read_csv(PRIOR/'现金月慢信号.csv',parse_dates=['signal']).set_index('signal')
    panel,original = dividend_backtest_inputs(ROOT,p,latest)
    days=pd.DatetimeIndex(sorted(panel.date.unique()))
    quotes=panel[panel.ts_code.isin(set(inputs.leader)|{'510300.SH','510500.SH'})]
    close=quotes.pivot(index='date',columns='ts_code',values='adj_close').reindex(days)
    eligible_trade=quotes[quotes.close.gt(0)&quotes.vol.gt(0)].set_index(['date','ts_code']).index
    eligible_months=calendar.to_series().groupby(calendar.to_period('M')).last()
    targets={date:dict(code=row.leader,target_weight=1.,**exposure(close.loc[:date].tail(253),row.leader))
             for date,row in inputs.iterrows()}
    base_cache={}

    def transform_for(rule):
        def transform(target,data,catalog):
            day=pd.Timestamp(target['signal_date'])
            if day not in base_cache:
                base_cache[day]=original(target,data,catalog)
            plan=base_cache[day]
            if day not in inputs.index or plan['branch']!='cash' or rule==BASE:
                return plan
            if rule==UNION and not inputs.at[day,'slow']:
                return plan
            item=targets[day]
            return {**plan,'branch':'dividend_research','targets':[item],
                    'research_weekly_exit':item['weekly_exit_ready']}
        return transform

    def exit_for(start):
        def exit_plan(target,data,calendar,entry,latest):
            if target['branch']!='dividend_research' or entry<start:
                return []
            due=eligible_months[entry.to_period('M')]
            if not entry<due<=latest:
                return []
            code=target['targets'][0]['code']
            if (due,code) not in eligible_trade:
                raise ValueError(f'{code} {due.date()} 月末缺经核验可交易报价')
            return [(pd.Timestamp(target['signal_date']),due,[])]
        return exit_plan

    windows={'2020起':pd.Timestamp('2020-01-01'),
             **{f'近{years}年':latest-pd.DateOffset(years=years) for years in (5,3,1)},
             '2026六月起':pd.Timestamp('2026-06-01')}
    prior=pd.read_csv(PRIOR/'账户指标.csv')
    signals={}
    results,series={},{}
    for rule in CASES:
        transform=transform_for(rule)
        for window,start in windows.items():
            for cap in (10000,100000):
                for policy in (NEXT,MONTHEND):
                    old=prior.loc[prior.strategy.eq(rule)&prior.window.eq(window)&prior.capital.eq(cap)
                                  &prior.end.eq(str(latest.date()))]
                    if policy==NEXT and len(old)==1:
                        folder=ROOT/old.iloc[0].source
                        stats=json.loads((folder/'summary.json').read_text(encoding='utf8'))
                    else:
                        folder=OUT/f'{window}_{rule}_{policy}_{cap}'
                        stats=ensure(panel,latest,gold=gold,calendar=calendar,capital=cap,start=start,
                                     signals=signals,research_output=folder,target_transform=transform,
                                     additional_plans=exit_for(start) if policy==MONTHEND else None)
                    row,nav=performance_files(window,start,cap,rule,1,stats,folder)
                    results[rule,window,cap,policy]=dict(row,exit_policy=policy,source=str(folder.relative_to(ROOT)))
                    series[rule,window,cap,policy]=nav.value
                    print(rule,window,cap,policy,f'{stats["net_return"]:+.2%}',flush=True)

    summary=pd.DataFrame(results.values())
    summary.to_csv(OUT/'账户指标.csv',index=False,encoding='utf-8-sig')
    a=summary[summary.exit_policy.eq(MONTHEND)].set_index(['strategy','window','capital'])
    b=summary[summary.exit_policy.eq(NEXT)].set_index(['strategy','window','capital'])
    metrics=['net_return','final','sharpe','max_drawdown','orders','fees','turnover']
    (a[metrics]-b[metrics]).to_csv(OUT/'月末退出相对原执行.csv',encoding='utf8')
    gross=[]
    for signal,rec in inputs.iterrows():
        if not rec.data_ready:
            continue
        i=days.searchsorted(signal,side='right')
        if i>=len(days):
            continue
        entry=days[i]; end=eligible_months[entry.to_period('M')]
        j=days.searchsorted(end,side='right')
        if j>=len(days):
            continue
        next_date=days[j]
        gross.append(dict(signal=signal,entry=entry,month_end=end,next_month_first=next_date,leader=rec.leader,
                          original_signal=rec.volume,extra_slow=not rec.volume and rec.slow,
                          gross_gap=close.at[next_date,rec.leader]/close.at[end,rec.leader]-1))
    pd.DataFrame(gross).to_csv(OUT/'跨月价格变动诊断.csv',index=False,encoding='utf-8-sig')
    balances=[]
    for rule in CASES:
        fig,axes=plt.subplots(3,2,figsize=(12,8),layout='constrained')
        for col,cap in enumerate((10000,100000)):
            for name,label in ((NEXT,'Next month first close'),(MONTHEND,'Month-end liquidation')):
                nav=series[rule,'2020起',cap,name]
                recent=series[rule,'2026六月起',cap,name]
                for ax,v in zip(axes[:,col],[nav,(nav/nav.cummax().clip(lower=cap)-1)*100,recent],strict=True):
                    ax.plot(v,label=label)
                    ax.grid(alpha=.15)
                balances.extend(dict(rule=rule,exit_policy=name,capital=cap,month=str(m),balance=v)
                                for m,v in recent.groupby(recent.index.to_period('M')).last().items())
            axes[0,col].set_title(f'CNY {cap:,} | From 2020')
            axes[0,col].legend(frameon=False)
            axes[1,col].set_title('Drawdown (%)')
            axes[2,col].set_title('June 2026 | Cash start')
        fig.savefig(OUT/f'{rule}净值与回撤.png',dpi=135)
        plt.close(fig)
    pd.DataFrame(balances).to_csv(OUT/'六月起月末资金.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
