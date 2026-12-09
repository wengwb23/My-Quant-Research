"""Ablate peer confirmation while holding the original S003 trades fixed."""
import pandas as pd
from threadpoolctl import threadpool_limits

from etf_dividend_backtest import dividend_backtest_inputs
from research_current_gold_defense import ROOT, ensure
from research_s003_dividend_diversification import load_data, performance_files
from research_s003_leader_relay import OUT, signal_panel


LABEL = '只确认宽基'


def main():
    store,base,gold,calendar,latest=load_data()
    audit=signal_panel(store,base,latest)
    blocked=set(audit.loc[audit.trigger&audit.vs_market.le(0),'signal'])
    prices,original=dividend_backtest_inputs(ROOT,base,latest)
    signals,cache={},{}

    def market_only(target,p,catalog):
        date=pd.Timestamp(target['signal_date'])
        if date not in cache:
            cache[date]=original(target,p,catalog)
        plan=cache[date]
        if date in blocked and plan['branch']=='dividend_research':
            return {**plan,'branch':'cash','targets':[],'research_weekly_exit':False}
        return plan

    windows={'2020起':pd.Timestamp('2020-01-01'),
             **{f'近{n}年':latest-pd.DateOffset(years=n) for n in (5,3,1)},
             '2026六月起':pd.Timestamp('2026-06-01')}
    results=[]
    for window,start in windows.items():
        for capital in (10000,100000):
            source=OUT/f'{window}_{LABEL}_{capital}'
            stats=ensure(prices,latest,gold=gold,calendar=calendar,capital=capital,start=start,
                         signals=signals,research_output=source,target_transform=market_only)
            row,_=performance_files(window,start,capital,LABEL,1,stats,source)
            results.append(dict(row,source=str(source.relative_to(ROOT))))
            print(window,LABEL,capital,f'{stats["net_return"]:+.2%}',flush=True)
    pd.DataFrame(results).to_csv(OUT/'只确认宽基账户指标.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
