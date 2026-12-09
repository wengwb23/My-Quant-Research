"""Remove the largest archived additional opportunity and replay both capitals."""
import pandas as pd
from threadpoolctl import threadpool_limits

from etf_dividend_backtest import dividend_backtest_inputs
from etf_dividend_shadow import exposure
from research_current_gold_defense import ROOT, ensure
from research_s003_dividend_diversification import load_data, performance_files
from research_s003_monthly_persistence import OUT, audit_signals, price_panel, pools_and_calendar


def main():
    store,base,gold,calendar,latest=load_data()
    pools,_=pools_and_calendar()
    panel=price_panel(store,base,pools)
    evidence,close=audit_signals(panel,pools,latest)
    additions=evidence[evidence.slow&~evidence.volume].set_index('signal')
    removed=additions.archived_exit_gross.idxmax()
    targets={dt:dict(code=row.leader,target_weight=1.,**exposure(close.loc[:dt].tail(253),row.leader))
             for dt,row in additions.drop(index=removed).iterrows()}
    panel,original=dividend_backtest_inputs(ROOT,panel,latest)
    signals, cache={},{}

    def candidate(target,prices,g):
        dt=pd.Timestamp(target['signal_date'])
        if dt not in cache:
            cache[dt]=original(target,prices,g)
        plan=cache[dt]
        if dt not in targets or plan['branch']!='cash':
            return plan
        item=targets[dt]
        return {**plan,'branch':'dividend_research','targets':[item],
                'research_weekly_exit':item['weekly_exit_ready']}

    start=pd.Timestamp('2020-01-01')
    report=[]
    for cap in (10000,100000):
        folder=OUT/f'2020起_补位去最大事件_{cap}'
        stats=ensure(panel,latest,gold=gold,calendar=calendar,capital=cap,start=start,
                     signals=signals,research_output=folder,target_transform=candidate)
        row,_=performance_files('2020起',start,cap,'补位去最大事件',1,stats,folder)
        report.append(dict(row,removed=removed,source=str(folder.relative_to(ROOT))))
        print(cap,removed.date(),f'{stats["net_return"]:+.2%}',flush=True)
    pd.DataFrame(report).to_csv(OUT/'去最大新增机会.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
