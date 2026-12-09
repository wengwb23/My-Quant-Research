"""Recompute the two gold reinvestment accounts without their strongest signal."""
import hashlib

import pandas as pd
from threadpoolctl import threadpool_limits

from research_s003_exit_gold import (
    BASE, LATER, OUT, SAME, choices, dividend_backtest_inputs, ensure,
    market_inputs, performance_files,
)


def main():
    panel,gold,calendar,latest,adjusted,audit=market_inputs()
    panel,original=dividend_backtest_inputs(OUT.parents[2],panel,latest)
    trials=choices(panel,gold,calendar,latest,adjusted,audit,original)
    eligible=trials[trials.eligible & trials.gold_gross.notna()]
    omitted=eligible.loc[eligible.gold_gross.idxmax()]
    eligible=eligible[eligible.signal.ne(omitted.signal)]
    start=pd.Timestamp('2020-01-01')
    rows,signals=[],{}
    for rule,subset in ((SAME,eligible[eligible.due.eq(eligible.dividend_exit)]),(LATER,eligible)):
        schedule=subset.set_index('signal').to_dict('index')
        key=hashlib.sha256(repr(schedule).encode()).hexdigest()[:12]

        def additional_plans(model,p,dates,entry,end):
            row=schedule.get(pd.Timestamp(model['signal_date']))
            if model['branch']=='dividend_research' and entry>=start and row is not None:
                yield row['check'],row['due'],[{'code':row['gold'],'target_weight':1.}]

        for capital in (10000,100000):
            folder=OUT/f'去掉最大承接_{key}'/f'2020起_{capital}'
            stats=ensure(panel,latest,gold=gold,calendar=calendar,capital=capital,start=start,
                         signals=signals,research_output=folder,target_transform=original,
                         additional_plans=additional_plans)
            record,_=performance_files('2020起',start,capital,rule,1,stats,folder)
            rows.append(dict(record,omitted_signal=omitted.signal,omitted_due=omitted.due,
                             source=str(folder.relative_to(OUT.parents[2]))))
            print(rule,capital,f'{stats["net_return"]:+.2%}',flush=True)
    pd.DataFrame(rows).to_csv(OUT/'剔除最大承接重算.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
