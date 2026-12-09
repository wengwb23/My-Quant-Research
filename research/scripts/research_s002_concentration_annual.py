"""Independent annual accounts for concentrated S002 sleeves."""
from functools import partial
import pandas as pd
from threadpoolctl import threadpool_limits
from research_s002_four_improvements import (
    CAPITALS, OUT, ensure, load_data, mapped, performance_files, save,
)


def run():
    _,panel,gold,calendar,latest = load_data()
    signals = {}
    rows = []
    for year in range(2020, latest.year+1):
        start = pd.Timestamp(year,1,1)
        end = min(latest,pd.DatetimeIndex(panel.date.unique()).sort_values().asof(pd.Timestamp(year,12,31)))
        for label,weights in [('base',None),('top2',(.6,.4)),('top3',(.5,.3,.2))]:
            rule = partial(mapped,weights=weights) if weights else None
            for cap in CAPITALS:
                folder = OUT/'ledgers'/f'annual_{year}_{label}_{cap}'
                result = ensure(panel,end,gold=gold,calendar=calendar,capital=cap,start=start,
                                signals=signals,research_output=folder,target_transform=rule)
                row,_ = performance_files(str(year),start,cap,label,1,result,folder)
                rows.append(row)
        print(year,flush=True)
        save(pd.DataFrame(rows),'集中映射逐年_独立账户.csv')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
