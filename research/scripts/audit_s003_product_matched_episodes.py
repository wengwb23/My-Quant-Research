"""Measure product differences on S003's exact scheduled red holding intervals."""
import pandas as pd
from threadpoolctl import threadpool_limits

from etf_dividend_backtest import dividend_backtest_inputs
from etf_review_candidate import weekly_exits
from research_current_gold_defense import ROOT
from research_s003_product_attribution import OUT, market_inputs
from research_s003_monthly_persistence import OUT as PRIOR


def main():
    panel,gold,calendar,latest,adj,audit=market_inputs()
    results=pd.read_csv(PRIOR/'账户指标.csv')
    source=results[results.window.eq('2020起')&results.strategy.eq('原红利接力')&
                   results.capital.eq(10000)].source.iloc[0]
    holdings=pd.read_parquet(ROOT/source/'holdings.parquet')
    expected=holdings[holdings.signal.isin(audit[audit.original].index)].set_index('signal')
    calendar=adj.index.union(calendar).sort_values()
    _,original=dividend_backtest_inputs(ROOT,panel,latest)
    records=[]
    for day,row in audit[audit.original].iterrows():
        entry=expected.at[day,'entry']
        target=original({'signal_date':day,'branch':'low_volatility'},panel,gold)
        assert target['targets'][0]['code']==row.leader
        next_month=next((x for x in calendar[calendar>entry] if x.to_period('M')!=entry.to_period('M')),
                        pd.Timestamp.max)
        exits=weekly_exits(target,adj,calendar,entry,next_month,latest)
        end=min([next_month,*exits])
        if end>latest:
            continue
        for key in ('same','cross'):
            code=row[key]
            if pd.isna(code):
                continue
            marks=adj.loc[[entry,end],[row.leader,code]]
            if not marks.gt(0).all().all():
                raise ValueError(f'{day.date()} {code} 配对缺报价')
            p=marks.iloc[1]/marks.iloc[0]-1
            returns=adj.loc[entry:end,[row.leader,code]].pct_change(fill_method=None)
            records.append(dict(signal=day,entry=entry,end=end,kind=key,leader=row.leader,alternative=code,
                                leader_gross=p[row.leader],alternative_gross=p[code],
                                alternative_minus_leader=p[code]-p[row.leader],
                                correlation=returns.corr().iloc[0,1]))
    table=pd.DataFrame(records)
    table.to_csv(OUT/'同日配对收益.csv',index=False,encoding='utf-8-sig')
    print(table.groupby('kind').agg(events=('signal','size'),mean=('alternative_minus_leader','mean'),
                                    median=('alternative_minus_leader','median'),
                                    correlation=('correlation','median')).to_string(),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
