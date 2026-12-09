"""Run weekly gold trend entry during S003's original full cash months."""
import argparse

import pandas as pd
from threadpoolctl import threadpool_limits

from etf_dividend_backtest import dividend_backtest_inputs
from etf_review_candidate import gold_signal
from research_s003_exit_gold import ROOT, market_inputs, run_accounts


OUT = ROOT/'research/results/research_s003_cash_weekly_gold_results'
RULE = '现金月周度黄金'


def scan(panel, gold, dates, latest, audit, original):
    quotes = panel[panel.ts_code.isin(gold.index)]
    adjusted = quotes.pivot(index='date', columns='ts_code', values='adj_close')
    rows = []
    for signal, month in audit.iterrows():
        entry = dates[dates.get_loc(signal)+1]
        stop = next((d for d in dates[dates>entry] if d.to_period('M')!=entry.to_period('M')),pd.Timestamp.max)
        target = original({'signal_date':signal,'branch':'low_volatility'},panel,gold)
        assert (target['branch']=='dividend_research')==month.original
        if target['branch']!='cash':
            continue
        for check, due in zip(dates[:-1],dates[1:],strict=True):
            if not entry<=check<due<stop or due>latest or due.to_period('W')==check.to_period('W'):
                continue
            code,r20,r60 = gold_signal(quotes,gold,check)
            eligible = r20>0 and r60>0
            gross = None
            if eligible and stop<=latest:
                marks = adjusted.loc[[due,stop],code]
                if not marks.gt(0).all():
                    raise ValueError(f'{code} missing gold quotes in {entry.date()}')
                gross = marks.iloc[-1]/marks.iloc[0]-1
            rows.append(dict(signal=signal,entry=entry,check=check,due=due,
                             reset=stop if stop<=latest else pd.NaT,gold=code,
                             gold20=r20,gold60=r60,eligible=eligible,gold_gross=gross))
            if eligible:
                break
    return pd.DataFrame(rows)


def post_entry_audit(panel, dates, latest, chosen):
    marks = panel[panel.ts_code.isin(chosen.gold)].pivot(index='date',columns='ts_code',values='adj_close')
    records = []
    for row in chosen.itertuples():
        prices = marks[row.gold].reindex(dates)
        for check,due in zip(dates[:-1],dates[1:],strict=True):
            if not row.due <= check < due < row.reset or due>latest or due.to_period('W')==check.to_period('W'):
                continue
            loc = dates.get_loc(check)
            past = prices.iloc[[loc-60,loc-20,loc]]
            realized = prices.loc[[row.due,due,row.reset]]
            if not past.gt(0).all() or not realized.gt(0).all():
                raise ValueError(f'Missing holding-path quote on {check.date()}')
            records.append(dict(entry=row.due,code=row.gold,check=check,due=due,
                                gold20=past.iloc[-1]/past.iloc[1]-1,
                                gold60=past.iloc[-1]/past.iloc[0]-1,
                                entry_to_check=past.iloc[-1]/realized.iloc[0]-1,
                                entry_to_due=realized.iloc[1]/realized.iloc[0]-1,
                                due_to_reset=realized.iloc[-1]/realized.iloc[1]-1))
    return pd.DataFrame(records)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exit-on-failure',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    panel,gold,calendar,latest,adj,audit=market_inputs()
    panel,original=dividend_backtest_inputs(ROOT,panel,latest)
    tests=scan(panel,gold,calendar.union(adj.index).sort_values(),latest,audit,original)
    tests.to_csv(OUT/'逐周判定.csv',index=False,encoding='utf-8-sig')
    chosen=tests[tests.eligible]
    post=post_entry_audit(panel,calendar.union(adj.index).sort_values(),latest,chosen)
    post.to_csv(OUT/'入场后双窗复核.csv',index=False,encoding='utf-8-sig')
    print(len(tests),'weekly checkpoints across',tests.signal.nunique(),'months',flush=True)
    print(chosen.to_string(index=False),flush=True)
    output=OUT
    rule=RULE
    if args.exit_on_failure:
        failures=post.loc[post.gold20.le(0)|post.gold60.le(0)].drop_duplicates('entry')
        exits=failures[['entry','check','due']].rename(
            columns={'entry':'due','check':'cash_check','due':'cash_due'})
        chosen=chosen.merge(exits,on='due',how='left',validate='one_to_one')
        output=OUT/'加双窗失效退出'
        output.mkdir(exist_ok=True)
        rule='周买与双窗失效退出'
    run_accounts(panel,gold,calendar,latest,original,{rule:chosen},output=output,required_branch='cash')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
