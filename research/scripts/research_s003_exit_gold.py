"""Test gold trend entry after S003 exits a dividend position."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from etf_dividend_backtest import dividend_backtest_inputs
from etf_review_candidate import gold_signal, weekly_exits
from research_current_gold_defense import ROOT, ensure, plt
from research_s003_dividend_diversification import performance_files
from research_s003_product_attribution import BASE, OUT as PRIOR, market_inputs


OUT = ROOT / 'research/results/research_s003_exit_gold_results'
SAME, LATER = '退出时承接', '周度等待承接'


def choices(panel, gold, calendar, latest, adjusted, audit, original):
    gold_quotes = panel[panel.ts_code.isin(gold.index)]
    gold_marks = gold_quotes.pivot(index='date', columns='ts_code', values='adj_close')
    dates = calendar.union(adjusted.index).sort_values()
    rows = []
    for signal, event in audit[audit.original].iterrows():
        entry = dates[dates.get_loc(signal)+1]
        stop = next((d for d in dates[dates > entry] if d.month != entry.month), pd.Timestamp.max)
        model = original({'signal_date': signal, 'branch': 'low_volatility'}, panel, gold)
        for exit_day in weekly_exits(model, adjusted, dates, entry, stop, latest):
            if exit_day > latest:
                continue
            for check, due in zip(dates[:-1], dates[1:], strict=True):
                if not exit_day <= due < stop or due > latest or check.to_period('W') == due.to_period('W'):
                    continue
                code, r20, r60 = gold_signal(gold_quotes, gold, check)
                eligible = r20 > 0 and r60 > 0
                gross = np.nan
                if eligible and stop <= latest:
                    marks = gold_marks.loc[[due, stop], code]
                    if not marks.gt(0).all():
                        raise ValueError(f'Incomplete {code} gold prices: {due.date()} to {stop.date()}')
                    gross = marks.iloc[-1] / marks.iloc[0] - 1
                rows.append(dict(signal=signal, dividend=event.leader, dividend_exit=exit_day, check=check,
                                 due=due, monthly_reset=stop if stop<=latest else pd.NaT, gold=code,
                                 gold20=r20, gold60=r60, eligible=eligible, gold_gross=gross))
                if eligible:
                    break
    return pd.DataFrame(rows)


def run_accounts(panel, gold, calendar, latest, original, schedules, output=OUT,
                 required_branch='dividend_research'):
    baseline = pd.read_csv(PRIOR/'账户指标.csv')
    intervals = {'2020起':pd.Timestamp('2020-01-01'),
                 **{f'近{n}年': latest-pd.DateOffset(years=n) for n in (5,3,1)},
                 '2026六月起':pd.Timestamp('2026-06-01')}
    rows, navs, signals = [], {}, {}
    for window, start in intervals.items():
        for rule in (BASE, *schedules):
            if rule != BASE:
                schedule = schedules[rule].set_index('signal').to_dict('index')
                key = hashlib.sha256(repr(schedule).encode()).hexdigest()[:12]

                def additional_plans(model, p, dates, entry, end):
                    row = schedule.get(pd.Timestamp(model['signal_date']))
                    if model['branch']==required_branch and entry>=start and row is not None:
                        yield row['check'], row['due'], [{'code':row['gold'],'target_weight':1.}]
                        if pd.notna(row.get('cash_due')):
                            yield row['cash_check'], row['cash_due'], []

            for capital in (10000,100000):
                if rule==BASE:
                    prev = baseline[baseline.strategy.eq(BASE)&baseline.window.eq(window)&
                                    baseline.capital.eq(capital)&baseline.end.eq(str(latest.date()))&
                                    baseline.requested_start.eq(str(start.date()))]
                    if len(prev)!=1:
                        raise ValueError(f'Missing reference ledger for {window}, {capital}, {latest.date()}')
                    folder = ROOT/prev.iloc[0].source
                    stats = json.loads((folder/'summary.json').read_text(encoding='utf8'))
                else:
                    folder = output/key/f'{window}_{capital}'
                    stats = ensure(panel, latest, gold=gold, calendar=calendar, capital=capital, start=start,
                                   signals=signals, research_output=folder, target_transform=original,
                                   additional_plans=additional_plans)
                record, nav = performance_files(window,start,capital,rule,1,stats,folder)
                rows.append(dict(record, source=str(folder.relative_to(ROOT))))
                navs[window,rule,capital] = nav.value
                print(window,capital,rule,f'{stats["net_return"]:+.2%}',flush=True)
    pd.DataFrame(rows).to_csv(output/'账户指标.csv',index=False,encoding='utf-8-sig')
    fig,axes=plt.subplots(3,2,figsize=(12,8),layout='constrained')
    annual,monthly=[],[]
    for i,cap in enumerate((10000,100000)):
        labels = {BASE:'Original', SAME:'Gold at exit', LATER:'Gold at next weekly signal'}
        for rule in (BASE, *schedules):
            label = labels.get(rule, 'Weekly gold entry')
            x=navs['2020起',rule,cap]
            y=navs['2026六月起',rule,cap]
            for ax,z in zip(axes[:,i],[x,(x/x.cummax().clip(lower=cap)-1)*100,y],strict=True):
                ax.plot(z,label=label)
                ax.grid(alpha=.15)
            end=x.groupby(x.index.year).last()
            annual.extend(dict(capital=cap,rule=rule,year=t,net_return=v)
                          for t,v in (end/end.shift(fill_value=cap)-1).items())
            monthly.extend(dict(capital=cap,rule=rule,month=str(t),balance=v)
                           for t,v in y.groupby(y.index.to_period('M')).last().items())
        axes[0,i].set_title(f'CNY {cap:,} | From 2020')
        axes[0,i].legend(frameon=False)
        axes[1,i].set_title('Drawdown (%)')
        axes[2,i].set_title('From June 2026')
    fig.savefig(output/'净值与回撤.png',dpi=135)
    plt.close(fig)
    pd.DataFrame(annual).to_csv(output/'连续账户逐年.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(monthly).to_csv(output/'六月起月末资金.csv',index=False,encoding='utf-8-sig')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    panel,gold,calendar,latest,adjusted,audit = market_inputs()
    panel,original = dividend_backtest_inputs(ROOT,panel,latest)
    tests = choices(panel,gold,calendar,latest,adjusted,audit,original)
    tests.to_csv(OUT/'黄金逐周判定.csv',index=False,encoding='utf-8-sig')
    print(tests.to_string(index=False),flush=True)
    if not args.audit_only:
        eligible = tests[tests.eligible]
        schedules = {SAME:eligible[eligible.due.eq(eligible.dividend_exit)], LATER:eligible}
        run_accounts(panel,gold,calendar,latest,original,schedules)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
