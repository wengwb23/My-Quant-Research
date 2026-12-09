"""Test a two-week relative weakness exit in S003's red sleeve."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from etf_dividend_backtest import dividend_backtest_inputs
from etf_review_candidate import weekly_exits
from research_current_gold_defense import ROOT, ensure, plt
from research_s003_dividend_diversification import performance_files
from research_s003_product_attribution import BASE, OUT as PRIOR, market_inputs, pools_and_calendar


OUT = ROOT/'research/results/research_s003_relative_exit_results'
CANDIDATE = '同行连续落后退出'


def relative_signals(panel, gold, calendar, latest, adjusted, audit, original):
    pools, _ = pools_and_calendar()
    calendar = calendar.union(adjusted.index).sort_values()
    weeks, episodes = [], []
    for signal, event in audit[audit.original].iterrows():
        entry = calendar[calendar.get_loc(signal)+1]
        stop = next((d for d in calendar[calendar > entry] if d.month != entry.month), pd.Timestamp.max)
        model = original({'signal_date':signal,'branch':'low_volatility'},panel,gold)
        leader = model['targets'][0]['code']
        assert model['branch']=='dividend_research' and leader==event.leader
        peers = [code for code in pools[signal] if code != leader]
        assert len(peers) >= 2 and len(peers) == len(pools[signal])-1
        baseline_due = min([stop, *weekly_exits(model,adjusted,calendar,entry,stop,latest)])
        previous = [entry]
        candidate_due = pd.NaT
        for check in calendar[(calendar>entry)&(calendar<=latest)]:
            next_position = calendar.get_loc(check)+1
            if next_position == len(calendar):
                break
            due = calendar[next_position]
            if due >= stop or due >= baseline_due:
                break
            if due.to_period('W') == check.to_period('W'):
                continue
            previous.append(check)
            if len(previous)<3:
                continue
            dates = previous[-3:]
            marks = adjusted.reindex(index=dates,columns=[leader,*peers])
            valid = marks.gt(0).all()
            ready = bool(valid.all())
            first = last = np.nan
            if ready:
                returns = np.log(marks).diff().iloc[1:]
                relative = returns[leader] - returns[peers].median(axis=1)
                first,last = relative
            hit = ready and first<0 and last<0
            weeks.append(dict(signal=signal,entry=entry,code=leader,first_mark=dates[0],middle=dates[1],
                              check=check,due=due,peers=len(peers),valid_peers=int(valid[peers].sum()),
                              missing_codes='|'.join(valid.index[~valid]),ready=ready,
                              first_relative=first,last_relative=last,hit=hit))
            if hit:
                candidate_due=due
                break
        counterfactual = np.nan
        if pd.notna(candidate_due) and baseline_due<=latest:
            endpoint = adjusted.loc[[candidate_due,baseline_due],leader]
            if not endpoint.gt(0).all():
                raise ValueError(f'Incomplete exit marks for {signal.date()}')
            counterfactual=endpoint.iloc[1]/endpoint.iloc[0]-1
        episodes.append(dict(signal=signal,entry=entry,code=leader,indexes=len(peers)+1,
                             baseline_exit=baseline_due if baseline_due<=latest else pd.NaT,
                             candidate_exit=candidate_due, price_return_after_candidate=counterfactual))
    return pd.DataFrame(weeks),pd.DataFrame(episodes)


def run_accounts(panel,gold,calendar,latest,original,schedule):
    baseline = pd.read_csv(PRIOR/'账户指标.csv')
    intervals = {'2020起':pd.Timestamp('2020-01-01'),
                 **{f'近{n}年':latest-pd.DateOffset(years=n) for n in (5,3,1)},
                 '2026六月起':pd.Timestamp('2026-06-01')}
    rows,navs,signals={}, {}, {}
    key = hashlib.sha256(repr(sorted(schedule.items())).encode()).hexdigest()[:12]
    for window,start in intervals.items():
        def extra_plans(model,p,dates,entry,end):
            if model['branch']=='dividend_research' and entry>=start:
                day = schedule.get(pd.Timestamp(model['signal_date']))
                if day is not None and entry<day<=end:
                    yield dates[dates.get_loc(day)-1],day,[]

        for cap in (10000,100000):
            prior = baseline[baseline.strategy.eq(BASE)&baseline.window.eq(window)&baseline.capital.eq(cap)&
                             baseline.end.eq(str(latest.date()))&baseline.requested_start.eq(str(start.date()))]
            if len(prior)!=1:
                raise ValueError(f'Baseline missing for {window}, {cap}, {latest.date()}')
            for rule in (BASE,CANDIDATE):
                if rule==BASE:
                    folder=ROOT/prior.iloc[0].source
                    stats=json.loads((folder/'summary.json').read_text(encoding='utf8'))
                else:
                    folder=OUT/key/f'{window}_{cap}'
                    stats=ensure(panel,latest,gold=gold,calendar=calendar,capital=cap,start=start,
                                 signals=signals,research_output=folder,target_transform=original,
                                 additional_plans=extra_plans)
                record,nav=performance_files(window,start,cap,rule,1,stats,folder)
                rows[window,rule,cap]=dict(record,source=str(folder.relative_to(ROOT)))
                navs[window,rule,cap]=nav.value
                print(window,cap,rule,f'{stats["net_return"]:+.2%}',flush=True)
    pd.DataFrame(rows.values()).to_csv(OUT/'账户指标.csv',index=False,encoding='utf-8-sig')
    fig,axes=plt.subplots(3,2,figsize=(12,8),layout='constrained')
    annual,monthly=[],[]
    for i,cap in enumerate((10000,100000)):
        for rule,label in ((BASE,'Original'),(CANDIDATE,'Peer-relative exit')):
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
    fig.savefig(OUT/'净值与回撤.png',dpi=135)
    plt.close(fig)
    pd.DataFrame(annual).to_csv(OUT/'连续账户逐年.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(monthly).to_csv(OUT/'六月起月末资金.csv',index=False,encoding='utf-8-sig')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-only',action='store_true')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    panel,gold,calendar,latest,adjusted,audit=market_inputs()
    panel,original=dividend_backtest_inputs(ROOT,panel,latest)
    weeks,episodes=relative_signals(panel,gold,calendar,latest,adjusted,audit,original)
    weeks.to_csv(OUT/'周度信号.csv',index=False,encoding='utf-8-sig')
    episodes.to_csv(OUT/'事件归因.csv',index=False,encoding='utf-8-sig')
    chosen=episodes.dropna(subset=['candidate_exit'])
    print('weekly checks',len(weeks),'incomplete',int((~weeks.ready).sum()),flush=True)
    print(chosen.to_string(index=False),flush=True)
    if not args.audit_only:
        run_accounts(panel,gold,calendar,latest,original,chosen.set_index('signal').candidate_exit.to_dict())


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
