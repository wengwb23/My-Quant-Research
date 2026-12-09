"""Explain red sleeve stops using contemporaneous peer and broad market returns."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from etf_dividend_backtest import dividend_backtest_inputs
from etf_dividend_shadow import exposure
from etf_review_candidate import weekly_exits
from research_current_gold_defense import ROOT, plt
from research_s003_product_attribution import PROXIES, market_inputs, pools_and_calendar


OUT = ROOT/'research/results/research_s003_exit_comovement_results'


def compare(log_prices, dates, leader, peers):
    if len(dates) != 2 or any(pd.isna(d) for d in dates):
        return np.nan, np.nan, np.nan, 0
    values = log_prices.loc[list(dates), [leader, *peers, PROXIES[0]]]
    returns = values.iloc[1] - values.iloc[0]
    peer_returns = returns[peers].dropna()
    median = peer_returns.median() if len(peer_returns) == len(peers) else np.nan
    return returns[leader], median, returns[PROXIES[0]], len(peer_returns)


def summarize(records):
    partitions = {'实际周退':records[records.actual], '同行模拟周退':records[~records.actual]}
    results = []
    for group, rows in partitions.items():
        obs = rows.dropna(subset=['peer_pre','post_five','peer_post_five','market_post_five']).copy()
        obs['peer_pre_down'] = obs.peer_pre.lt(0)
        obs['post_five_down'] = obs.post_five.lt(0)
        obs['excess_peers'] = obs.post_five - obs.peer_post_five
        obs['excess_market'] = obs.post_five - obs.market_post_five
        for down, samples in obs.groupby('peer_pre_down'):
            cols = ['post_five','peer_post_five','market_post_five','post_five_down',
                    'excess_peers','excess_market']
            monthly = samples.groupby('signal')[cols].mean()
            results.append(dict(group=group, peer_pre_down=down, events=len(samples),
                                months=len(monthly), **monthly.mean().to_dict()))
    return pd.DataFrame(results)


def within_month_comparison(records):
    eligible=records[~records.actual].dropna(subset=['peer_pre','post_five','peer_post_five']).copy()
    eligible['peer_pre_down']=eligible.peer_pre.lt(0)
    eligible['excess_peers']=eligible.post_five-eligible.peer_post_five
    output=[]
    for window,sample in [('所有五日',eligible),('五日不跨调仓',eligible[~eligible.five_crosses_month])]:
        monthly=sample.groupby(['signal','peer_pre_down'])[['post_five','excess_peers']].mean()
        down=monthly.xs(True,level='peer_pre_down')
        other=monthly.xs(False,level='peer_pre_down')
        differences=(down-other).dropna()
        for signal,r in differences.iterrows():
            output.append(dict(window=window,signal=signal,**r.to_dict()))
    return pd.DataFrame(output)


def main():
    OUT.mkdir(exist_ok=True)
    panel,gold,calendar,latest,adj,audit=market_inputs()
    pools,_=pools_and_calendar()
    _,original=dividend_backtest_inputs(ROOT,panel,latest)
    calendar=calendar.union(adj.index).sort_values()
    log_prices=np.log(adj.where(adj.gt(0)))
    rows,coverage=[],[]
    for signal,event in audit.iterrows():
        entry=calendar[calendar.get_loc(signal)+1]
        stop=next((d for d in calendar[calendar>entry] if d.month!=entry.month),pd.Timestamp.max)
        pool=pools[signal]
        model=original({'signal_date':signal,'branch':'low_volatility'},panel,gold)
        assert (model['branch']=='dividend_research')==event.original
        targets=[]
        for code in pool:
            if event.original and code==event.leader:
                row=model['targets'][0]
            else:
                row=dict(code=code,**exposure(adj.loc[:signal].tail(253),code))
            if row['weekly_exit_ready']:
                targets.append(row)
        model={'branch':'dividend_research','research_weekly_exit':True,'targets':targets}
        exits=weekly_exits(model,adj,calendar,entry,stop,latest)
        coverage.append(dict(signal=signal,entry=entry,original=event.original,indexes=len(pool),
                             fitted=len(targets),exit_count=sum(map(len,exits.values()))))
        for due,codes in exits.items():
            loc=calendar.get_loc(due)
            check=calendar[loc-1]
            pre_mark=calendar[loc-6]
            end_five=calendar[loc+5] if loc+5<len(calendar) and calendar[loc+5]<=latest else pd.NaT
            end_month=stop if stop<=latest else pd.NaT
            for code in codes:
                peers=[c for c in pool if c!=code]
                own,red,market,n_pre=compare(log_prices,[pre_mark,check],code,peers)
                post,post_red,post_market,n_post=compare(log_prices,[due,end_five],code,peers)
                to_month,*_=compare(log_prices,[due,end_month],code,peers)
                rows.append(dict(signal=signal,entry=entry,actual=event.original and code==event.leader,
                                 code=code,check=check,due=due,pre_mark=pre_mark,end_five=end_five,
                                 end_month=end_month,peer_count=len(peers),prior_peer_quotes=n_pre,
                                 later_peer_quotes=n_post,pre_five=own,peer_pre=red,market_pre=market,
                                 post_five=post,peer_post_five=post_red,market_post_five=post_market,
                                 post_to_month=to_month,five_crosses_month=pd.notna(end_five) and end_five>=stop))
    records=pd.DataFrame(rows)
    summary=summarize(records)
    for name,table in [('全部退出事件',records),('条件表现',summary),('样本覆盖',pd.DataFrame(coverage)),
                       ('同行同月配对',within_month_comparison(records))]:
        table.to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig')
    actual=records[records.actual]
    print(actual.to_string(index=False),flush=True)
    print(summary.to_string(index=False),flush=True)
    print('quotes',len(records),records.peer_pre.notna().sum(),records.peer_post_five.notna().sum(),flush=True)
    fig,ax=plt.subplots(figsize=(11,4),layout='constrained')
    x=np.arange(len(actual))
    ax.bar(x-.23,100*actual.post_five,width=.23,label='Held ETF')
    ax.bar(x,100*actual.peer_post_five,width=.23,label='Dividend peers')
    ax.bar(x+.23,100*actual.market_post_five,width=.23,label='CSI 300 ETF')
    ax.set_xticks(x,actual.due.dt.strftime('%Y-%m-%d'),rotation=25)
    ax.set_ylabel('Next five-session log return (%)')
    ax.axhline(0,color='#555555',linewidth=.8)
    ax.grid(axis='y',alpha=.2)
    ax.legend(frameon=False)
    fig.savefig(OUT/'周退后五日对照.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
