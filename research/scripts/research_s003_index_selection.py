"""Test one fixed monthly ranking rule while keeping S003 trade dates fixed."""
import json

import pandas as pd
from threadpoolctl import threadpool_limits

from etf_dividend_backtest import dividend_backtest_inputs
from etf_review_candidate import weekly_exits
from research_current_gold_defense import ROOT, ensure, plt
from research_s003_dividend_diversification import performance_files
from research_s003_product_attribution import BASE, OUT as PRIOR, market_inputs


OUT=ROOT/'research/results/research_s003_index_selection_results'
RULE='双20日领先才换指数'


def selections(prices, audit):
    rows=[]
    for day,item in audit[audit.original].iterrows():
        alternative=item.cross
        compared=pd.notna(alternative)
        earlier=later=float('nan')
        if compared:
            p=prices.loc[:day,[alternative,item.leader]].tail(41)
            endpoints=p.iloc[[0,20,40]]
            compared=len(p)==41 and endpoints.gt(0).all().all()
            if compared:
                r= endpoints.iloc[1]/endpoints.iloc[0]-1
                s= endpoints.iloc[2]/endpoints.iloc[1]-1
                earlier=float(r[alternative]-r[item.leader])
                later=float(s[alternative]-s[item.leader])
        switch=bool(compared and earlier>0 and later>0)
        rows.append(dict(signal=day,leader=item.leader,alternative=alternative,
                         ready=compared,early_excess=earlier,late_excess=later,
                         switch=switch,selected=alternative if switch else item.leader))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    base,gold,calendar,latest,adj,audit=market_inputs()
    decisions=selections(adj,audit)
    episodes=pd.read_csv(PRIOR/'同日配对收益.csv',parse_dates=['signal'])
    episode=episodes.loc[episodes.kind.eq('cross'),['signal','entry','end','alternative_minus_leader']]
    decisions=decisions.merge(episode,on='signal',how='left',validate='one_to_one')
    decisions.to_csv(OUT/'逐月指数选择.csv',index=False,encoding='utf-8-sig')
    print(decisions[decisions.switch|decisions.signal.eq(decisions.signal.max())].to_string(index=False),flush=True)
    switches=decisions[decisions.switch].set_index('signal').selected.to_dict()
    panel,original=dividend_backtest_inputs(ROOT,base,latest)
    archived={}

    def target_rule(target,p,catalog):
        day=pd.Timestamp(target['signal_date'])
        if day not in archived:
            archived[day]=original(target,p,catalog)
        ref=archived[day]
        if day not in switches or ref['branch']!='dividend_research':
            return ref
        return {**ref,'targets':[dict(code=switches[day],target_weight=1.)],
                'research_weekly_exit':False,'switch_index':True}

    trade_days=adj.index.union(calendar).sort_values()
    def exits_for(start):
        def exits(target,data,dates,entry,latest):
            if not target.get('switch_index') or entry<start:
                return []
            signal=pd.Timestamp(target['signal_date'])
            after=trade_days[trade_days>entry]
            stop=next((day for day in after if day.to_period('M')!=entry.to_period('M')),pd.Timestamp.max)
            planned=weekly_exits(archived[signal],adj,trade_days,entry,stop,latest)
            return [(trade_days[trade_days.get_loc(day)-1],day,[]) for day in planned if day<=latest]
        return exits

    windows={'2020起':pd.Timestamp('2020-01-01'),
             **{f'近{n}年':latest-pd.DateOffset(years=n) for n in (5,3,1)},
             '2026六月起':pd.Timestamp('2026-06-01')}
    prior=pd.read_csv(PRIOR/'账户指标.csv')
    signals,curves,rows={}, {}, []
    for window,start in windows.items():
        for cap in (10000,100000):
            for rule in (BASE,RULE):
                old=prior[prior.strategy.eq(BASE)&prior.window.eq(window)&prior.capital.eq(cap)&
                          prior.end.eq(str(latest.date()))&prior.requested_start.eq(str(start.date()))]
                if rule==BASE and len(old)==1:
                    folder=ROOT/old.iloc[0].source
                    stats=json.loads((folder/'summary.json').read_text(encoding='utf8'))
                else:
                    folder=OUT/f'{window}_{rule}_{cap}'
                    stats=ensure(panel,latest,gold=gold,calendar=calendar,capital=cap,start=start,
                                 signals=signals,research_output=folder,
                                 target_transform=target_rule if rule==RULE else original,
                                 additional_plans=exits_for(start) if rule==RULE else None)
                row,nav=performance_files(window,start,cap,rule,1,stats,folder)
                rows.append(dict(row,source=str(folder.relative_to(ROOT))))
                curves[window,cap,rule]=nav.value
                print(window,cap,rule,f'{stats["net_return"]:+.2%}',flush=True)
    pd.DataFrame(rows).to_csv(OUT/'账户指标.csv',index=False,encoding='utf-8-sig')
    fig,axes=plt.subplots(3,2,figsize=(12,8),layout='constrained')
    annual,monthly=[],[]
    for i,cap in enumerate((10000,100000)):
        for rule,label in ((BASE,'Original'),(RULE,'Two-window index choice')):
            nav=curves['2020起',cap,rule]
            june=curves['2026六月起',cap,rule]
            for ax,data in zip(axes[:,i],[nav,(nav/nav.cummax().clip(lower=cap)-1)*100,june],strict=True):
                ax.plot(data,label=label)
                ax.grid(alpha=.15)
            yearly=nav.groupby(nav.index.year).last()
            annual.extend(dict(capital=cap,strategy=rule,year=year,net_return=v)
                          for year,v in (yearly/yearly.shift(fill_value=cap)-1).items())
            monthly.extend(dict(capital=cap,strategy=rule,month=str(m),balance=v)
                           for m,v in june.groupby(june.index.to_period('M')).last().items())
        axes[0,i].set_title(f'CNY {cap:,} | From 2020')
        axes[0,i].legend(frameon=False)
        axes[1,i].set_title('Drawdown (%)')
        axes[2,i].set_title('June 2026 | Cash start')
    fig.savefig(OUT/'净值与回撤.png',dpi=135)
    plt.close(fig)
    pd.DataFrame(annual).to_csv(OUT/'连续账户逐年.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(monthly).to_csv(OUT/'六月起月末资金.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
