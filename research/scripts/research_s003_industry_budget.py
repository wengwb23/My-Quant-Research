"""Scale S003's red sleeve by its point-in-time exposure to three industries."""
import json

import pandas as pd
from threadpoolctl import threadpool_limits

from audit_s003_dividend_industry import INDEX, ETF, SOURCE, dated_weights, industry_at, stocks_and_industry
from etf_dividend_backtest import dividend_backtest_inputs
from research_current_gold_defense import ROOT, ensure, plt
from research_s003_dividend_diversification import load_data, performance_files
from research_s003_product_attribution import BASE, OUT as PRIOR


OUT=ROOT/'research/results/research_s003_industry_budget_results'
LIMIT, CONTROL='行业风险限仓','历史平均仓位'
SECTORS={'银行','煤炭','交通运输'}


def risk_table(dates):
    files=[f for f in sorted(SOURCE.glob('*.parquet')) if f.name.startswith(tuple(INDEX.values()))]
    weights=pd.concat([pd.read_parquet(f) for f in files],ignore_index=True)
    weights['date']=pd.to_datetime(weights.trade_date.astype(str),format='%Y%m%d')
    stocks,industry=stocks_and_industry(set(weights.con_code))
    marks=stocks.reindex(dates[dates<=stocks.index.max()]).ffill(limit=5)
    day_returns=marks.pct_change(fill_method=None)
    source=pd.read_csv(PRIOR/'时点替代品.csv',parse_dates=['signal']).query('original').sort_values('signal')
    audit=[]
    prior_size=[]
    for row in source.itertuples():
        day=row.signal
        idx=next(name for name,code in ETF.items() if code==row.leader)
        other='SH' if idx=='LV' else 'LV'
        held=dated_weights(weights,day)
        score={}
        sums={}
        coverage={}
        if held is not None and day in day_returns.index:
            for name,(_,w) in held.items():
                s=industry_at(industry,day,w.index)
                if w.reindex(s.index).sum()<.95:
                    continue
                basket=w[w.index.isin(s[s.isin(SECTORS)].index)]
                if basket.empty:
                    continue
                r=day_returns.loc[:day].tail(60).reindex(columns=basket.index)
                observed=r.notna().mul(basket,axis=1).sum(axis=1)/basket.sum()
                if len(r)!=60 or observed.min()<.95:
                    continue
                contribution=r.mul(basket,axis=1).sum(axis=1).div(observed)
                score[name]=contribution.std()
                sums[name]=basket.sum()
                coverage[name]=observed.min()
        ready=idx in score and other in score and min(score.values())>0
        budget=min(1.,score[other]/score[idx]) if ready else 1.
        average=sum(prior_size)/len(prior_size) if prior_size and ready else 1.
        audit.append(dict(signal=day,leader=row.leader,ready=ready,chosen_sigma=score.get(idx),
                          other_sigma=score.get(other),chosen_sector_weight=sums.get(idx),
                          other_sector_weight=sums.get(other),chosen_min_daily_coverage=coverage.get(idx),
                          other_min_daily_coverage=coverage.get(other),target=budget,control=average))
        if ready:
            prior_size.append(budget)
    return pd.DataFrame(audit)


def main():
    OUT.mkdir(exist_ok=True)
    _,base,gold,calendar,latest=load_data()
    dates=pd.DatetimeIndex(sorted(base.date.unique()))
    risk=risk_table(dates)
    risk.to_csv(OUT/'月初仓位与风险.csv',index=False,encoding='utf-8-sig')
    print(risk.to_string(index=False),flush=True)
    prices,original=dividend_backtest_inputs(ROOT,base,latest)
    dated=risk.set_index('signal')
    memo={}

    def make_transform(rule):
        def transform(target,p,g):
            day=pd.Timestamp(target['signal_date'])
            if day not in memo:
                memo[day]=original(target,p,g)
            record=memo[day]
            if rule==BASE or day not in dated.index or record['branch']!='dividend_research':
                return record
            size=dated.at[day,'target' if rule==LIMIT else 'control']
            return {**record,'targets':[{**record['targets'][0],'target_weight':size}]}
        return transform

    intervals={'2020起':pd.Timestamp('2020-01-01'),
               **{f'近{n}年':latest-pd.DateOffset(years=n) for n in (5,3,1)},
               '2026六月起':pd.Timestamp('2026-06-01')}
    prior=pd.read_csv(PRIOR/'账户指标.csv')
    rows,navs,signals={}, {}, {}
    for rule in (BASE,LIMIT,CONTROL):
        model=make_transform(rule)
        for window,start in intervals.items():
            for cap in (10000,100000):
                prev=prior[prior.strategy.eq(BASE)&prior.window.eq(window)&prior.capital.eq(cap)&
                           prior.end.eq(str(latest.date()))&prior.requested_start.eq(str(start.date()))]
                if rule==BASE and len(prev)==1:
                    folder=ROOT/prev.iloc[0].source
                    stats=json.loads((folder/'summary.json').read_text(encoding='utf8'))
                else:
                    folder=OUT/f'{window}_{rule}_{cap}'
                    stats=ensure(prices,latest,gold=gold,calendar=calendar,capital=cap,start=start,
                                 signals=signals,research_output=folder,target_transform=model)
                record,nav=performance_files(window,start,cap,rule,1,stats,folder)
                rows[window,rule,cap]=dict(record,source=str(folder.relative_to(ROOT)))
                navs[window,rule,cap]=nav.value
                print(window,cap,rule,f'{stats["net_return"]:+.2%}',flush=True)
    pd.DataFrame(rows.values()).to_csv(OUT/'账户指标.csv',index=False,encoding='utf-8-sig')
    fig,axes=plt.subplots(3,2,figsize=(12,8),layout='constrained')
    annual,monthly=[],[]
    for i,cap in enumerate((10000,100000)):
        for rule,label in ((BASE,'Original'),(LIMIT,'Industry risk cap'),(CONTROL,'Past average weight')):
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


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
