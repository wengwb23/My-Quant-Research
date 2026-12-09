"""Use a verified, accumulating exchange-traded money fund for S003's full cash months."""
import json

import pandas as pd
from threadpoolctl import threadpool_limits

from etf_dividend_backtest import dividend_backtest_inputs
from research_current_gold_defense import ROOT, ensure, plt
from research_s003_dividend_diversification import performance_files
from research_s003_product_attribution import BASE, OUT as PRIOR, STORE, market_inputs


OUT=ROOT/'research/results/research_s003_cash_money_etf_results'
CODE='511880.SH'
RULE='纯现金月银华日利'
FIELDS=['date','ts_code','close','adj_close','adj_factor','vol','amount']


def screen():
    catalog=pd.read_parquet(STORE/'catalog.parquet')
    pool=catalog[catalog.fund_type.eq('货币型')]
    rows=[]
    for item in pool.itertuples():
        quotes=pd.read_parquet(STORE/'daily'/f'{item.ts_code}.parquet',columns=FIELDS)
        rows.append(dict(code=item.ts_code,name=item.name,list_date=item.list_date,delist_date=item.delist_date,
                         quote_count=len(quotes),first_quote=quotes.date.min(),last_quote=quotes.date.max(),
                         median_price=quotes.close.median(),adjustment_values=quotes.adj_factor.nunique(),
                         used=item.ts_code==CODE,
                         reason='本次实测，计价及现金分红可核对' if item.ts_code==CODE else '现金分配流水未核全'))
    return pd.DataFrame(rows)


def month_coverage(panel,calendar,latest,audit):
    dates=calendar.union(pd.DatetimeIndex(panel.date.unique())).sort_values()
    money=panel[panel.ts_code.eq(CODE)].set_index('date').sort_index()
    rows=[]
    for signal in audit.index[~audit.original]:
        entry=dates[dates.get_loc(signal)+1]
        stop=next((d for d in dates[dates>entry] if d.to_period('M')!=entry.to_period('M')),pd.Timestamp.max)
        observed=dates[(dates>=entry)&(dates<=min(stop,latest))]
        q=money.reindex(observed)
        if not (q.close.gt(0)&q.vol.gt(0)&q.adj_factor.gt(0)).all():
            raise ValueError(f'{entry.date()} cash holding marks incomplete')
        price=q.close.iloc[0]
        rows.append(dict(signal=signal,entry=entry,reset=stop if stop<=latest else pd.NaT,
                         buy_mark=price,min_one_lot_with_fee=100*price+max(5.,100*price*.0005),
                         gross_to_reset=q.adj_close.iloc[-1]/q.adj_close.iloc[0]-1,
                         sessions=len(observed)))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    screen().to_csv(OUT/'货币ETF历史覆盖.csv',index=False,encoding='utf-8-sig')
    panel,gold,calendar,latest,_,audit=market_inputs()
    quotes=pd.read_parquet(STORE/'daily'/f'{CODE}.parquet',columns=FIELDS)
    panel=pd.concat([quotes[quotes.date.isin(panel.date)],panel],ignore_index=True).drop_duplicates(
        ['date','ts_code'],keep='last')
    panel,original=dividend_backtest_inputs(ROOT,panel,latest)
    month=month_coverage(panel,calendar,latest,audit)
    month.to_csv(OUT/'现金月一手门槛与毛收益.csv',index=False,encoding='utf-8-sig')
    allowed=set(month.signal)
    print(month.to_string(index=False),flush=True)

    def liquid_fund(target,p,g):
        ref=original(target,p,g)
        if ref['branch']=='cash' and pd.Timestamp(ref['signal_date']) in allowed:
            return {**ref,'branch':'money_etf_research','targets':[{'code':CODE,'target_weight':1.}]}
        return ref

    windows={'2020起':pd.Timestamp('2020-01-01'),
             **{f'近{n}年':latest-pd.DateOffset(years=n) for n in (5,3,1)},
             '2026六月起':pd.Timestamp('2026-06-01')}
    baseline=pd.read_csv(PRIOR/'账户指标.csv')
    rows,curves,signals=[],{},{}
    for window,start in windows.items():
        for capital in (10000,100000):
            hit=baseline[baseline.strategy.eq(BASE)&baseline.window.eq(window)&baseline.capital.eq(capital)&
                         baseline.end.eq(str(latest.date()))&baseline.requested_start.eq(str(start.date()))]
            if len(hit)!=1:
                raise ValueError(f'No comparable baseline ledger: {window} {capital} {latest.date()}')
            folder=ROOT/hit.iloc[0].source
            base_stats=json.loads((folder/'summary.json').read_text(encoding='utf8'))
            candidate=OUT/f'{window}_{capital}'
            stats=ensure(panel,latest,gold=gold,calendar=calendar,capital=capital,start=start,
                         signals=signals,research_output=candidate,target_transform=liquid_fund)
            for rule,metrics,path in ((BASE,base_stats,folder),(RULE,stats,candidate)):
                record,nav=performance_files(window,start,capital,rule,1,metrics,path)
                rows.append(dict(record,source=str(path.relative_to(ROOT))))
                curves[window,capital,rule]=nav.value
            print(window,capital,f'{base_stats["net_return"]:+.2%}',f'{stats["net_return"]:+.2%}',flush=True)
    pd.DataFrame(rows).to_csv(OUT/'账户指标.csv',index=False,encoding='utf-8-sig')
    annual,monthly=[],[]
    fig,axes=plt.subplots(3,2,figsize=(12,8),layout='constrained')
    for i,capital in enumerate((10000,100000)):
        for rule,label in ((BASE,'Idle cash'),(RULE,'Money ETF')):
            long=curves['2020起',capital,rule]
            june=curves['2026六月起',capital,rule]
            for ax,series in zip(axes[:,i],[long,100*(long/long.cummax().clip(lower=capital)-1),june],strict=True):
                ax.plot(series,label=label)
                ax.grid(alpha=.15)
            end=long.groupby(long.index.year).last()
            annual.extend(dict(capital=capital,rule=rule,year=year,net_return=value)
                          for year,value in (end/end.shift(fill_value=capital)-1).items())
            monthly.extend(dict(capital=capital,rule=rule,month=str(period),balance=value)
                           for period,value in june.groupby(june.index.to_period('M')).last().items())
        axes[0,i].set_title(f'CNY {capital:,} | From 2020')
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
