"""Point-in-time market tail states and the S003 lagging-leader entry test."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from etf_dividend_backtest import dividend_backtest_inputs
from etf_dividend_shadow import read_snapshot
from research_current_gold_defense import ROOT, ensure, plt
from research_s003_dividend_diversification import load_data, performance_files
from research_s003_share_confirmation import pools_and_calendar


RESULTS=ROOT/'research/results'
OUT=RESULTS/'research_s003_market_shocks_results'
PRIOR=RESULTS/'research_s003_leader_relay_results'
PROXIES=['510300.SH','510500.SH','512100.SH']
BASE, SHOCK='原红利接力','宽基上冲防误判'


def trailing_percentiles(values, minimum=252):
    def rank(x):
        return float(((x[:-1]<x[-1]).sum()+.5*(x[:-1]==x[-1]).sum())/minimum)
    return pd.DataFrame({
        col: values[col].dropna().rolling(minimum+1,min_periods=minimum+1).apply(rank,raw=True)
        for col in values
    }).reindex(values.index)


def detection(store, base):
    pools,_=pools_and_calendar()
    codes=set().union(*pools.values())|set(PROXIES)
    fields=['date','ts_code','adj_close','amount']
    cache=ROOT/'data/etf_daily_updates'
    sources=[store/'daily'/f'{code}.parquet' for code in sorted(codes)]
    sources+=sorted((cache/'expanded_cash').glob('*.parquet'))+sorted(cache.glob('*_prices.parquet'))
    frozen=[]
    for file in sorted((ROOT/'etf_daily_output/dividend_shadow').glob('[0-9]'*8+'.json')):
        snap=read_snapshot(file)
        for row in snap.get('pool',[]):
            if row['representative']:
                frozen.append(dict(date=pd.Timestamp(snap['signal_date']),ts_code=row['code'],
                                   adj_close=row['adj_close']))
    quotes=pd.concat([*[pd.read_parquet(p,columns=fields) for p in sources if p.is_file()],
                      base[fields],pd.DataFrame(frozen,columns=fields)],ignore_index=True)
    quotes=quotes[quotes.ts_code.isin(codes)].drop_duplicates(['date','ts_code'],keep='last')
    days=pd.DatetimeIndex(sorted(base.date.unique()))
    px=quotes.pivot(index='date',columns='ts_code',values='adj_close').reindex(days)
    amt=quotes.pivot(index='date',columns='ts_code',values='amount').reindex(days)[PROXIES]
    returns=px.pct_change(5,fill_method=None)
    risk_ranks=trailing_percentiles(returns[PROXIES])
    v5=amt.rolling(5,min_periods=5).mean()
    v20=amt.shift(5).rolling(20,min_periods=20).mean()
    volume_ranks=trailing_percentiles(v5.div(v20.where(v20.gt(0))))
    market=risk_ranks.median(axis=1,skipna=False)
    volume=volume_ranks.median(axis=1,skipna=False)
    event=pd.Series('常态',index=days)
    event.loc[market.ge(.90)]='宽基上行异常'
    event.loc[market.le(.10)]='宽基下行异常'
    event.loc[market.isna()]='样本不足'
    day_panel=pd.DataFrame(dict(market_percentile=market,volume_percentile=volume,market_state=event))
    for c in PROXIES:
        day_panel[f'{c}_r5']=returns[c]
        day_panel[f'{c}_r5_percentile']=risk_ranks[c]
        day_panel[f'{c}_volume_percentile']=volume_ranks[c]
    month=pd.read_csv(PRIOR/'龙头相对强弱逐月.csv',parse_dates=['signal'])
    rows=[]
    for m in month.itertuples():
        dt=m.signal
        peers=[code for code in pools[dt] if code!=m.leader]
        past=returns.loc[dt,PROXIES]
        broad_return=past.median() if past.notna().all() else np.nan
        relative=returns.loc[dt,peers]-broad_return
        fraction=(relative.gt(0).mean() if relative.notna().all() else np.nan)
        spread=returns[m.leader]-returns[PROXIES[0]]
        improving=spread.at[dt]>spread.shift(5).at[dt] if pd.notna(spread.shift(5).at[dt]) else None
        blocked=bool(m.trigger and event.at[dt]=='宽基上行异常' and fraction<=.5 and m.vs_market<=0)
        rows.append(dict(signal=dt,original_trigger=m.trigger,leader=m.leader,pool=len(peers)+1,
                         red_peer_valid=int(relative.notna().sum()),red_participation=fraction,
                         market_state=event.at[dt],price_rank=market.at[dt],vol_rank=volume.at[dt],
                         leader_vs_300=m.vs_market,leader_relative_improving=improving,
                         blocked=blocked,month_gross=m.leader_month_gross,
                         archived_exit_gross=m.archived_exit_gross))
    return day_panel,pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    store,base,gold,calendar,latest=load_data()
    daily,events=detection(store,base)
    daily=daily.loc['2020-01-01':latest]
    daily.to_csv(OUT/'宽基逐日状态.csv',encoding='utf-8-sig',index_label='date')
    events.to_csv(OUT/'红利接力逐月诊断.csv',index=False,encoding='utf-8-sig')
    print(daily.market_state.value_counts().to_string(),flush=True)
    print(events[events.blocked|events.signal.eq(events.signal.max())].to_string(index=False),flush=True)
    blocked=set(events.loc[events.blocked,'signal'])
    prices,original=dividend_backtest_inputs(ROOT,base,latest)
    targets,signals={},{}

    def candidate(target,p,catalog):
        day=pd.Timestamp(target['signal_date'])
        if day not in targets:
            targets[day]=original(target,p,catalog)
        record=targets[day]
        if record['branch']=='dividend_research' and day in blocked:
            return {**record,'branch':'cash','targets':[],'research_weekly_exit':False}
        return record

    prior=pd.read_csv(PRIOR/'三方案完整账户指标.csv')
    windows={'2020起':pd.Timestamp('2020-01-01'),
             **{f'近{n}年':latest-pd.DateOffset(years=n) for n in (5,3,1)},
             '2026六月起':pd.Timestamp('2026-06-01')}
    rows,curves={},{}
    for window,start in windows.items():
        for cap in (10000,100000):
            for name in (BASE,SHOCK):
                prev=prior[prior.window.eq(window)&prior.strategy.eq(BASE)&prior.capital.eq(cap)&prior.end.eq(str(latest.date()))]
                if name==BASE and len(prev)==1:
                    source=ROOT/prev.iloc[0].source
                    stats=json.loads((source/'summary.json').read_text(encoding='utf8'))
                else:
                    source=OUT/f'{window}_{name}_{cap}'
                    stats=ensure(prices,latest,gold=gold,calendar=calendar,capital=cap,start=start,
                                 signals=signals,research_output=source,target_transform=candidate if name==SHOCK else original)
                row,nav=performance_files(window,start,cap,name,1,stats,source)
                rows[window,name,cap]=dict(row,source=str(source.relative_to(ROOT)))
                curves[window,cap,name]=nav.value
                print(window,name,cap,f'{stats["net_return"]:+.2%}',flush=True)
    pd.DataFrame(rows.values()).to_csv(OUT/'账户指标.csv',index=False,encoding='utf-8-sig')
    fig,axes=plt.subplots(3,2,figsize=(12,8),layout='constrained')
    balances=[]
    for col,cap in enumerate((10000,100000)):
        for name,label in ((BASE,'Original'),(SHOCK,'Market shock filter')):
            x=curves['2020起',cap,name]; y=curves['2026六月起',cap,name]
            for ax,v in zip(axes[:,col],[x,(x/x.cummax().clip(lower=cap)-1)*100,y],strict=True):
                ax.plot(v,label=label); ax.grid(alpha=.18)
            balances.extend(dict(capital=cap,strategy=name,month=str(month),balance=balance)
                            for month,balance in y.groupby(y.index.to_period('M')).last().items())
        axes[0,col].set_title(f'CNY {cap:,} | From 2020')
        axes[0,col].legend(frameon=False)
        axes[1,col].set_title('Drawdown (%)')
        axes[2,col].set_title('June 2026 | Cash start')
    fig.savefig(OUT/'净值与回撤.png',dpi=135)
    plt.close(fig)
    pd.DataFrame(balances).to_csv(OUT/'六月起月末资金.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
