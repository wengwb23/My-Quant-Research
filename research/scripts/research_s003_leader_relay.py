"""Audit short relative strength and test a fixed two-comparison S003 entry gate."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from etf_dividend_backtest import dividend_backtest_inputs
from etf_dividend_shadow import read_snapshot
from research_current_gold_defense import ROOT, ensure, plt
from research_s003_dividend_diversification import load_data, performance_files
from research_s003_share_confirmation import pools_and_calendar


RESULTS = ROOT/'research/results'
PRIOR = RESULTS/'research_s003_trigger_breadth_results'
OUT = RESULTS/'research_s003_leader_relay_results'
BASE, RELAY = '原红利接力', '龙头双相对确认'
MARKET = '510300.SH'


def signal_panel(store, base, latest):
    pools,_ = pools_and_calendar()
    codes = set().union(*pools.values()) | {MARKET}
    columns = ['date','ts_code','adj_close']
    archives = [store/'daily'/f'{code}.parquet' for code in codes]
    updates = ROOT/'data/etf_daily_updates'
    archives += sorted((updates/'expanded_cash').glob('*.parquet'))
    frozen = []
    for file in sorted((ROOT/'etf_daily_output/dividend_shadow').glob('[0-9]'*8+'.json')):
        snap = read_snapshot(file)
        date = pd.Timestamp(snap['signal_date'])
        for row in snap.get('pool',[]):
            if row['representative']:
                frozen.append(dict(date=date,ts_code=row['code'],adj_close=row['adj_close']))
    quotes = pd.concat([*[pd.read_parquet(file,columns=columns) for file in archives if file.is_file()],
                        base[columns],pd.DataFrame(frozen,columns=columns)],ignore_index=True)
    quotes = quotes[quotes.ts_code.isin(codes)].drop_duplicates(['date','ts_code'],keep='last')
    days = pd.DatetimeIndex(sorted(base.date.unique()))
    close = quotes.pivot(index='date',columns='ts_code',values='adj_close').reindex(days)
    audit = pd.read_csv(PRIOR/'触发指数覆盖.csv',parse_dates=['signal'])
    audit = audit[audit.signal.lt(latest)]
    event = pd.read_csv(RESULTS/'research_s003_timing_placebo_results'/'现金月统一持有收益.csv',
                        parse_dates=['signal']).set_index('signal')
    out = []
    for row in audit.itertuples():
        reps = pools[row.signal]
        if row.leader not in reps or len(reps) != row.index_count:
            raise ValueError(f'{row.signal.date()} 红利池与归档不符')
        peers = [code for code in reps if code!=row.leader]
        sample = close.loc[:row.signal,[row.leader,MARKET,*peers]].tail(6)
        ret = (sample.iloc[-1]/sample.iloc[0]-1).where(sample.gt(0).all())
        n = ret[peers].count()
        # Keep the out-of-leader comparator on the same full universe.
        peer_median = ret[peers].median() if n==len(peers) else np.nan
        vs_market = ret[row.leader]-ret[MARKET]
        vs_peers = ret[row.leader]-peer_median
        status = ('无法判定' if pd.isna(vs_market) or pd.isna(vs_peers) else
                  '双确认' if vs_market>0 and vs_peers>0 else '只强于大盘' if vs_market>0 else
                  '只强于同类' if vs_peers>0 else '均未领先')
        row_data = dict(signal=row.signal,trigger=row.original_trigger,leader=row.leader,indexes=len(reps),
                        peer_quotes=n,leader_r5=ret[row.leader],market_r5=ret[MARKET],peer_r5=peer_median,
                        vs_market=vs_market,vs_peers=vs_peers,state=status,
                        leader_month_gross=row.leader_gross_month)
        if row.signal in event.index:
            ref = event.loc[row.signal]
            row_data['archived_exit_gross'] = ref.gross if ref.code==row.leader else np.nan
        out.append(row_data)
    return pd.DataFrame(out)


def main():
    OUT.mkdir(exist_ok=True)
    store,base,gold,calendar,latest = load_data()
    audit = signal_panel(store,base,latest)
    audit.to_csv(OUT/'龙头相对强弱逐月.csv',index=False,encoding='utf-8-sig')
    print(audit.groupby(['trigger','state']).size().to_string(),flush=True)
    print(audit.tail(8).to_string(index=False),flush=True)
    blocked = set(audit.loc[audit.trigger & ~audit.state.isin(['双确认','无法判定']),'signal'])
    prices, original = dividend_backtest_inputs(ROOT,base,latest)
    signals, monthly = {}, {}

    def confirmed(target, panel, catalog):
        date = pd.Timestamp(target['signal_date'])
        if date not in monthly:
            monthly[date] = original(target,panel,catalog)
        plan = monthly[date]
        if date in blocked and plan['branch']=='dividend_research':
            return {**plan,'branch':'cash','targets':[],'research_weekly_exit':False}
        return plan

    windows = {'2020起':pd.Timestamp('2020-01-01'),
               **{f'近{years}年':latest-pd.DateOffset(years=years) for years in (5,3,1)},
               '2026六月起':pd.Timestamp('2026-06-01')}
    prior = pd.read_csv(PRIOR/'账户指标.csv')
    results, histories = [], {}
    for window,start in windows.items():
        for capital in (10000,100000):
            for name in (BASE,RELAY):
                old = prior[prior.window.eq(window)&prior.strategy.eq(BASE)&prior.capital.eq(capital)]
                if name==BASE and len(old)==1 and old.iloc[0].end==str(latest.date()):
                    source=ROOT/old.iloc[0].source
                    stats=json.loads((source/'summary.json').read_text(encoding='utf8'))
                else:
                    source=OUT/f'{window}_{name}_{capital}'
                    stats=ensure(prices,latest,gold=gold,calendar=calendar,capital=capital,start=start,
                                 signals=signals,research_output=source,target_transform=confirmed if name==RELAY else original)
                row,nav=performance_files(window,start,capital,name,1,stats,source)
                results.append(dict(row,source=str(source.relative_to(ROOT))))
                histories[window,capital,name]=nav.value
                print(window,name,capital,f'{stats["net_return"]:+.2%}',flush=True)
    pd.DataFrame(results).to_csv(OUT/'账户指标.csv',index=False,encoding='utf-8-sig')
    fig,axes=plt.subplots(3,2,figsize=(12,8),layout='constrained')
    balances=[]
    for col,cap in enumerate((10000,100000)):
        for name,label in ((BASE,'Original'),(RELAY,'Two relative-strength checks')):
            nav=histories['2020起',cap,name]
            june=histories['2026六月起',cap,name]
            for ax,series in zip(axes[:,col],[nav,(nav/nav.cummax().clip(lower=cap)-1)*100,june],strict=True):
                ax.plot(series,label=label)
                ax.grid(alpha=.18)
            balances.extend(dict(capital=cap,strategy=name,month=str(month),balance=value)
                            for month,value in june.groupby(june.index.to_period('M')).last().items())
        axes[0,col].set_title(f'CNY {cap:,} | From 2020')
        axes[0,col].legend(frameon=False)
        axes[1,col].set_title('Drawdown (%)')
        axes[2,col].set_title('June 2026 | Cash start')
    fig.savefig(OUT/'净值与回撤.png',dpi=130)
    plt.close(fig)
    pd.DataFrame(balances).to_csv(OUT/'六月起月末资金.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
