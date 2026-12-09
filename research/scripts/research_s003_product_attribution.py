"""Cross the red-entry calendar with fixed funds and same-date substitute products."""
import argparse
import json
import os

import pandas as pd
from threadpoolctl import threadpool_limits

from etf_dividend_backtest import dividend_backtest_inputs
from etf_dividend_shadow import exposure, read_snapshot, shadow_catalog
from etf_review_candidate import weekly_exits
from research_current_gold_defense import ROOT, ensure, plt
from research_s003_dividend_diversification import load_data, performance_files
from research_s003_monthly_persistence import price_panel, pools_and_calendar


RESULTS=ROOT/'research/results'
PRIOR=RESULTS/'research_s003_monthly_persistence_results'
OUT=RESULTS/'research_s003_product_attribution_results'
STORE=ROOT/'data/etf_full_history_2010'
CACHE=ROOT/'data/etf_daily_updates'
QUOTES=CACHE/'dividend_product_research'
FIELDS=['date','ts_code','adj_close','close','adj_factor','vol','amount']
PROXIES=['510300.SH','510500.SH']
BASE,SAME,CROSS='原红利接力','换同指数产品','换不同红利指数'
FIXED=('510880.SH','512890.SH')


def pool_files(codes):
    paths=[STORE/'daily'/f'{c}.parquet' for c in sorted(codes)]
    paths+=sorted((CACHE/'expanded_cash').glob('*.parquet'))
    paths+=sorted((CACHE/'dividend_shadow_quotes').glob('*.parquet'))
    paths+=sorted(QUOTES.glob('*.parquet'))
    return [pd.read_parquet(f,columns=FIELDS).loc[lambda x:x.ts_code.isin(codes)] for f in paths if f.is_file()]


def market_inputs():
    _,base,gold,calendar,latest=load_data()
    pools,_=pools_and_calendar()
    all_catalog=pd.read_parquet(STORE/'catalog.parquet')
    catalog=shadow_catalog(all_catalog)
    prices=pd.concat([*pool_files(set(catalog.index)),price_panel(STORE,base,pools)],ignore_index=True)
    prices=prices[prices.date.isin(base.date)].drop_duplicates(['date','ts_code'],keep='last')
    research=prices[prices.ts_code.isin(catalog.index.union(PROXIES))]
    days=pd.DatetimeIndex(sorted(base.date.unique()))
    close=research.pivot(index='date',columns='ts_code',values='adj_close').reindex(days)
    amount=research.pivot(index='date',columns='ts_code',values='amount').reindex(days)
    audit=build_audit(pools,catalog,close,amount,latest)
    OUT.mkdir(exist_ok=True)
    audit.to_csv(OUT/'时点替代品.csv',encoding='utf-8-sig',index_label='signal')
    print('coverage',all_catalog.ts_code.nunique(),len(catalog),catalog.benchmark_key.nunique(),
          prices.ts_code.nunique(),flush=True)
    print(audit[audit.original].tail(6).to_string(index=False),flush=True)
    return prices,gold,calendar,latest,close,audit


def build_audit(pools,catalog,close,amount,latest):
    data=pd.read_csv(PRIOR/'现金月慢信号.csv',parse_dates=['signal'])
    listed=pd.to_datetime(catalog.list_date.astype('string'),errors='coerce')
    delisted=pd.to_datetime(catalog.delist_date.astype('string'),errors='coerce')
    frozen={}
    for path in sorted((ROOT/'etf_daily_output/dividend_shadow').glob('[0-9]'*8+'.json')):
        snap=read_snapshot(path)
        if snap.get('pool'):
            frozen[pd.Timestamp(snap['signal_date'])]=pd.DataFrame(snap['pool']).set_index('code')
    output=[]
    for row in data[data.signal.lt(latest)].itertuples():
        date,lead=row.signal,row.leader
        if date in frozen:
            q=frozen[date]
            eligible=q.loc[q.eligible,'amount20']
        else:
            window=close.loc[:date].tail(61)
            complete=window.gt(0).sum().eq(61).reindex(catalog.index,fill_value=False)
            alive=listed.le(date)&(delisted.isna()|delisted.gt(date))
            amount20=amount.loc[:date].tail(20).mean().reindex(catalog.index)
            eligible=amount20[complete&alive&amount20.ge(5000)]
        index=catalog.at[lead,'benchmark_key']
        same=eligible.loc[(eligible.index!=lead)&catalog.benchmark_key.reindex(eligible.index).eq(index)]
        alternatives=set(pools[date])-{lead}
        cross=eligible.loc[eligible.index.isin(alternatives)&catalog.benchmark_key.reindex(eligible.index).ne(index)]
        rank=lambda q:q.sort_index().sort_values(ascending=False,kind='stable')
        same,cross=rank(same),rank(cross)
        output.append(dict(signal=date,original=row.volume,leader=lead,benchmark=index,eligible=len(eligible),
                           benchmarks=len(pools[date]),same_count=len(same),cross_count=len(cross),
                           same=same.index[0] if len(same) else None,cross=cross.index[0] if len(cross) else None))
    return pd.DataFrame(output).set_index('signal')


def download():
    from tushare.pro.client import DataApi
    token=os.environ.get('TUSHARE_TOKEN') or (ROOT/'token.txt').read_text(encoding='utf8').strip()
    api=DataApi(token,timeout=15)
    _,_,_,latest,_,audit=market_inputs()
    codes=set(audit.iloc[-1][['same','cross','leader']].dropna())|set(FIXED)
    QUOTES.mkdir(exist_ok=True)
    for dt in (audit.index[-1],latest):
        date=dt.strftime('%Y%m%d')
        prices=api.query('fund_daily',trade_date=date)
        prices=prices[prices.ts_code.isin(codes)]
        factors=api.query('fund_adj',trade_date=date,ts_code=','.join(sorted(codes)),
                          fields='ts_code,trade_date,adj_factor')
        raw=prices.merge(factors,on=['ts_code','trade_date'],validate='one_to_one')
        if (set(raw.ts_code)!=codes or not raw.trade_date.astype(str).eq(date).all() or
                not (raw.close.gt(0)&raw.vol.gt(0)&raw.adj_factor.gt(0)).all()):
            raise ValueError(f'{date} 替代品行情不完整')
        raw['date']=dt
        raw['adj_close']=raw.close*raw.adj_factor
        raw.to_parquet(QUOTES/f'{date}.parquet',index=False)
        print(date,'verified',len(raw),flush=True)


def run():
    prices,gold,calendar,latest,adjusted,audit=market_inputs()
    prices,original=dividend_backtest_inputs(ROOT,prices,latest)
    reference={}
    params={}
    for dt,row in audit.iterrows():
        for c in FIXED:
            if c in adjusted and adjusted.at[dt,c]>0:
                params[dt,c]=dict(code=c,target_weight=1.,**exposure(adjusted.loc[:dt].tail(253),c))
    def transform_for(rule,mode):
        def transform(target,p,catalog):
            day=pd.Timestamp(target['signal_date'])
            if day not in reference:
                reference[day]=original(target,p,catalog)
            old=reference[day]
            if day not in audit.index or old['branch'] not in {'cash','dividend_research'}:
                return old
            row=audit.loc[day]
            if rule==BASE:
                return old
            if rule in (SAME,CROSS):
                if old['branch']!='dividend_research':
                    return old
                code=row['same' if rule==SAME else 'cross']
                if pd.isna(code):
                    return old
                # Only the held product changes; reference sells are scheduled independently.
                return {**old,'targets':[dict(code=code,target_weight=1.)],
                        'research_weekly_exit':False,'substitution':True}
            if mode=='原信号' and not row.original:
                return {**old,'branch':'cash','targets':[],'research_weekly_exit':False}
            item=params.get((day,rule))
            if item is None:
                raise ValueError(f'{day.date()} 固定产品 {rule} 不符合先验报价要求')
            return {**old,'branch':'dividend_research','targets':[item],'research_weekly_exit':item['weekly_exit_ready']}
        return transform

    def reference_exits(start):
        def extra(target,prices,dates,entry,latest):
            if not target.get('substitution') or entry<start:
                return []
            signal=pd.Timestamp(target['signal_date'])
            stop=next((x for x in dates[dates>entry] if x.to_period('M')!=entry.to_period('M')),pd.Timestamp.max)
            dates=adjusted.index.union(dates).sort_values()
            exits=weekly_exits(reference[signal],adjusted,dates,entry,stop,latest)
            return [(dates[dates.get_loc(due)-1],due,[]) for due in exits if due<=latest]
        return extra

    cases=[(BASE,'原信号'),(SAME,'原信号'),(CROSS,'原信号'),
           *[(c,mode) for c in FIXED for mode in ('原信号','每个现金月')]]
    windows={'2020起':pd.Timestamp('2020-01-01'),
             **{f'近{years}年':latest-pd.DateOffset(years=years) for years in (5,3,1)},
             '2026六月起':pd.Timestamp('2026-06-01')}
    previous=pd.read_csv(PRIOR/'账户指标.csv')
    signals,rows,navs={},{},{}
    for rule,mode in cases:
        transform=transform_for(rule,mode)
        for window,start in windows.items():
            for cap in (10000,100000):
                prev=previous[previous.window.eq(window)&previous.capital.eq(cap)&previous.strategy.eq(BASE)
                              &previous.end.eq(str(latest.date()))]
                if rule==BASE and len(prev)==1:
                    folder=ROOT/prev.iloc[0].source
                    stats=json.loads((folder/'summary.json').read_text(encoding='utf8'))
                else:
                    folder=OUT/f'{window}_{rule}_{mode}_{cap}'
                    stats=ensure(prices,latest,gold=gold,calendar=calendar,capital=cap,start=start,
                                 signals=signals,research_output=folder,target_transform=transform,
                                 additional_plans=reference_exits(start) if rule in (SAME,CROSS) else None)
                row,nav=performance_files(window,start,cap,rule,1,stats,folder)
                rows[window,rule,mode,cap]=dict(row,mode=mode,source=str(folder.relative_to(ROOT)))
                navs[window,rule,mode,cap]=nav.value
                print(window,rule,mode,cap,f'{stats["net_return"]:+.2%}',flush=True)
    pd.DataFrame(rows.values()).to_csv(OUT/'账户指标.csv',index=False,encoding='utf-8-sig')
    months=[]
    for group,specs in [('换产品',cases[:3]),('固定产品择时',cases[3:])]:
        fig,axes=plt.subplots(3,2,figsize=(12,8),layout='constrained')
        for col,cap in enumerate((10000,100000)):
            for rule,mode in specs:
                x=navs['2020起',rule,mode,cap]; y=navs['2026六月起',rule,mode,cap]
                tag={BASE:'Dynamic',SAME:'Same benchmark',CROSS:'Other benchmark'}.get(rule,rule)
                if rule in FIXED:
                    tag+=' / '+('volume' if mode=='原信号' else 'all cash months')
                for ax,path in zip(axes[:,col],[x,(x/x.cummax().clip(lower=cap)-1)*100,y],strict=True):
                    ax.plot(path,label=tag);ax.grid(alpha=.15)
                months.extend(dict(capital=cap,strategy=rule,mode=mode,month=str(m),balance=v)
                              for m,v in y.groupby(y.index.to_period('M')).last().items())
            axes[0,col].set_title(f'CNY {cap:,} | From 2020')
            axes[0,col].legend(frameon=False,fontsize=8)
            axes[1,col].set_title('Drawdown (%)')
            axes[2,col].set_title('June 2026 | Cash start')
        fig.savefig(OUT/f'{group}净值与回撤.png',dpi=135)
        plt.close(fig)
    pd.DataFrame(months).to_csv(OUT/'六月起月末资金.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download',action='store_true')
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        (download if args.download else run)()
