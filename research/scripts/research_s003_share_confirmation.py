"""Use point-in-time dividend share growth to confirm or extend S003."""
import argparse
import json
import os

import pandas as pd
from threadpoolctl import threadpool_limits

from etf_dividend_backtest import dividend_backtest_inputs
from etf_dividend_shadow import exposure, read_snapshot
from research_current_gold_defense import ROOT, ensure, plt
from research_s003_dividend_diversification import load_data, performance_files

RESULTS = ROOT/'research/results'
PRIOR = RESULTS/'research_s003_trigger_breadth_results'
OUT = RESULTS/'research_s003_share_confirmation_results'
CACHE = ROOT/'data/etf_daily_updates/dividend_share_research'
STORE = ROOT/'data/etf_full_history_2010'
BASE, CONFIRM, RESCUE = '原版', '份额确认', '份额补位'


def pools_and_calendar():
    archived = pd.read_csv(RESULTS/'research_s003_dividend_diversification_results'/'现金月红利池覆盖.csv',
                           parse_dates=['signal']).set_index('signal').codes.str.split('|').to_dict()
    for file in sorted((ROOT/'etf_daily_output/dividend_shadow').glob('[0-9]'*8+'.json')):
        snapshot = read_snapshot(file)
        if snapshot['regime']=='cash':
            archived[pd.Timestamp(snapshot['signal_date'])] = [
                row['code'] for row in snapshot['pool'] if row['representative']]
    cal = pd.concat([pd.read_parquet(STORE/'trade_calendar.parquet'),
                     pd.read_parquet(RESULTS/'research_current_gold_defense_results'/'补充交易日历.parquet')])
    dates = pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open.astype(int).eq(1),'cal_date'].astype(str).unique())).sort_values()
    return archived, dates


def load_shares(codes):
    paths = [STORE/'raw'/f'{code}_fund_share.parquet' for code in codes]
    paths += sorted((CACHE.parent).glob('*_shares.parquet'))
    paths += sorted(CACHE.glob('*.parquet'))
    fields = ['ts_code','trade_date','fd_share']
    frame = pd.concat([pd.read_parquet(path,columns=fields) for path in paths if path.is_file()],
                      ignore_index=True)
    frame['trade_date'] = frame.trade_date.astype(str)
    frame = frame[frame.ts_code.isin(codes)].drop_duplicates(['trade_date','ts_code'],keep='last')
    return frame.pivot(index='trade_date',columns='ts_code',values='fd_share')


def fetch_missing(pools, dates):
    from tushare.pro.client import DataApi

    token = os.environ.get('TUSHARE_TOKEN') or (ROOT/'token.txt').read_text(encoding='utf8').strip()
    api = DataApi(token,timeout=15)
    shares = load_shares(set().union(*pools.values()))
    missing = {}
    for day, codes in pools.items():
        i = dates.get_loc(day)
        for dt in dates[[i-1,i-21,i-2,i-22]].strftime('%Y%m%d'):
            values = shares.reindex(index=[dt],columns=codes).iloc[0]
            missing.setdefault(dt,set()).update(values.index[~values.gt(0)])
    CACHE.mkdir(exist_ok=True)
    for date, codes in sorted(missing.items()):
        if not codes:
            continue
        response = api.query('fund_share',trade_date=date,ts_code=','.join(sorted(codes)),
                             fields='ts_code,trade_date,fd_share')
        if response.empty:
            print(date,'unavailable',len(codes),flush=True)
            continue
        if (not response.trade_date.astype(str).eq(date).all() or response.ts_code.duplicated().any()
                or not set(response.ts_code)<=codes or not response.fd_share.gt(0).all()):
            raise ValueError(f'无法核验份额响应 {date}')
        path = CACHE/f'{date}.parquet'
        if path.is_file():
            response = pd.concat([pd.read_parquet(path),response]).drop_duplicates('ts_code',keep='last')
        response.to_parquet(path,index=False)
        print(date,'verified',len(response),'of requested',len(codes),flush=True)


def flow_audit(pools, calendar, panel, latest):
    codes = set().union(*pools.values())
    shares = load_shares(codes)
    fields = ['date','ts_code','adj_factor','adj_close']
    paths = [STORE/'daily'/f'{code}.parquet' for code in codes]
    paths += sorted((CACHE.parent/'expanded_cash').glob('*.parquet'))
    prices = pd.concat([*[pd.read_parquet(path,columns=fields) for path in paths if path.is_file()],
                        panel[fields]],ignore_index=True)
    prices = prices[prices.ts_code.isin(codes)].drop_duplicates(['date','ts_code'],keep='last')
    factors = prices.pivot(index='date',columns='ts_code',values='adj_factor')
    archive = pd.read_csv(PRIOR/'触发指数覆盖.csv',parse_dates=['signal']).set_index('signal')
    rows, detail = [], []
    for day, row in archive.loc[archive.index<latest].iterrows():
        reps = pools[day]
        if len(reps)!=row.index_count:
            raise ValueError(f'{day.date()} 红利基准口径不一致')
        position = calendar.get_loc(day)
        for lag in (1,2):
            ds = calendar[position-lag-20:position-lag+1]
            endpoints = shares.reindex(index=ds[[0,-1]].strftime('%Y%m%d'),columns=reps)
            af = factors.reindex(index=ds,columns=reps)
            complete = af.gt(0).all() & endpoints.gt(0).all()
            clean = complete & af.max().sub(af.min()).abs().le(1e-9)
            growth = (endpoints.iloc[-1]/endpoints.iloc[0]-1).where(clean)
            positive, unknown = int(growth.gt(0).sum()), int(growth.isna().sum())
            state = ('过半净增' if positive>len(reps)/2 else
                     '未过半' if positive+unknown<=len(reps)/2 else '无法判定')
            rows.append(dict(signal=day,lag=lag,leader=row.leader,original_trigger=row.original_trigger,
                             indexes=len(reps),positive=positive,unknown=unknown,
                             unavailable=int((~complete).sum()),factor_change=int((complete&~clean).sum()),
                             state=state,leader_gross=row.leader_gross_month))
            for code,value in growth.items():
                detail.append(dict(signal=day,lag=lag,code=code,share_growth=value,
                                   end=ds[-1],start=ds[0]))
    return pd.DataFrame(rows),pd.DataFrame(detail)


def run(pools, calendar):
    _, base, gold, _, latest = load_data()
    audit,detail = flow_audit(pools,calendar,base,latest)
    OUT.mkdir(exist_ok=True)
    audit.to_csv(OUT/'月末份额判定.csv',index=False,encoding='utf-8-sig')
    detail.to_csv(OUT/'逐红利基准份额.csv',index=False,encoding='utf-8-sig')
    main_audit = audit[audit.lag.eq(1)].set_index('signal')
    prices, original = dividend_backtest_inputs(ROOT,base,latest)
    additions = main_audit[~main_audit.original_trigger&main_audit.state.eq('过半净增')]
    extra_codes = set(additions.leader)-set(prices.ts_code)
    if extra_codes:
        files=[STORE/'daily'/f'{c}.parquet' for c in extra_codes]
        extras=pd.concat([pd.read_parquet(f) for f in files],ignore_index=True)
        prices=pd.concat([extras[extras.date.isin(base.date)],prices],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
    series=prices[prices.ts_code.isin(set(additions.leader)|{'510300.SH','510500.SH'})].pivot(
        index='date',columns='ts_code',values='adj_close').sort_index()
    additions={dt:dict(code=row.leader,target_weight=1.,**exposure(series.loc[:dt].tail(253),row.leader))
               for dt,row in additions.iterrows()}
    signatures, targets = {}, {}

    def base_target(target, p, g):
        day = target['signal_date']
        if day not in targets:
            targets[day]=original(target,p,g)
        return targets[day]

    def confirmation(target,p,g):
        day=pd.Timestamp(target['signal_date'])
        current=base_target(target,p,g)
        if current['branch']=='dividend_research' and day in main_audit.index and main_audit.at[day,'state']=='未过半':
            return {**current,'branch':'cash','targets':[],'research_weekly_exit':False}
        return current

    def rescue(target,p,g):
        day=pd.Timestamp(target['signal_date'])
        current=base_target(target,p,g)
        if day in additions and current['branch']=='cash':
            row=additions[day]
            return {**current,'branch':'dividend_research','targets':[row],'research_weekly_exit':row['weekly_exit_ready']}
        return current

    print(pd.crosstab([audit.lag,audit.original_trigger],audit.state).to_string(),flush=True)
    print(main_audit.tail(8).to_string(),flush=True)
    windows={'2020起':pd.Timestamp('2020-01-01'),**{f'近{n}年':latest-pd.DateOffset(years=n) for n in (5,3,1)},
             '2026六月起':pd.Timestamp('2026-06-01')}
    prior=pd.read_csv(PRIOR/'账户指标.csv')
    rows,series_by={},{}
    for window,start in windows.items():
        for name,transform in ((BASE,base_target),(CONFIRM,confirmation),(RESCUE,rescue)):
            for capital in (10000,100000):
                old=prior[prior.window.eq(window)&prior.strategy.eq('原红利接力')&prior.capital.eq(capital)]
                folder=OUT/f'{window}_{name}_{capital}'
                if name==BASE and len(old)==1 and old.iloc[0].end==str(latest.date()):
                    folder=ROOT/old.iloc[0].source
                    stats=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
                else:
                    stats=ensure(prices,latest,gold=gold,calendar=calendar,capital=capital,start=start,
                                 signals=signatures,research_output=folder,target_transform=transform)
                row,nav=performance_files(window,start,capital,name,1,stats,folder)
                rows[window,name,capital]=dict(row,source=str(folder.relative_to(ROOT)))
                series_by[window,name,capital]=nav.value
                print(window,name,capital,f'{stats["net_return"]:+.2%}',flush=True)
    pd.DataFrame(rows.values()).to_csv(OUT/'账户指标.csv',index=False,encoding='utf-8-sig')
    fig,axes=plt.subplots(3,2,figsize=(12,8),layout='constrained')
    monthly=[]
    for col,capital in enumerate((10000,100000)):
        for name,label in ((BASE,'Original'),(CONFIRM,'Share confirmation'),(RESCUE,'Share expansion')):
            s=series_by['2020起',name,capital]
            june=series_by['2026六月起',name,capital]
            for ax,v in zip(axes[:,col],[s,(s/s.cummax().clip(lower=capital)-1)*100,june],strict=True):
                ax.plot(v,label=label)
                ax.grid(alpha=.18)
            monthly.extend(dict(capital=capital,strategy=name,month=str(period),balance=value)
                           for period,value in june.groupby(june.index.to_period('M')).last().items())
        axes[0,col].set_title(f'CNY {capital:,} | From 2020')
        axes[0,col].legend(frameon=False)
        axes[1,col].set_title('Drawdown (%)')
        axes[2,col].set_title('From June 2026 | Cash start')
    fig.savefig(OUT/'净值与回撤.png',dpi=130)
    plt.close(fig)
    pd.DataFrame(monthly).to_csv(OUT/'六月起月末资金.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download',action='store_true')
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        pools,calendar=pools_and_calendar()
        if args.download:
            fetch_missing(pools,calendar)
        else:
            run(pools,calendar)
