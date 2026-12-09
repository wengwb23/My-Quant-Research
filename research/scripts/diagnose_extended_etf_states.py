"""Extend the frozen price diagnostics to the audited historical ETF archive."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from diagnose_cash_e007_states import ROOT,R,WIDE,cash_summary,e007_summary
from research_cash_theme_confirmation import near_stats
from etf_review_candidate import gold_universe,gold_signal,weekly_exits
from etf_daily_review import CATEGORIES

STORE=ROOT/'data/etf_full_history_2010'
CACHE=ROOT/'data/etf_daily_updates'
EXT=R/'research_extended_price_history_results'
REF=R/'research_cash_and_e007_state_diagnostics'
OUT=R/'research_state_diagnostics_extended_history'
SCOPE='全目录分类纠正版'
END=pd.Timestamp('2026-12-04')
FIELDS=['date','ts_code','close','adj_close','vol','amount']


def save(data,name):
    pd.DataFrame(data).to_csv(OUT/name,index=False,encoding='utf-8-sig')


def history():
    reps=pd.read_parquet(EXT/'industry_representatives.parquet')
    reps=reps[reps.scope.eq(SCOPE)]
    audit=pd.read_csv(EXT/'monthly_coverage.csv',parse_dates=['signal','entry'])
    audit=audit[audit.scope.eq(SCOPE)].copy()
    meta=pd.read_csv(EXT/'catalog_audit.csv',dtype={'list_date':str,'delist_date':str}).set_index('ts_code')
    peer=meta[meta.research_candidate&meta.corrected_category.isin(CATEGORIES)&
              ~meta.extra_excluded&~meta.outside_original_foreign].copy()
    peer['category_proxy']=peer.corrected_category
    peer['key']=peer.benchmark_key
    peer['index']=peer.canonical_index
    for raw,out in [('list_date','listed'),('delist_date','delisted')]:
        peer[out]=pd.to_datetime(peer[raw].str[:8],format='%Y%m%d',errors='coerce')
    gold=gold_universe(STORE)
    codes=set(reps.code)|set(peer.index)|set(WIDE)|set(gold.index)
    files=sorted((STORE/'daily_by_year').glob('year=*/prices.parquet'))
    historical=pd.concat([pd.read_parquet(f,columns=FIELDS).loc[lambda d:d.ts_code.isin(codes)] for f in files],
                         ignore_index=True)
    extra=[]
    for f in sorted(CACHE.glob('????????_prices.parquet')):
        if historical.date.max()<pd.Timestamp(f.name[:8])<=END:
            extra.append(pd.read_parquet(f,columns=FIELDS).loc[lambda d:d.ts_code.isin(codes)])
    for code in gold.index:
        f=CACHE/'gold'/f'{code}.parquet'
        if f.is_file():
            extra.append(pd.read_parquet(f,columns=FIELDS))
    data=pd.concat([historical,*extra],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
    cal=pd.concat([pd.read_parquet(STORE/'trade_calendar.parquet'),
                   pd.read_parquet(R/'research_current_gold_defense_results/补充交易日历.parquet')])
    full=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open.astype(int).eq(1),'cal_date'].astype(str)).unique()).sort_values()
    dates=full[full<=END]
    assert dates[-1]==END
    return reps,audit,peer,gold,data,dates


def decision_months(audit,data,gold):
    quotes=data[data.ts_code.isin(gold.index)]
    rows=[]
    for r in audit.itertuples():
        tag=r.status
        code=None
        a=b=np.nan
        if tag=='ok':
            if r.breadth>=.7:
                tag='high'
            else:
                try:
                    code,a,b=gold_signal(quotes,gold,r.signal)
                except (ValueError, IndexError):
                    tag='gold_unknown'
                else:
                    tag='low_gold' if a>0 and b>0 else 'cash'
        rows.append(dict(signal=r.signal,entry=r.entry,tag=tag,industries=r.industries,
                         raw_indexes=r.distinct_indexes,breadth=r.breadth,gold=code,gold20=a,gold60=b))
    return pd.DataFrame(rows)


def cash_observations(reps,states,peer,prices,amount,dates):
    weekly=dates.to_series().groupby(dates.to_period('W')).last()
    log=np.log(prices.where(prices.gt(0))).diff()
    market=log[WIDE[0]]
    size=log[WIDE[1]]-market
    high={}
    for span in (20,60):
        trailing=prices.shift(1).rolling(span,min_periods=span)
        high[span]=prices.gt(trailing.max()).where(trailing.count().eq(span)&prices.notna())
    rows=[]
    for r in states[states.tag.isin(['cash','low_gold','gold_unknown'])].itertuples():
        g=reps[reps.signal.eq(r.signal)]
        if g.empty:
            continue
        month=r.entry.to_period('M')
        for day in weekly[weekly.dt.to_period('M')==month]:
            i=dates.get_loc(day)
            all_peers=near_stats(peer,prices,amount,day,i)
            for x in g.itertuples():
                others=all_peers[all_peers.category_proxy.eq(x.category)&
                                 all_peers['index'].ne(x.canonical_index)&all_peers.index.to_series().ne(x.code)]
                median=others.ret5.median() if len(others)>=2 else np.nan
                residual=(log[x.code]-x.beta_market*market-x.beta_size*size).iloc[i-19:i+1]
                fast=residual.iloc[15:].mean() if len(residual)==20 and residual.notna().all() else np.nan
                slow=residual.iloc[:15].mean() if len(residual)==20 and residual.notna().all() else np.nan
                outcomes={}
                for h in (5,10):
                    q=prices[x.code].iloc[i:i+h+1]
                    if len(q)==h+1 and q.gt(0).all():
                        outcomes[f'return{h}']=q.iloc[-1]/q.iloc[0]-1
                for span,grid in high.items():
                    fresh=grid.at[day,x.code]
                    old=grid[x.code].iloc[i-10:i]
                    prior=old.eq(True).any() if old.notna().all() else np.nan
                    label='other'
                    if not (np.isfinite([median,fast,slow]).all() and pd.notna(fresh) and pd.notna(prior)):
                        label='unclassified_data'
                    elif fresh and fast>0 and fast>slow and abs(median)<=.01:
                        label='early'
                    elif not fresh and prior and fast<0 and fast<slow and median<=-.02:
                        label='late'
                    rows.append(dict(month=str(month),signal=day,code=x.code,category=x.category,
                                     span=span,state=label,high_now=fresh,prior_high=prior,
                                     residual5_per_day=fast,residual15_per_day=slow,peers=len(others),
                                     peer5_median=median,tag=r.tag,industry_count=r.industries,**outcomes))
    return pd.DataFrame(rows)


def holdings_observations(reps,states,prices,amount,dates):
    log=np.log(prices.where(prices.gt(0))).diff()
    broad=log[WIDE[0]]
    size=log[WIDE[1]]-broad
    rolling_high=prices.shift(1).rolling(20,min_periods=20)
    fresh=prices.gt(rolling_high.max()).where(rolling_high.count().eq(20)&prices.notna()).rolling(5,min_periods=5).max()
    usable=prices.where(amount.gt(0))
    ret5=usable/usable.shift(5)-1
    rows=[]
    for r in states[states.tag.eq('high')].itertuples():
        g=reps[reps.signal.eq(r.signal)]
        leaders=g[g.persistent].sort_values(['A20','vol20','code'],ascending=[False,True,True])
        fallback=g[~g.persistent].sort_values(['vol20','code'])
        a=pd.concat([leaders,fallback]).head(2)
        if len(a)<2:
            continue
        codes=a.code.tolist()
        remaining=g.loc[~g.code.isin(codes),'code'].tolist()
        month=r.entry.to_period('M')
        future=dates[dates.to_period('M')>month]
        stop=future[0] if len(future) else END+pd.Timedelta(days=1)
        model=dict(branch='industry',targets=a[['code','beta_market','beta_size']].to_dict('records'))
        exits=weekly_exits(model,prices,dates,r.entry,stop,END)
        stop_hold=min(exits,default=stop)
        res=log[codes].sub(broad.to_numpy()[:,None]*a.beta_market.to_numpy()).sub(
                   size.to_numpy()[:,None]*a.beta_size.to_numpy())
        fast=res.rolling(5,min_periods=5).mean()
        slow=res.shift(5).rolling(15,min_periods=15).mean()
        for day in dates[(dates>=r.entry)&(dates<stop_hold)]:
            other=ret5.loc[day,remaining].dropna()
            m,s=ret5.loc[day,WIDE]
            f,sl=fast.loc[day],slow.loc[day]
            h20=fresh.loc[day,codes]
            if len(other)<.8*len(remaining) or not (pd.notna([m,s]).all() and
                   (f.notna()&sl.notna()&h20.notna()).all()):
                continue
            pct_down=other.lt(0).mean()
            price_weak=bool(h20.eq(0).all())
            residual_weak=bool((f.lt(0)&f.lt(sl)).all())
            row=dict(month=str(month),signal=r.signal,entry=r.entry,check=day,code1=codes[0],code2=codes[1],
                     market300=m,market500=s,industry_count=r.industries,frac_down=pct_down,
                     pool_weak=pct_down>.5,broad_strong=m>=0 and s>=0,price_weak=price_weak,
                     residual_weak=residual_weak,either=price_weak or residual_weak,both=price_weak and residual_weak)
            i=dates.get_loc(day)
            for h in (3,5):
                horizon=dates[i:i+h+1]
                # Comparable with the original diagnosis, leave out windows crossing month-end.
                if len(horizon)!=h+1 or horizon[-1]>=stop:
                    continue
                q=prices.loc[horizon,codes]
                if not q.gt(0).all().all():
                    continue
                v=(q/q.iloc[0]).mean(axis=1)
                row[f'min_from_signal{h}']=v.min()-1
                row[f'drawdown{h}']=(v/v.cummax()-1).min()
                row[f'close{h}']=v.iloc[-1]-1
            rows.append(row)
    d=pd.DataFrame(rows)
    for cap in (10000,100000):
        for h in (3,5):
            d[f'actual{cap}_{h}']=np.nan
    return d


def main():
    OUT.mkdir(exist_ok=True)
    reps,audit,peer,gold,data,dates=history()
    states=decision_months(audit,data,gold)
    save(states,'扩展配置月覆盖与排除.csv')
    prices=data.pivot(index='date',columns='ts_code',values='adj_close').reindex(dates)
    amount=data.pivot(index='date',columns='ts_code',values='amount').reindex(dates)
    cash=cash_observations(reps,states,peer,prices,amount,dates)
    save(cash,'扩展现金状态逐观察.csv')
    old_cash=pd.read_csv(REF/'现金月状态逐观察.csv',parse_dates=['signal'])
    old_cash['tag']='cash'
    early=cash[cash.month.lt('2020-01')&cash.tag.eq('cash')]
    old_e=pd.read_csv(REF/'E007持仓每日风险.csv',parse_dates=['signal','entry','check'])
    e=holdings_observations(reps,states,prices,amount,dates)
    save(e,'扩展高广度逐日风险.csv')
    early_e=e[e.month.lt('2020-01')]
    summaries,risks=[],[]
    for label,frame in [('original',old_cash),('early_cash',early),
                        ('combined',pd.concat([early,old_cash],ignore_index=True)),
                        ('expanded_cash',cash[cash.tag.eq('cash')]),
                        ('expanded_all_low',cash)]:
        summaries.extend(cash_summary(frame).assign(frame=label).to_dict('records'))
    for label,frame in [('original',old_e),('early_high',early_e),
                        ('combined',pd.concat([early_e,old_e],ignore_index=True)),
                        ('expanded_high',e),('expanded_high_at_least10',e[e.industry_count.ge(10)])]:
        risks.extend(e007_summary(frame).drop(columns=['actual10000_hits','actual100000_hits'])
                     .assign(frame=label).to_dict('records'))
    save(summaries,'扩展收益分布.csv')
    save(risks,'扩展补跌比例.csv')
    print('historical early cash / high:',
          early.month.nunique(),early_e.month.nunique(),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
