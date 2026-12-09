"""Separate cross-border market exposures from exchange-traded prices."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research_e007_treasury_companion import ROOT, STORE, FIELDS
from research_e007_treasury_budget import bond_execution, load_ledger
from etf_personal_backtest import HISTORICAL_SPLITS, ensure
from download_etf_full_history import Client, save


DATA = ROOT/'data/crossborder_benchmarks'
OUT = ROOT/'research/results/research_crossborder_independent'
LATEST = pd.Timestamp('2026-12-07')
VERIFIED_SPLITS = {('513100.SH','20220114'):5.,('513500.SH','20220330'):2.,
                   ('159941.SZ','20220705'):4.,('513660.SH','20260421'):2.}


def catalog():
    x=pd.read_parquet(STORE/'catalog.parquet')
    # Match the standalone benchmark; omit sector, enhanced, and mixed versions.
    names={'NDX':'纳斯达克100指数','SPX':'标普500指数','HSI':'恒生指数',
           'HKTECH':'恒生科技指数','N225':'日经225指数'}
    parts=[]
    for group,name in names.items():
        key=x.benchmark.fillna('').str.replace('香港恒生指数','恒生指数',regex=False)
        selected=key.str.contains(name+r'(?:\(HSTECH\))?(?:收益率)?(?:[（(][^）)]*[）)])?\s*[×*]\s*100\s*%',regex=True)
        parts.append(x[selected&x.fund_type.eq('股票型')].assign(group=group))
    q=pd.concat(parts).set_index('ts_code')
    assert q.index.is_unique
    return q


def refresh(codes=None, coverage_file=None):
    client=Client()
    directory=DATA/'supplement'
    directory.mkdir(parents=True,exist_ok=True)
    def fetch(code):
        p,n=[directory/f'{code}_{tag}.parquet' for tag in ('prices','nav')]
        dates={'ts_code':code,'start_date':'20261110','end_date':LATEST.strftime('%Y%m%d')}
        if not p.exists():
            raw=client.query('fund_daily',**dates)
            factor=client.query('fund_adj',**dates)
            if len(raw):
                d=raw.merge(factor[['trade_date','adj_factor']],on='trade_date',validate='one_to_one')
                assert len(d)==len(raw) and d.ts_code.eq(code).all() and d.close.gt(0).all()
                d['date']=pd.to_datetime(d.trade_date,format='%Y%m%d')
                d['adj_close']=d.close*d.adj_factor
                save(d,p)
        if not n.exists():
            d=client.query('fund_nav',**dates)
            if len(d):
                assert d.ts_code.eq(code).all()
                save(d,n)
        return dict(code=code,price=p.exists(),nav=n.exists())
    results=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks={code:pool.submit(fetch,code) for code in (catalog().index if codes is None else codes)}
        for code,task in tasks.items():
            try:
                results.append(task.result())
            except (RuntimeError,ValueError,AssertionError,KeyError) as exc:
                results.append(dict(code=code,error=str(exc)))
            if len(results)%8==0:
                print('updates',len(results),flush=True)
    pd.DataFrame(results).to_csv(coverage_file or DATA/'补充覆盖.csv',index=False,encoding='utf-8-sig')


def market():
    fred=pd.read_parquet(DATA/'FRED.parquet')
    fred=fred.set_index(pd.to_datetime(fred.iloc[:,0])).sort_index()
    fx=pd.DataFrame({'USD':fred.DEXCHUS,'HKD':fred.DEXCHUS/fred.DEXHKUS,'JPY':fred.DEXCHUS/fred.DEXJPUS})
    if (DATA/'SAFE.parquet').exists():
        safe=pd.read_parquet(DATA/'SAFE.parquet')
        fx=safe.set_index(pd.to_datetime(safe['日期']))[['美元','港元','日元']]
        fx=fx.rename(columns={'美元':'USD','港元':'HKD','日元':'JPY'}).sort_index()
    stocks={'NDX':fred.NASDAQ100.dropna()}
    for code in ('SPX','HSI','HKTECH','N225'):
        d=pd.read_parquet(DATA/f'{code}.parquet')
        stocks[code]=d.set_index(pd.to_datetime(d.trade_date)).close.sort_index()
    return stocks,fx


def archive(meta):
    supplement=DATA/'supplement'
    prices,nav=[],{}
    for code in [*meta.index,'510300.SH']:
        files=[STORE/'daily'/f'{code}.parquet',supplement/f'{code}_prices.parquet']
        prices.extend(pd.read_parquet(p,columns=FIELDS) for p in files if p.exists())
        if code=='510300.SH':
            for f in sorted((ROOT/'data/etf_daily_updates').glob('????????_prices.parquet')):
                if '20261113'<f.name[:8]<=LATEST.strftime('%Y%m%d'):
                    prices.append(pd.read_parquet(f,columns=FIELDS).loc[lambda q:q.ts_code.eq(code)])
        items=[pd.read_parquet(p) for p in [STORE/'nav'/f'{code}.parquet',supplement/f'{code}_nav.parquet'] if p.exists()]
        if not items:
            continue
        cols=['nav_date','ann_date','unit_nav','adj_nav']
        x=pd.concat([frame[cols] for frame in items],ignore_index=True)
        for field in ('nav_date','ann_date'):
            x[field]=pd.to_datetime(x[field].astype(str),format='%Y%m%d',errors='coerce')
        nav[code]=(x[x.ann_date.ge(x.nav_date)&x.unit_nav.gt(0)&x.adj_nav.gt(0)]
                   .sort_values('ann_date').drop_duplicates('nav_date').set_index('nav_date').sort_index())
    d=pd.concat(prices,ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
    d['turnover_quality_proxy_pct']=np.nan
    return d[d.date.le(LATEST)],nav


def month_ends(calendar):
    return calendar.to_series().groupby(calendar.to_period('M')).last().iloc[:-1]


def liquidity_picks(meta,d,calendar):
    amount=d.pivot(index='date',columns='ts_code',values='amount').reindex(calendar)
    avg=amount.where(amount.gt(0)).rolling(20,min_periods=20).mean()
    close=d.pivot(index='date',columns='ts_code',values='close').reindex(calendar)
    listed=pd.to_datetime(meta.list_date.astype(str),format='%Y%m%d',errors='coerce')
    delisted=pd.to_datetime(meta.delist_date.astype(str),format='%Y%m%d',errors='coerce')
    result=[]
    for s in month_ends(calendar):
        support=avg.loc[s,meta.index.intersection(avg.columns)].reindex(meta.index)
        ok=listed.le(s)&(delisted.isna()|delisted.gt(s))&support.ge(5000)
        choices=(meta[ok].assign(amount=support[ok]).reset_index()
                 .sort_values(['amount','ts_code'],ascending=[False,True]).drop_duplicates('group'))
        for row in choices.itertuples():
            result.append(dict(signal=s,entry=calendar[calendar.searchsorted(s,side='right')],
                               code=row.ts_code,group=row.group,amount=row.amount))
    return pd.DataFrame(result),close


def decomposition(picks,close,nav,stocks,fx,panel):
    adj=panel.pivot(index='date',columns='ts_code',values='adj_close')
    currency={'NDX':'USD','SPX':'USD','HSI':'HKD','HKTECH':'HKD','N225':'JPY'}
    rows=[]
    for r in picks.itertuples():
        end=close.index[close.index.to_period('M')==r.entry.to_period('M')][-1]
        if end.to_period('M')==LATEST.to_period('M') or r.code not in nav:
            continue
        n=nav[r.code]
        local=stocks[r.group]
        exchange=fx[currency[r.group]].dropna()
        if (not all(t in z.index for t in (r.entry,end) for z in (n,local,exchange))
                or not close.loc[[r.entry,end],r.code].gt(0).all()):
            continue
        a,b=r.entry,end
        leg=lambda z:np.log(z.loc[b]/z.loc[a])
        price=leg(adj[r.code]); netvalue=leg(n.adj_nav)
        basis=leg(close[r.code])-leg(n.unit_nav)
        market=leg(local); money=leg(exchange)
        # The premium pair compares the valuation date, ex post, to the same-day domestic close.
        known=n[n.ann_date.lt(a)&(n.index<a)]
        stale=known.iloc[-1] if len(known) else None
        rows.append(dict(entry=a,end=b,code=r.code,group=r.group,etf=price,index=market,fx=money,
                         nav=netvalue,nav_minus_index_fx=netvalue-market-money,
                         close_nav_basis=basis,distribution_basis_residual=price-netvalue-basis,
                         premium_begin=close.at[a,r.code]/n.at[a,'unit_nav']-1,
                         premium_end=close.at[b,r.code]/n.at[b,'unit_nav']-1,
                         prior_nav_age=(a-stale.name).days if stale is not None else np.nan))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    meta=catalog()
    panel,nav=archive(meta)
    sources,fx=market()
    cal=pd.concat([pd.read_parquet(STORE/'trade_calendar.parquet'),
                   pd.read_parquet(ROOT/'research/results/research_current_gold_defense_results/补充交易日历.parquet')])
    calendar=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open.astype(int).eq(1),'cal_date'].astype(str)).unique()).sort_values()
    calendar=calendar[(calendar>=panel.date.min())&(calendar<=LATEST)]
    picks,close=liquidity_picks(meta,panel,calendar)
    parts=decomposition(picks,close,nav,sources,fx,panel)
    meta.to_csv(OUT/'跨境宽基目录.csv',encoding='utf-8-sig')
    picks.to_csv(OUT/'历史代表选择.csv',index=False,encoding='utf-8-sig')
    parts.to_csv(OUT/'价格净值与汇率分解.csv',index=False,encoding='utf-8-sig')
    print('catalog, priced, NAV, paired:',len(meta),panel.ts_code.nunique()-1,len(nav),len(parts),flush=True)
    # Isolate prospectus-verified share actions from the live E007 ledger.
    with patch.dict(HISTORICAL_SPLITS, VERIFIED_SPLITS):
        accounts(panel,calendar,picks,sources)


def accounts(panel,calendar,picks,sources):
    windows={'long':pd.Timestamp('2010-01-01'),'since2020':pd.Timestamp('2020-01-01'),
             **{f'{n}y':LATEST-pd.DateOffset(years=n) for n in (5,3,1)},'june':pd.Timestamp('2026-06-01')}
    schedules={'equal':{},'trend':{}}
    for s in month_ends(calendar):
        choices=picks[picks.signal.eq(s)]
        for mode,book in schedules.items():
            good=[]
            for row in choices.itertuples():
                # Strictly earlier overseas calendar dates avoid same-day US close look-ahead.
                known=sources[row.group].loc[lambda z:z.index<s].dropna()
                if mode=='equal' or (len(known)>=61 and known.iloc[-1]>max(known.iloc[-21],known.iloc[-61])):
                    good.append(row.code)
            denom=len(choices)
            book[s]={'branch':'crossborder_research','targets':[dict(code=c,target_weight=1/denom) for c in good]}
    rows, paths=[],[]
    for mode,book in schedules.items():
        for window,start in windows.items():
            for cap in (10000,100000):
                for bps in (0,10):
                    folder=OUT/'ledgers'/f'{mode}_{window}_{cap}_{bps}'
                    try:
                        info=ensure(panel,LATEST,gold=pd.DataFrame(),calendar=calendar,capital=cap,start=start,signals=book,
                                    research_output=folder,target_transform=lambda m,p,g:m,
                                    research_monthly_execution=bond_execution,slippage_bps=bps)
                    except ValueError as exc:
                        rows.append(dict(arm=mode,window=window,capital=cap,bps=bps,error=str(exc)))
                        continue
                    rows.append(dict(arm=mode,window=window,capital=cap,bps=bps,**info))
                    v,_=load_ledger(folder)
                    if window in ('since2020','june'):
                        for m,end in v.value.groupby(v.index.to_period('M')).last().items():
                            paths.append(dict(arm=mode,window=window,capital=cap,bps=bps,month=str(m),value=end))
            print(mode,window,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'跨境独立账户.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(paths).to_csv(OUT/'持续账户月末资金.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--refresh',action='store_true')
    with threadpool_limits(limits=1):
        refresh() if parser.parse_args().refresh else main()
