"""Calibrate closing-price slippage from a redacted broker fill export."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
REQUIRED={'trade_date','code','side','shares','fill_price'}


def calibrate(fills, quotes):
    if not REQUIRED.issubset(fills):
        raise ValueError(f'Required CSV fields: {sorted(REQUIRED)}')
    fills=fills.copy()
    fills['trade_date']=pd.to_datetime(fills.trade_date,errors='raise',format='mixed').dt.normalize()
    fills['code']=fills.code.astype(str).str.strip().str.upper()
    fills['side']=fills.side.astype(str).str.strip().str.upper().map({'BUY':'buy','SELL':'sell','买入':'buy','卖出':'sell'})
    for col in ('shares','fill_price'):
        fills[col]=pd.to_numeric(fills[col],errors='raise')
    if fills.empty or fills.side.isna().any() or not (fills[['shares','fill_price']].gt(0)&
                                                        np.isfinite(fills[['shares','fill_price']])).all().all():
        raise ValueError('At least one genuine fill with valid side, price and shares is required')
    a=fills.merge(quotes,on=['trade_date','code'],how='left',validate='many_to_one')
    a['status']=np.where(a.close.gt(0),'matched','missing_same_day_raw_close')
    sign=a.side.map({'buy':1,'sell':-1})
    a['bad_price_bps']=sign*(a.fill_price/a.close-1)*10000
    a['reference_notional']=a.shares*a.close
    a['bad_price_yuan']=a.bad_price_bps/10000*a.reference_notional
    rows=[]
    groups=[('all',a),*a.groupby('side')]
    if 'fill_time' in a:
        minutes=a.fill_time.astype('string').str.extract(r'(\d{2}:\d{2})',expand=False)
        auction=minutes.ge('14:57')&minutes.le('15:00')
        a['execution_session']=np.select([auction.fillna(False).to_numpy(dtype=bool),minutes.notna()],
                                         ['closing_auction','other_time'],default='unknown_time')
        groups.extend(a.groupby('execution_session'))
    for side,x in groups:
        g=x[x.status.eq('matched')]
        total=g.reference_notional.sum()
        rows.append(dict(side=side,fills=len(x),matched=len(g),coverage=len(g)/len(x),
                         weighted_bps=g.bad_price_yuan.sum()/total*10000 if total>0 else None,
                         median_bps=g.bad_price_bps.median(),p90_bps=g.bad_price_bps.quantile(.9)))
    return a,pd.DataFrame(rows)


def quote_data(codes):
    data=ROOT/'data/etf_full_history_2010/daily'
    cache=ROOT/'data/etf_daily_updates'
    paths=[data/f'{c}.parquet' for c in codes if (data/f'{c}.parquet').is_file()]
    paths+=sorted(cache.glob('*_prices.parquet'))
    chunks=[]
    for p in paths:
        frame=pd.read_parquet(p,columns=['date','ts_code','close'])
        chunks.append(frame.loc[frame.ts_code.isin(codes)])
    if not chunks:
        raise ValueError('No local genuine daily quote files')
    q=pd.concat(chunks,ignore_index=True).rename(columns={'date':'trade_date','ts_code':'code'})
    q['trade_date']=pd.to_datetime(q.trade_date).dt.normalize()
    return q.drop_duplicates(['trade_date','code'],keep='last')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('broker_csv',type=Path,help='Only use real broker fills; no personal identifiers needed')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    data=pd.read_csv(args.broker_csv,encoding='utf-8-sig',dtype={'code':str})
    if not REQUIRED.issubset(data):
        p.error(f'Required CSV fields: {sorted(REQUIRED)}')
    codes=set(data.code.str.strip().str.upper())
    detail,summary=calibrate(data,quote_data(codes))
    args.output.mkdir(parents=True,exist_ok=True)
    summary.to_csv(args.output/'真实滑点汇总.csv',index=False,encoding='utf-8-sig')
    detail.to_csv(args.output/'真实滑点配对.csv',index=False,encoding='utf-8-sig')
