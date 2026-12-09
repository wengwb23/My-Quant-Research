"""Refresh ten CSI800 sector price-index histories and two benchmarks, retaining canonical codes."""
from pathlib import Path
import sys,json
import pandas as pd
from download_etf_full_history import Client

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'data/sector_proxy_2010_20261113';OLD=ROOT/'data/industry/extension_index'
CODES=['000300.SH','000905.SH','000928.SH','000929.CSI','000930.CSI','000931.CSI','000932.SH','000933.SH','000934.SH','000935.SH','000936.CSI','000937.CSI']

def main():
    OUT.mkdir(exist_ok=True);api=Client();audit=[]
    cat=pd.read_parquet(ROOT/'data/etf_index_reference_20261120/index_catalog.parquet');cat[cat.ts_code.isin(CODES)].to_parquet(OUT/'index_metadata.parquet',index=False)
    for code in CODES:
        destination=OUT/f'{code}.parquet'
        if destination.exists():
            d=pd.read_parquet(destination);audit.append(dict(code=code,status='reused',rows=len(d),first=str(d.date.min().date()),last=str(d.date.max().date())));continue
        parts=[]
        for start,end in [('20050101','20091231'),('20100101','20141231'),('20150101','20191231'),('20200101','20241231'),('20250101','20261113')]:
            path=OUT/f'{code}_{start}_{end}.parquet';old=OLD/f'{code}_{start[:4]}.parquet'
            if path.exists():q=pd.read_parquet(path)
            else:
                if old.exists():
                    q=pd.read_parquet(old)
                    if len(q) and q.trade_date.max()<end:
                        tailstart=(pd.to_datetime(q.trade_date.max())+pd.Timedelta(days=1)).strftime('%Y%m%d');tail=api.query('index_daily',ts_code=code,start_date=tailstart,end_date=end,fields='ts_code,trade_date,close')
                        if len(tail):q=pd.concat([q[['ts_code','trade_date','close']],tail[['ts_code','trade_date','close']]],ignore_index=True)
                else:q=api.query('index_daily',ts_code=code,start_date=start,end_date=end,fields='ts_code,trade_date,close')
                if len(q)>=5000:raise ValueError(('possible truncation',code,start,end))
                if len(q):
                    assert q.ts_code.eq(code).all() and q.trade_date.between(start,end).all() and not q.trade_date.duplicated().any()
                q.to_parquet(path,index=False)
            if len(q):parts.append(q[['ts_code','trade_date','close']])
        if not parts:audit.append(dict(code=code,status='empty'));continue
        d=pd.concat(parts,ignore_index=True).sort_values('trade_date');assert not d.trade_date.duplicated().any();assert d.close.gt(0).all();d['date']=pd.to_datetime(d.trade_date);d.to_parquet(destination,index=False);audit.append(dict(code=code,status='downloaded',rows=len(d),first=str(d.date.min().date()),last=str(d.date.max().date())));print('SECTOR_PROXY',code,len(d),flush=True)
    (OUT/'manifest.json').write_text(json.dumps(dict(source='Tushare index_daily;catalog index_basic',cutoff='2026-11-13 frozen comparison',usage='Price-index mechanism comparison, NOT tradable ETF cash backtest; no splice of retired SZ aliases',audit=audit),ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
