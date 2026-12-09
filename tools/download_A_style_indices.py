"""Small resumable Tushare download for same-parent CSI300 growth/value index proxies."""
from pathlib import Path
import sys,json
import pandas as pd
from download_etf_full_history import Client

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'data/A_macro_proxy_20261113'

def main():
    OUT.mkdir(exist_ok=True);api=Client();audit=[]
    for number in ['000918','000919']:
        destination=OUT/f'{number}.parquet'
        if destination.exists():
            z=pd.read_parquet(destination);audit.append(dict(index=number,status='reused',rows=len(z),start=str(z.date.min().date()),end=str(z.date.max().date())));continue
        code=None
        for suffix in ['SH','CSI']:
            try:
                probe=api.query('index_daily',ts_code=f'{number}.{suffix}',start_date='20261102',end_date='20261113')
                if len(probe):code=f'{number}.{suffix}';break
            except RuntimeError as exc:
                audit.append(dict(index=number,status='probe_error',code=f'{number}.{suffix}',error=str(exc)))
                if '权限' in str(exc) or '积分' in str(exc):break
        if code is None:audit.append(dict(index=number,status='unavailable'));continue
        parts=[]
        for start,end in [('20100101','20141231'),('20150101','20191231'),('20200101','20241231'),('20250101','20261113')]:
            path=OUT/f'{code}_{start}_{end}.parquet'
            if path.exists():q=pd.read_parquet(path)
            else:
                q=api.query('index_daily',ts_code=code,start_date=start,end_date=end)
                if q.empty or len(q)>=5000:raise ValueError(('Empty or potentially truncated index response',code,start,end,len(q)))
                assert q.ts_code.eq(code).all() and q.trade_date.between(start,end).all();assert not q.trade_date.duplicated().any();q.to_parquet(path,index=False)
            parts.append(q)
        z=pd.concat(parts,ignore_index=True);z['date']=pd.to_datetime(z.trade_date);z=z.sort_values('date');assert not z.date.duplicated().any();assert z.close.gt(0).all();z.to_parquet(destination,index=False);audit.append(dict(index=number,code=code,status='downloaded',rows=len(z),start=str(z.date.min().date()),end=str(z.date.max().date())));print('STYLE_INDEX',number,len(z),flush=True)
    (OUT/'manifest.json').write_text(json.dumps(dict(source='Tushare index_daily',cutoff='2026-11-13 frozen historical comparison',usage='growth/value same-parent price index return difference is a style proxy, not Barra pure Growth/Value',audit=audit),ensure_ascii=False,indent=2),encoding='utf-8')
    print('STYLE_DATA_STATUS',[(x['index'],x['status']) for x in audit],flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
