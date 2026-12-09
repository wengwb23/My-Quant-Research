"""Bounded authorized minute-data access probe; no credentials in logs."""
from pathlib import Path
import os,json
import pandas as pd
import requests
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_etf_tail_trading_results'

def main():
    (OUT/'inputs').mkdir(parents=True,exist_ok=True);token=os.getenv('TUSHARE_TOKEN') or (ROOT/'token.txt').read_text(encoding='utf-8').strip();session=requests.Session();session.trust_env=False;records=[]
    jobs=[('etf_mins',dict(ts_code='510300.SH',freq='1min',start_date='2026-11-16 09:00:00',end_date='2026-11-18 16:00:00'),'SH_recent'),('etf_mins',dict(ts_code='159919.SZ',freq='1min',start_date='2026-11-16 09:00:00',end_date='2026-11-18 16:00:00'),'SZ_recent')]
    for api,params,name in jobs:
        try:
            r=session.post('https://api.tushare.pro',json=dict(api_name=api,token=token,params=params,fields=''),timeout=20);r.raise_for_status();result=r.json()
            if result.get('code')!=0:raise ValueError(str(result.get('msg','API error')).replace(token,'[REDACTED]'))
            f=pd.DataFrame(result['data']['items'],columns=result['data']['fields'])
            if f.empty:raise ValueError('empty response')
            if len(f)>=8000:raise ValueError('possible cap; not complete')
            if not f.ts_code.eq(params['ts_code']).all() or f.trade_time.duplicated().any():raise ValueError('wrong code or duplicate timestamps')
            times=pd.to_datetime(f.trade_time)
            if not times.between(params['start_date'],params['end_date']).all():raise ValueError('wrong date window')
            f.to_parquet(OUT/'inputs'/f'{name}.parquet',index=False);records.append(dict(api=api,case=name,status='verified_response',rows=len(f),first=str(times.min()),last=str(times.max())));print(name,len(f),flush=True)
        except Exception as exc:
            msg=str(exc).replace(token,'[REDACTED]')[:300];records.append(dict(api=api,case=name,status='unavailable',error=msg));print(name,msg,flush=True)
            if any(x in msg for x in ['没有访问','没有权限','没有接口','访问权限','权限不足','需单独','未开通']):break
    pd.DataFrame(records).to_csv(OUT/'minute_access_audit.csv',index=False)

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
