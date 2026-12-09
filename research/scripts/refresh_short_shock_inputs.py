"""Bounded, validated data refresh for daily ETF shock diagnostics."""
from pathlib import Path
import os,json
import pandas as pd
import requests
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/research_etf_short_shocks_results/inputs'

def main():
    OUT.mkdir(parents=True,exist_ok=True);token=os.getenv('TUSHARE_TOKEN') or (ROOT/'token.txt').read_text(encoding='utf-8').strip();session=requests.Session();session.trust_env=False;audit=[]
    jobs=[('index_daily',dict(ts_code='000300.SH',start_date='20090101',end_date='20261119'),'market300')]
    for status in ['L','D','I']:jobs.append(('fund_basic',dict(market='E',status=status),'fund_basic_'+status))
    for date in pd.bdate_range('2026-11-16','2026-11-19').strftime('%Y%m%d'):
        for api in ['fund_daily','fund_adj']:jobs.append((api,dict(trade_date=date),api+'_'+date))
    for api,params,name in jobs:
        path=OUT/(name+'.parquet')
        if path.exists():audit.append(dict(request=name,status='cached',rows=len(pd.read_parquet(path))));continue
        try:
            response=session.post('https://api.tushare.pro',json=dict(api_name=api,token=token,params=params,fields=''),timeout=15);response.raise_for_status();z=response.json()
            if z.get('code')!=0:raise ValueError(str(z.get('msg','API error')).replace(token,'[REDACTED]'))
            f=pd.DataFrame(z['data']['items'],columns=z['data']['fields'])
            if f.empty:raise ValueError('empty response; not accepted as current coverage')
            if len(f)>=(15000 if api=='fund_basic' else 5000):raise ValueError('possible response truncation')
            if 'trade_date' in params:
                if not f.trade_date.eq(params['trade_date']).all() or f.ts_code.duplicated().any():raise ValueError('wrong dates or duplicate codes')
            elif api=='index_daily':
                if not f.ts_code.eq('000300.SH').all() or f.trade_date.duplicated().any() or not f.trade_date.between('20090101','20261119').all():raise ValueError('invalid market response')
            f.to_parquet(path,index=False);audit.append(dict(request=name,status='verified_response',rows=len(f)));print(name,len(f),flush=True)
        except Exception as exc:
            audit.append(dict(request=name,status='unavailable',error=str(exc).replace(token,'[REDACTED]')[:240]));print(name,'unavailable',flush=True)
    pd.DataFrame(audit).to_csv(OUT/'refresh_audit.csv',index=False)

if __name__=='__main__':main()
