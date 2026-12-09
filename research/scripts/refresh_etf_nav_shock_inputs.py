"""Bounded NAV refresh for retrospective daily-price/NAV attribution."""
from pathlib import Path
import os
import pandas as pd
import requests
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_etf_nav_shocks_results/inputs'

def main():
    OUT.mkdir(parents=True,exist_ok=True);token=os.getenv('TUSHARE_TOKEN') or (ROOT/'token.txt').read_text(encoding='utf-8').strip();session=requests.Session();session.trust_env=False;audit=[]
    for date in ['20261116','20261117','20261118','20261119']:
        path=OUT/f'fund_nav_{date}.parquet'
        if path.exists():audit.append(dict(date=date,status='cached',rows=len(pd.read_parquet(path))));continue
        try:
            parts=[]
            for offset in range(0,20000,2000):
                response=session.post('https://api.tushare.pro',json=dict(api_name='fund_nav',token=token,params=dict(nav_date=date,market='E',limit=2000,offset=offset),fields=''),timeout=15);response.raise_for_status();z=response.json()
                if z.get('code')!=0:raise ValueError(str(z.get('msg','API error')).replace(token,'[REDACTED]'))
                page=pd.DataFrame(z['data']['items'],columns=z['data']['fields'])
                if len(page)>2000:raise ValueError('pagination limit ignored')
                if not page.empty:parts.append(page)
                if len(page)<2000:break
            else:raise ValueError('pagination safety limit')
            f=pd.concat(parts,ignore_index=True) if parts else page
            if f.empty:raise ValueError('empty response')
            if not f.nav_date.eq(date).all() or f.ts_code.duplicated().any():raise ValueError('wrong-date/duplicate NAV response')
            f.to_parquet(path,index=False);audit.append(dict(date=date,status='verified_response',rows=len(f)));print(date,len(f),flush=True)
        except Exception as exc:audit.append(dict(date=date,status='unavailable',error=str(exc).replace(token,'[REDACTED]')[:240]));print(date,'unavailable',flush=True)
    pd.DataFrame(audit).to_csv(OUT/'refresh_audit.csv',index=False)

if __name__=='__main__':main()
