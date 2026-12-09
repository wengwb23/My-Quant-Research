"""Probe public Sina quote API from installed AKShare implementation; bounded requests."""
from pathlib import Path
import json,re
import pandas as pd
import requests
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_etf_tail_followup_results';DATA=ROOT/'data/etf_tail_minutes/sina_20261119'

def fetch(symbol,freq,session):
    url='https://quotes.sina.cn/cn/api/jsonp_v2.php/=/CN_MarketDataService.getKLineData'
    response=session.get(url,params=dict(symbol=symbol,scale=freq,ma='no',datalen='1970'),timeout=15);response.raise_for_status();raw=response.text;match=re.search(r'=\s*\((.*)\)\s*;?',raw,re.S)
    if match:raw=match.group(1)
    d=pd.DataFrame(json.loads(raw))
    if d.empty:raise ValueError('empty minute response')
    d=d.rename(columns={'day':'trade_time','volume':'vol'});d['trade_time']=pd.to_datetime(d.trade_time)
    if d.trade_time.duplicated().any():raise ValueError('duplicate timestamps')
    for col in ['open','high','low','close','vol']:d[col]=pd.to_numeric(d[col],errors='coerce')
    if not d[['close','vol']].notna().all().all() or d.vol.lt(0).any():raise ValueError('invalid price or volume')
    # Preserve observed amount if supplied; unavailable stays missing, never close*volume.
    if 'amount' not in d:d['amount']=float('nan')
    else:d['amount']=pd.to_numeric(d.amount,errors='coerce')
    d['ts_code']=symbol[2:]+('.SH' if symbol.startswith('sh') else '.SZ');d['freq']=str(freq);d['source']='sina_public';return d.sort_values('trade_time')

def main():
    OUT.mkdir(exist_ok=True);DATA.mkdir(parents=True,exist_ok=True);session=requests.Session();records=[]
    for symbol,freq,kind in [('sh510300','5','ETF'),('sz159919','5','ETF'),('sh510300','1','ETF'),('sh000300','5','index')]:
        try:
            d=fetch(symbol,freq,session);d=d[d.trade_time.between('2026-01-01','2026-11-19 16:00:00')]
            if d.empty:raise ValueError('no data in requested year/date window')
            code=d.ts_code.iloc[0];d.to_parquet(DATA/f'{code}_{freq}min.parquet',index=False);records.append(dict(code=code,freq=freq,asset=kind,status='verified_response',rows=len(d),first=str(d.trade_time.min()),last=str(d.trade_time.max())));print(code,freq,len(d),flush=True)
        except Exception as exc:records.append(dict(symbol=symbol,freq=freq,asset=kind,status='unavailable',error=str(exc)[:220]));print(symbol,freq,'unavailable',flush=True)
    pd.DataFrame(records).to_csv(OUT/'secondary_probe_audit.csv',index=False)

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
