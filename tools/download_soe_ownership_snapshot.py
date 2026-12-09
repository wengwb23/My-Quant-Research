"""Explicit ownership metadata snapshot, not historical ownership backfill."""
from pathlib import Path
import sys,json,time
import pandas as pd,requests
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tools'))
from download_etf_full_history import Client,save
OUT=ROOT/'data/soe_ownership_20261124'


def main():
 OUT.mkdir(exist_ok=True);client=Client();session=requests.Session();session.trust_env=False;parts=[];audit=[]
 fields='ts_code,name,exchange,list_status,list_date,delist_date,act_name,act_ent_type'
 for status in ['L','D','P']:
  path=OUT/f'stock_basic_{status}.parquet'
  if path.exists():z=pd.read_parquet(path)
  else:
   try:
    resp=session.post('https://api.tushare.pro',json=dict(api_name='stock_basic',token=client.token,params=dict(list_status=status),fields=fields),timeout=35);resp.raise_for_status();data=resp.json()
    if data.get('code')!=0:raise ValueError(str(data.get('msg','API error')))
    z=pd.DataFrame(data['data']['items'],columns=data['data']['fields'])
   except Exception as exc:raise RuntimeError(str(exc).replace(client.token,'[REDACTED]')[:250]) from None
   if len(z)>=6000:raise ValueError('Potential stock_basic truncation; split by exchange before use')
   if len(z):assert z.ts_code.is_unique and z.list_status.eq(status).all()
   save(z,path);time.sleep(.4)
  parts.append(z);audit.append(dict(status=status,rows=len(z)))
 p=pd.concat(parts,ignore_index=True);assert p.ts_code.is_unique
 missing=set(['act_name','act_ent_type'])-set(p.columns)
 if missing:raise ValueError('Ownership fields missing: '+str(missing))
 save(p,OUT/'ownership_snapshot.parquet');p.act_ent_type.fillna('UNKNOWN').value_counts(dropna=False).to_csv(OUT/'ownership_types.csv')
 (OUT/'manifest.json').write_text(json.dumps(dict(snapshot_date='2026-11-24',source='Tushare stock_basic explicit ownership fields',statuses=audit,rows=len(p),missing_owner=int(p.act_ent_type.isna().sum()),historical_ownership=False,not_sufficient_for_PIT_SOE_backtest=True),ensure_ascii=False,indent=2),encoding='utf-8')
 print(p.act_ent_type.fillna('UNKNOWN').value_counts().to_string());print('rows',len(p))

if __name__=='__main__':main()
