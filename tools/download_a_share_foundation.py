"""Resumable security master, calendars and daily full-market adjustment factors."""
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor,as_completed
import sys,json,time,threading,argparse
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import pandas as pd
import requests
from download_etf_full_history import Client,save,combine
OUT=ROOT/'data/a_share_foundation'

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--start',default='20200101');parser.add_argument('--end',default='20261113');parser.add_argument('--workers',type=int,default=3);args=parser.parse_args()
 OUT.mkdir(exist_ok=True);token=Client().token;local=threading.local();lock=threading.Lock();last=[0.];stop=threading.Event()
 stamp=datetime.now().astimezone().strftime('%Y%m%d');metadata=OUT/'metadata'/stamp;metadata.mkdir(parents=True,exist_ok=True)
 def query(endpoint,fields='',**params):
  if stop.is_set():raise RuntimeError('Endpoint quota/permission limit; stopped')
  if not hasattr(local,'session'):local.session=requests.Session();local.session.trust_env=False
  for attempt in range(3):
   with lock:
    wait=max(0,.42-(time.monotonic()-last[0]))
    if wait:time.sleep(wait)
    last[0]=time.monotonic()
   try:
    response=local.session.post('https://api.tushare.pro',json=dict(api_name=endpoint,token=token,params=params,fields=fields),timeout=35);response.raise_for_status();payload=response.json()
    if payload.get('code')!=0:
     msg=str(payload.get('msg','API error')).replace(token,'[REDACTED]')[:220]
     if any(x in msg for x in ['权限','积分','每天','每日','每小时','次/天','次/小时']):stop.set()
     raise RuntimeError(msg)
    return pd.DataFrame(payload['data']['items'],columns=payload['data']['fields'])
   except Exception as exc:
    if stop.is_set() or attempt==2:raise RuntimeError(str(exc).replace(token,'[REDACTED]')[:240]) from None
    time.sleep(2*(attempt+1))
 fields='ts_code,symbol,name,area,industry,fullname,market,exchange,curr_type,list_status,list_date,delist_date,is_hs'
 frames=[]
 for status in ['L','D','P']:
  path=metadata/f'stock_basic_{status}.parquet';z=pd.read_parquet(path) if path.exists() else query('stock_basic',fields=fields,list_status=status)
  assert len(z)<6000 and (z.empty or (z.list_status.eq(status).all() and not z.ts_code.duplicated().any()))
  if not path.exists():save(z,path)
  frames.append(z)
 master=combine(frames);assert not master.ts_code.duplicated().any();save(master,metadata/'securities.parquet')
 calendars=[]
 for year in range(2010,int(args.end[:4])+1):
  start=f'{year}0101';end=min(f'{year}1231',args.end);path=metadata/f'calendar_{year}_{end}.parquet'
  z=pd.read_parquet(path) if path.exists() else query('trade_cal',exchange='SSE',start_date=start,end_date=end)
  dates=pd.to_datetime(z.cal_date);assert len(z)==(pd.Timestamp(end)-pd.Timestamp(start)).days+1 and not dates.duplicated().any()
  assert dates.min()==pd.Timestamp(start) and dates.max()==pd.Timestamp(end)
  if not path.exists():save(z,path)
  calendars.append(z)
 cal=combine(calendars).sort_values('cal_date');save(cal,metadata/'calendar.parquet')
 (OUT/'metadata_latest.json').write_text(json.dumps(dict(snapshot=metadata.relative_to(ROOT).as_posix(),date=stamp),indent=2),encoding='utf-8')
 days=cal.loc[cal.is_open.eq(1)&cal.cal_date.between(args.start,args.end),'cal_date'].tolist();results=[]
 def worker(day):
  path=OUT/'raw/adj_factor'/f'{day}.parquet'
  try:
   cached=path.exists();z=pd.read_parquet(path) if cached else query('adj_factor',fields='ts_code,trade_date,adj_factor',trade_date=day)
   assert 0<len(z)<6000,'empty or capped factor response'
   assert z.trade_date.eq(day).all() and not z.ts_code.duplicated().any(),'wrong day or duplicate'
   assert z.adj_factor.gt(0).all(),'invalid factor'
   if not cached:save(z,path)
   return dict(date=day,status='complete',rows=len(z),cached=cached)
  except Exception as exc:return dict(date=day,status='error',error=type(exc).__name__+': '+str(exc)[:230])
 def checkpoint(finished=False):
  pd.DataFrame(results).to_csv(OUT/'adj_coverage.csv',index=False)
  summary=dict(updated_at=datetime.now().astimezone().isoformat(),finished=finished,start=args.start,end=args.end,metadata=metadata.relative_to(ROOT).as_posix(),securities=len(master),security_status=master.list_status.value_counts().to_dict(),calendar='SSE trading sessions; exchange-specific differences not inferred',requested_days=len(days),completed_days=sum(r['status']=='complete' for r in results),rows=sum(r.get('rows',0) for r in results),stopped_on_limit=stop.is_set(),results=results)
  (OUT/'manifest.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
 checkpoint();print('FOUNDATION_TARGET',len(master),'securities;',len(days),'factor days',flush=True)
 with ThreadPoolExecutor(max_workers=args.workers) as pool:
  for f in as_completed([pool.submit(worker,day) for day in reversed(days)]):
   results.append(f.result())
   if len(results)%100==0:checkpoint();print('FACTOR_PROGRESS',len(results),len(days),'errors',sum(r['status']=='error' for r in results),flush=True)
 checkpoint(True);print('FOUNDATION_COMPLETE',sum(r['status']=='complete' for r in results),len(days),flush=True)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
