"""Point-in-time three-driver research data; credentials never logged."""

# Shared project locations and imports, independent of the script folder.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_root = getattr(_layout_sys.modules.get('project_paths'), 'ROOT', None)
if _layout_root is None:
    _layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '_generated.py')).resolve()
    _layout_root = next(p for p in _layout_file.parents if (p / 'project_paths.py').is_file())
if str(_layout_root) not in _layout_sys.path:
    _layout_sys.path.insert(0, str(_layout_root))
from project_paths import ROOT as PROJECT_ROOT, source_path

from pathlib import Path
from datetime import datetime
import os,json,time,sys
import requests
import pandas as pd
ROOT=PROJECT_ROOT
OUT=ROOT/'research/results/research_etf_three_drivers_results';CACHE=OUT/'raw'
ETFS=['159930.SZ','515220.SH','512980.SH','515050.SH','159766.SZ','515250.SH']
INDEX={'159930.SZ':'000928.SH','515220.SH':'399998.SZ','512980.SH':'399971.SZ','515050.SH':'931079.CSI','159766.SZ':'930633.CSI','515250.SH':'399976.SZ'}

def query(api,params,fields,path):
 if path.exists():return pd.read_parquet(path)
 token=os.getenv('TUSHARE_TOKEN') or (ROOT/'token.txt').read_text(encoding='utf-8').strip()
 session=requests.Session();session.trust_env=False
 for attempt in range(3):
  try:
   r=session.post('https://api.tushare.pro',json=dict(api_name=api,token=token,params=params,fields=fields),timeout=25);r.raise_for_status();z=r.json()
   if z.get('code')!=0:raise ValueError(str(z.get('msg','API error')).replace(token,'[REDACTED]'))
   data=z['data'];frame=pd.DataFrame(data['items'],columns=data['fields']);frame.to_parquet(path,index=False);return frame
  except Exception as exc:
   message=str(exc).replace(token,'[REDACTED]')[:180]
   if attempt==2 or '权限' in message or '积分' in message:
    (path.with_suffix('.error.json')).write_text(json.dumps(dict(api=api,error=message),ensure_ascii=False),encoding='utf-8')
    print('UNAVAILABLE',api,message,flush=True);return None
   time.sleep(2)

def probe():
 CACHE.mkdir(parents=True,exist_ok=True)
 for c in ETFS:
  z=query('fund_portfolio',dict(ts_code=c,start_date='20180101',end_date='20261102'),'ts_code,ann_date,end_date,symbol,mkv,amount,stk_mkv_ratio',(CACHE/f'{c}_portfolio.parquet'))
  print('HOLDINGS',c,0 if z is None else len(z),flush=True)
 z=query('fina_indicator',dict(ts_code='600028.SH',start_date='20170101',end_date='20261102'),'ts_code,ann_date,end_date,netprofit_yoy,dt_netprofit_yoy,or_yoy,q_netprofit_yoy',(CACHE/'600028.SH_financial.parquet'))
 print('FINANCIAL_PROBE',0 if z is None else len(z),flush=True)

def weights():
 from concurrent.futures import ThreadPoolExecutor
 CACHE.mkdir(parents=True,exist_ok=True)
 protocol=OUT/'protocol.json'
 if not protocol.exists():protocol.write_text(json.dumps(dict(registered_at=datetime.now().astimezone().isoformat(),
  study='2022-2024 six-sector pilot, driver evidence flags overlap, not mutually exclusive causal labels',
  constituents='Quarterly index weights, usable only 31 calendar days after snapshot date; latest snapshot <= signal-31d; max age180d',
  earnings='Latest announced report with end_date<=ann_date<signal; median latest-report netprofit_yoy>0 and median change from previous-quarter report>0, at least60% snapshot weight coverage',
  theme='20d price>0 and A>0, no earnings-confirmation flag; internal20d positive-return breadth>=.5; descriptive price expansion without earnings confirmation, not proof of theme causality',
  repair='20d price>0 and preceding nonoverlap40d price<0',
  labels='next monthly raw ETF return, max80-session two-boundary holding availability; no strategy promotion',
  validation='all/low breadth and by year; clustered monthly 6-month bootstrap5000; sensitivity at40/60/80 percent data weight coverage',
  cautions='Index holdings approximate ETF; no publication timestamps for weight feed; strict lag conservative not audit-grade as-of archive; report revisions can be backfilled; three years/six sectors not market-wide proof'),ensure_ascii=False,indent=2),encoding='utf-8')
 jobs=[]
 for period in pd.period_range('2021Q3','2024Q4',freq='Q'):
  start=(period.end_time-pd.offsets.MonthBegin(1)).strftime('%Y%m%d');end=period.end_time.strftime('%Y%m%d')
  for etf,index in INDEX.items():jobs.append((etf,index,start,end))
 def worker(job):
  etf,index,start,end=job
  z=query('index_weight',dict(index_code=index,start_date=start,end_date=end),'index_code,con_code,trade_date,weight',CACHE/f'{index}_{end}_weights.parquet');time.sleep(.6)
  return (etf,end,0 if z is None else len(z))
 with ThreadPoolExecutor(max_workers=3) as pool:
  for i,result in enumerate(pool.map(worker,jobs)):
   if i%12==0:print('WEIGHTS',i,len(jobs),result,flush=True)
 frames=[pd.read_parquet(p) for p in CACHE.glob('*_weights.parquet')]
 if frames:
  z=pd.concat(frames,ignore_index=True);z.to_parquet(OUT/'index_weights.parquet',index=False)
  print('WEIGHT_STOCKS',z.con_code.nunique(),flush=True)

def stocks():
 from concurrent.futures import ThreadPoolExecutor
 weights=pd.read_parquet(OUT/'index_weights.parquet');codes=sorted(weights.con_code.unique())
 def worker(code):
  z=query('fina_indicator',dict(ts_code=code,start_date='20200101',end_date='20241231'),'ts_code,ann_date,end_date,netprofit_yoy,dt_netprofit_yoy,or_yoy,q_netprofit_yoy',CACHE/f'{code}_financial.parquet')
  time.sleep(.4)
  d=query('daily',dict(ts_code=code,start_date='20210901',end_date='20241231'),'ts_code,trade_date,close',CACHE/f'{code}_daily.parquet')
  a=query('adj_factor',dict(ts_code=code,start_date='20210901',end_date='20241231'),'ts_code,trade_date,adj_factor',CACHE/f'{code}_adj.parquet');time.sleep(.5)
  return code,0 if z is None else len(z),0 if d is None else len(d)
 with ThreadPoolExecutor(max_workers=3) as pool:
  for i,result in enumerate(pool.map(worker,codes)):
   if i%15==0:print('STOCKS',i,len(codes),result,flush=True)
 print('STOCK_DOWNLOAD_COMPLETE',flush=True)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8')
 if len(sys.argv)==1:probe()
 elif sys.argv[1]=='weights':weights()
 elif sys.argv[1]=='stocks':stocks()
