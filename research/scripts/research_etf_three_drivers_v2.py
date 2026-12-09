"""Expanded mechanism study; no dashboard or live-rule changes."""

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
from concurrent.futures import ThreadPoolExecutor
import sys,json,time
import numpy as np
import pandas as pd
from research_etf_three_drivers import query,INDEX,CACHE as OLD
from download_etf_full_history import Client,ranged,DEST as STORE
from research_etf_frozen_validation import context,select

ROOT=PROJECT_ROOT;OUT=ROOT/'research/results/research_etf_three_drivers_v2_results';CACHE=OUT/'raw'

def weights():
 CACHE.mkdir(parents=True,exist_ok=True)
 protocol=OUT/'protocol.json'
 if not protocol.exists():protocol.write_text(json.dumps(dict(registered_at=datetime.now().astimezone().isoformat(),
  scope='six fixed benchmark-matched ETFs, 2020-01-02 to2026-11-02; expanded historical mechanism diagnosis, not fresh OOS',
  flags='Same earnings/price-expansion/repair definitions as pilot, coverage60%, 31-day lag weights',
  A='Independent original 60/252 regression for each fixed ETF, plus original-representative subset bridge',
  additions='Revenue corroboration; weighted internal breadth; fresh financial weight since previous signal; confirmation transition pre20 vs next holding period',
  comparisons='Same-month paired within common positive20 and positiveA candidates; all/high/low; years and omit-one-sector',
  statistics='5000 circular6-month bootstrap; seed2026111241; no threshold optimization or executable strategy promotion',
  financial_dates='end_date<=ann_date<signal; snapshots<=signal-31days; previous-quarter growth difference; no forecast data claimed'),ensure_ascii=False,indent=2),encoding='utf-8')
 jobs=[]
 for period in pd.period_range('2019Q3','2026Q3',freq='Q'):
  first=period.end_time.normalize().replace(day=1);last=period.end_time.normalize()
  for etf,index in INDEX.items():jobs.append((index,first,last))
 def worker(job):
  index,first,last=job;name=f'{index}_{last:%Y%m%d}_weights.parquet'
  if (OLD/name).exists():return pd.read_parquet(OLD/name)
  z=query('index_weight',dict(index_code=index,start_date=first.strftime('%Y%m%d'),end_date=last.strftime('%Y%m%d')),'index_code,con_code,trade_date,weight',CACHE/name);time.sleep(.4);return z
 with ThreadPoolExecutor(max_workers=3) as pool:frames=list(pool.map(worker,jobs))
 z=pd.concat([f for f in frames if f is not None and not f.empty],ignore_index=True).drop_duplicates();z.to_parquet(OUT/'index_weights.parquet',index=False)
 print('WEIGHTS',len(z),z.con_code.nunique(),flush=True)

def downloads():
 codes=sorted(pd.read_parquet(OUT/'index_weights.parquet').con_code.unique())
 # Reuse complete long stock histories and existing three-year component histories.
 stock=pd.read_parquet(ROOT/'data/prices.parquet',columns=['date','code','adj_close']);stock=stock[stock.code.isin(codes)].rename(columns={'code':'ts_code'})
 frames=[stock]
 for code in codes:
  d=STORE/'components/stocks'/f'{code}_daily.parquet';a=STORE/'components/stocks'/f'{code}_adj_factor.parquet'
  if d.exists() and a.exists():
   z=pd.read_parquet(d).merge(pd.read_parquet(a),on=['ts_code','trade_date'],validate='one_to_one');z['date']=pd.to_datetime(z.trade_date);z['adj_close']=z.close*z.adj_factor;frames.append(z[['date','ts_code','adj_close']])
 known=set(stock.ts_code)
 for code in codes:
  if (STORE/'components/stocks'/f'{code}_daily.parquet').exists():known.add(code)
 client=Client()
 def worker(code):
  financial=query('fina_indicator',dict(ts_code=code,start_date='20170101',end_date='20261102'),'ts_code,ann_date,end_date,netprofit_yoy,dt_netprofit_yoy,or_yoy,q_netprofit_yoy',CACHE/f'{code}_financial.parquet')
  if financial is not None and len(financial)>=100:
   chunks=[]
   for start,end in [('20170101','20211231'),('20220101','20261102')]:
    part=query('fina_indicator',dict(ts_code=code,start_date=start,end_date=end),'ts_code,ann_date,end_date,netprofit_yoy,dt_netprofit_yoy,or_yoy,q_netprofit_yoy',CACHE/f'{code}_{start}_financial_chunk.parquet')
    if part is None or len(part)>=100:raise ValueError(f'{code}: financial chunk incomplete')
    chunks.append(part)
   financial=pd.concat(chunks,ignore_index=True).drop_duplicates();financial.to_parquet(CACHE/f'{code}_financial.parquet',index=False)
  price=None
  if code not in known:
   dpath=CACHE/f'{code}_daily.parquet';apath=CACHE/f'{code}_adj.parquet'
   d=pd.read_parquet(dpath) if dpath.exists() else client.query('daily',ts_code=code,start_date='20190901',end_date='20261102')
   a=pd.read_parquet(apath) if apath.exists() else client.query('adj_factor',ts_code=code,start_date='20190901',end_date='20261102')
   if len(d)>=2000 or len(a)>=2000:raise ValueError(f'{code}: stock history cap')
   d.to_parquet(dpath,index=False);a.to_parquet(apath,index=False)
   if len(d) and len(a):
    z=d.merge(a,on=['ts_code','trade_date'],validate='one_to_one');z['date']=pd.to_datetime(z.trade_date);z['adj_close']=z.close*z.adj_factor;price=z[['date','ts_code','adj_close']]
  time.sleep(.4);return code,price
 with ThreadPoolExecutor(max_workers=3) as pool:
  for i,(code,price) in enumerate(pool.map(worker,codes)):
   if price is not None:frames.append(price)
   if i%25==0:print('DOWNLOADS',i,len(codes),flush=True)
 z=pd.concat(frames,ignore_index=True).drop_duplicates(['date','ts_code'],keep='last');z.to_parquet(OUT/'stock_prices.parquet',index=False)
 print('STOCKS_DONE',len(codes),len(z),flush=True)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8')
 if sys.argv[1]=='weights':weights()
 elif sys.argv[1]=='downloads':downloads()
