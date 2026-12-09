"""Resumable 2010+ all Shanghai/Shenzhen ETF data warehouse."""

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
import argparse,json,os,time,threading
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
import pandas as pd
import requests
ROOT=PROJECT_ROOT;DEST=ROOT/'data/etf_full_history_2010'

def save(frame,path):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+f'.{os.getpid()}.{threading.get_ident()}.tmp');frame.to_parquet(tmp,index=False);tmp.replace(path)

def combine(parts):
 frames=[p for p in parts if not p.empty]
 if not frames:return parts[0].iloc[:0] if parts else pd.DataFrame()
 columns=list(dict.fromkeys(c for frame in frames for c in frame.columns))
 return pd.concat([frame.dropna(axis=1,how='all') for frame in frames],ignore_index=True).reindex(columns=columns)

class Client:
 def __init__(self):
  self.token=os.getenv('TUSHARE_TOKEN') or (ROOT/'token.txt').read_text(encoding='utf-8').strip();self.local=threading.local();self.lock=threading.Lock();self.last=0.
 def query(self,api,**params):
  if not hasattr(self.local,'session'):
   self.local.session=requests.Session();self.local.session.trust_env=False
  for attempt in range(4):
   with self.lock:
    delay=max(0,.34-(time.monotonic()-self.last))
    if delay:time.sleep(delay)
    self.last=time.monotonic()
   try:
    r=self.local.session.post('https://api.tushare.pro',json=dict(api_name=api,token=self.token,params=params,fields=''),timeout=35);r.raise_for_status();z=r.json()
    if z.get('code')!=0:raise ValueError(str(z.get('msg','API error')))
    return pd.DataFrame(z['data']['items'],columns=z['data']['fields'])
   except Exception as exc:
    msg=str(exc).replace(self.token,'[REDACTED]')[:240]
    if any(v in msg for v in ['权限','积分']) or attempt==3:raise RuntimeError(f'{api}: {msg}') from None
    time.sleep(2*(attempt+1))

def catalog(api,end):
 meta=DEST/'metadata';meta.mkdir(parents=True,exist_ok=True)
 funds=[];etfs=[];errors=[]
 for status in ['L','D','I']:
  path=meta/f'fund_{status}_{end}.parquet'
  if path.exists():z=pd.read_parquet(path)
  else:z=api.query('fund_basic',market='E',status=status);save(z,path)
  if len(z)>=15000:raise ValueError('fund_basic row cap')
  funds.append(z)
 denied=meta/'etf_basic_unavailable.json'
 if not denied.exists():
  for status in ['L','D','P']:
   try:
    path=meta/f'etf_{status}_{end}.parquet'
    z=pd.read_parquet(path) if path.exists() else api.query('etf_basic',list_status=status)
    if len(z)>=5000:raise ValueError('etf_basic row cap')
    save(z,path);etfs.append(z)
   except Exception as exc:
    denied.write_text(json.dumps(dict(error=str(exc),date=end),ensure_ascii=False),encoding='utf-8');break
 allfund=pd.DataFrame([row for f in funds for row in f.to_dict('records')]).drop_duplicates('ts_code')
 mask=allfund.name.fillna('').str.contains('ETF',case=False)&~allfund.name.fillna('').str.contains('联接')
 if etfs:
  e=pd.concat(etfs,ignore_index=True).drop_duplicates('ts_code');save(e,meta/'etf_specific.parquet');mask|=allfund.ts_code.isin(e.ts_code)
 result=allfund[mask].copy();result['identification']='fund_basic ETF name excluding feeder; augmented by etf_basic when available'
 result['listed']=pd.to_datetime(result.list_date,errors='coerce');result['ended']=pd.to_datetime(result.delist_date,errors='coerce')
 save(allfund,meta/'all_exchange_funds.parquet');save(result,DEST/'catalog.parquet')
 result.to_csv(DEST/'catalog.csv',index=False,encoding='utf-8-sig')
 print('CATALOG',len(result),'STATUS',result.status.value_counts().to_dict(),flush=True)
 return result

def ranged(api,endpoint,code,start,end):
 if start>end:return pd.DataFrame()
 path=DEST/'requests'/endpoint/f'{code}_{start:%Y%m%d}_{end:%Y%m%d}.parquet'
 if path.exists():return pd.read_parquet(path)
 z=api.query(endpoint,ts_code=code,start_date=start.strftime('%Y%m%d'),end_date=end.strftime('%Y%m%d'))
 if len(z)>=2000:
  if start==end:raise ValueError('Single-code single-date response cap')
  mid=(start+pd.Timedelta(days=(end-start).days//2)).normalize()
  parts=[ranged(api,endpoint,code,start,mid),ranged(api,endpoint,code,mid+pd.Timedelta(days=1),end)]
  z=combine(parts)
 if not z.empty:
  if not z.ts_code.eq(code).all():raise ValueError(f'{endpoint}: returned wrong code for {code}')
  date_col='trade_date' if 'trade_date' in z else 'nav_date' if 'nav_date' in z else 'end_date'
  dates=pd.to_datetime(z[date_col])
  if not dates.between(start,end).all():raise ValueError(f'{endpoint}: response outside requested dates {start}..{end}')
 save(z,path);return z

def paged(api,endpoint,path,**params):
 if path.exists():return pd.read_parquet(path)
 frames=[];last=None
 for offset in range(0,400000,2000):
  z=api.query(endpoint,limit=2000,offset=offset,**params)
  if not z.empty:
   signature=pd.util.hash_pandas_object(z,index=False).sum()
   if signature==last:raise ValueError(f'{endpoint} ignores pagination; not safe to mark complete')
   last=signature;frames.append(z)
  if len(z)<2000:
   result=pd.concat(frames,ignore_index=True) if frames else z;save(result,path);return result
 raise ValueError(f'{endpoint}: pagination safety limit')

SOURCES=[ROOT/'data/etf_broad_validation/raw',ROOT/'data/etf_broad_validation/coverage_expansion/raw',ROOT/'data/etf_expanded_20261103/raw']
def reused(code,endpoint):
 cols={'fund_daily':['ts_code','trade_date','open','high','low','close','pre_close','change','pct_chg','vol','amount'],
       'fund_adj':['ts_code','trade_date','adj_factor'],'fund_share':['ts_code','trade_date','fd_share']}[endpoint]
 frames=[]
 own=DEST/'raw'/f'{code}_{endpoint}.parquet'
 if own.exists():frames.append(pd.read_parquet(own))
 for source in SOURCES:
  path=source/f'{code}_{endpoint}.parquet'
  if path.exists():frames.append(pd.read_parquet(path))
  if endpoint!='fund_share':
   path=source/f'{code}_merged.parquet'
   if path.exists():
    z=pd.read_parquet(path);frames.append(z[[c for c in cols if c in z]])
 clean=[]
 for z in frames:
  if not z.empty and {'ts_code','trade_date'}.issubset(z):
   z=z.copy();z['trade_date']=pd.to_datetime(z.trade_date.astype(str),format='%Y%m%d',errors='coerce').dt.strftime('%Y%m%d')
   if endpoint=='fund_adj':z=z[z.adj_factor.gt(0)]
   clean.append(z[[c for c in cols if c in z]])
 return pd.concat(clean,ignore_index=True).drop_duplicates(['ts_code','trade_date'],keep='first') if clean else pd.DataFrame(columns=cols)

def history(api,meta,end,workers):
 calendar=api.query('trade_cal',exchange='SSE',start_date='20100101',end_date=end)
 save(calendar,DEST/'trade_calendar.parquet')
 days=pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.is_open.astype(int).eq(1),'cal_date'])).sort_values()
 probe_start=(pd.Timestamp(end)-pd.Timedelta(days=25)).strftime('%Y%m%d')
 probe=api.query('fund_daily',ts_code='510300.SH',start_date=probe_start,end_date=end)
 if probe.empty:raise ValueError('Cannot verify latest quote date')
 latest=pd.to_datetime(probe.trade_date).max();latest=min(latest,pd.Timestamp(end))
 print('LATEST_CONFIRMED',latest.date(),flush=True)
 tails={}
 for endpoint in ['fund_daily','fund_adj','fund_share']:
  frames=[]
  for date in days[(days>=pd.Timestamp('2026-11-04'))&(days<=latest)]:
   path=DEST/'snapshots'/endpoint/f'{date:%Y%m%d}.parquet'
   z=paged(api,endpoint,path,trade_date=date.strftime('%Y%m%d'))
   if not z.empty:frames.append(z[z.ts_code.isin(meta.ts_code)])
  allrows=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
  tails[endpoint]={code:g for code,g in allrows.groupby('ts_code')} if len(allrows) else {}
  print('TAILS',endpoint,len(allrows),flush=True)
 def fetch(row):
  code=row.ts_code;start=max(pd.Timestamp('2010-01-01'),row.listed) if pd.notna(row.listed) else pd.Timestamp('2010-01-01')
  stop=min(latest,row.ended) if pd.notna(row.ended) else latest
  statuspath=DEST/'per_code_status'/f'{code}.json'
  if statuspath.exists():
   old=json.loads(statuspath.read_text(encoding='utf-8'))
   if old.get('requested_end')==str(stop.date()) and old.get('finished'):return old
  result=dict(code=code,requested_start=str(start.date()),requested_end=str(stop.date()),finished=False,issues=[])
  tables={}
  for endpoint in ['fund_daily','fund_adj','fund_share']:
   try:
    z=reused(code,endpoint)
    # Historical cache and full-market tail are separate proven intervals. Fill the gap BEFORE concatenating tails.
    z=z[z.trade_date.between(start.strftime('%Y%m%d'),stop.strftime('%Y%m%d'))] if not z.empty else z
    parts=[z] if not z.empty else []
    if start<=stop:
     if z.empty:parts.append(ranged(api,endpoint,code,start,stop))
     else:
      first=pd.to_datetime(z.trade_date.min());last=pd.to_datetime(z.trade_date.max())
      if start<first:parts.append(ranged(api,endpoint,code,start,first-pd.Timedelta(days=1)))
      tail=tails[endpoint].get(code,pd.DataFrame())
      if not tail.empty:
       tail=tail[tail.trade_date.astype(str).between(start.strftime('%Y%m%d'),stop.strftime('%Y%m%d'))]
      if not tail.empty:
       boundary=pd.to_datetime(tail.trade_date.min())
       if last+pd.Timedelta(days=1)<boundary:parts.append(ranged(api,endpoint,code,last+pd.Timedelta(days=1),boundary-pd.Timedelta(days=1)))
       parts.append(tail)
      elif last<stop:parts.append(ranged(api,endpoint,code,last+pd.Timedelta(days=1),stop))
    valid=[p for p in parts if not p.empty]
    z=pd.concat(valid,ignore_index=True).drop_duplicates(['ts_code','trade_date'],keep='last').sort_values('trade_date') if valid else z
    save(z,DEST/'raw'/f'{code}_{endpoint}.parquet');tables[endpoint]=z;result[endpoint+'_rows']=len(z)
   except Exception as exc:result['issues'].append(str(exc)[:300])
  if 'fund_daily' in tables:
   d=tables['fund_daily'].copy()
   if not d.empty:
    if 'fund_adj' in tables and not tables['fund_adj'].empty:d=d.merge(tables['fund_adj'][['ts_code','trade_date','adj_factor']],on=['ts_code','trade_date'],how='left',validate='one_to_one')
    else:d['adj_factor']=np.nan
    if 'fund_share' in tables and not tables['fund_share'].empty:d=d.merge(tables['fund_share'][['ts_code','trade_date','fd_share']],on=['ts_code','trade_date'],how='left',validate='one_to_one')
    else:d['fd_share']=np.nan
    d['date']=pd.to_datetime(d.trade_date);d['adj_close']=d.close*d.adj_factor
    result.update(first=str(d.date.min().date()),last=str(d.date.max().date()),adj_missing=int(d.adj_factor.isna().sum()),share_exact_missing=int(d.fd_share.isna().sum()))
    expected=days[(days>=start)&(days<=stop)];missing=expected.difference(pd.DatetimeIndex(d.date))
    result['calendar_quote_gaps']=len(missing)
    result['gap_examples']=[str(x.date()) for x in missing[:10]]
    save(d,DEST/'daily'/f'{code}.parquet')
   else:result['issues'].append('No available daily quotes; catalog entry not fabricated')
  result['finished']=len(result['issues'])==0
  statuspath.parent.mkdir(exist_ok=True);tmp=statuspath.with_suffix('.tmp');tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(statuspath)
  return result
 rows=list(meta.itertuples());results=[]
 with ThreadPoolExecutor(max_workers=workers) as pool:
  futures=[pool.submit(fetch,row) for row in rows]
  for future in as_completed(futures):
   try:results.append(future.result())
   except Exception as exc:results.append(dict(code='worker_failure',finished=False,issues=[str(exc)[:300]]))
   if len(results)%25==0:
    print('ETF_PROGRESS',len(results),len(rows),'QUOTE_ROWS',sum(x.get('fund_daily_rows',0) for x in results),'ISSUES',sum(not x.get('finished',False) for x in results),flush=True)
    pd.DataFrame(results).to_json(DEST/'progress.json',orient='records',force_ascii=False,indent=2)
 frame=pd.DataFrame(results);frame.to_parquet(DEST/'coverage.parquet',index=False);frame.to_csv(DEST/'coverage.csv',index=False,encoding='utf-8-sig')
 (DEST/'history_status.json').write_text(json.dumps(dict(requested_end=end,latest_verified=str(latest.date()),catalog=len(meta),processed=len(results),finished=int(frame.finished.sum()),quote_rows=int(frame.fund_daily_rows.fillna(0).sum())),indent=2),encoding='utf-8')
 print('HISTORY_COMPLETE',len(results),flush=True)

def extras(api,meta,end):
 # Basic benchmark components: annual historical snapshots plus the latest available month.
 constituent_frames=[]
 for index in ['000300.SH','000905.SH','000852.SH']:
  for year in range(2010,2027):
   month=f'{year}12' if year<2026 else end[:6]
   first=pd.Timestamp(month+'01');last=min(first+pd.offsets.MonthEnd(0),pd.Timestamp(end))
   path=DEST/'components'/'index_weights'/f'{index}_{month}.parquet'
   try:
    z=pd.read_parquet(path) if path.exists() else api.query('index_weight',index_code=index,start_date=first.strftime('%Y%m%d'),end_date=last.strftime('%Y%m%d'))
    if len(z)>=2000:raise ValueError('index_weight cap reached')
    save(z,path)
    if not z.empty:constituent_frames.append(z)
   except Exception as exc:print('WEIGHT_ERROR',index,month,str(exc)[:150],flush=True)
  print('INDEX_HISTORY',index,flush=True)
  for lag in range(3):
   month=(pd.Timestamp(end).to_period('M')-lag).strftime('%Y%m')
   first=pd.Timestamp(month+'01');last=min(first+pd.offsets.MonthEnd(0),pd.Timestamp(end))
   path=DEST/'components'/'index_weights'/f'{index}_{month}.parquet'
   try:
    z=pd.read_parquet(path) if path.exists() else api.query('index_weight',index_code=index,start_date=first.strftime('%Y%m%d'),end_date=last.strftime('%Y%m%d'))
    save(z,path)
    if not z.empty:
     if len(z)>=2000:raise ValueError('Latest index_weight cap')
     if pd.to_datetime(z.trade_date).max()>pd.Timestamp(end):raise ValueError('Future weight date')
     constituent_frames.append(z);break
   except Exception as exc:print('LATEST_WEIGHT_ERROR',index,month,str(exc)[:150],flush=True)
 if not constituent_frames:return
 weights=pd.concat(constituent_frames,ignore_index=True).drop_duplicates();save(weights,DEST/'components'/'index_weights.parquet')
 # Current top20 of each broad index, plus each historic snapshot's top3, are a bounded basic stock sample.
 chosen=set()
 for index,g in weights.groupby('index_code'):
  chosen.update(g[g.trade_date.eq(g.trade_date.max())].nlargest(20,'weight').con_code)
  for _,snapshot in g.groupby('trade_date'):chosen.update(snapshot.nlargest(3,'weight').con_code)
 pd.DataFrame({'ts_code':sorted(chosen)}).to_csv(DEST/'components'/'stock_sample.csv',index=False)
 def fetch_stock(code):
  for endpoint in ['daily','adj_factor','daily_basic']:
   path=DEST/'components'/'stocks'/f'{code}_{endpoint}.parquet'
   if path.exists():continue
   try:z=ranged(api,endpoint,code,pd.Timestamp('2010-01-01'),pd.Timestamp(end));save(z,path)
   except Exception as exc:print('STOCK_ERROR',code,endpoint,str(exc)[:150],flush=True)
  return code
 with ThreadPoolExecutor(max_workers=4) as pool:
  for i,code in enumerate(pool.map(fetch_stock,sorted(chosen))):
   if i%10==0:print('BASIC_STOCKS',i,len(chosen),flush=True)
 all_codes=sorted({p.name.split('_',1)[0] for p in (DEST/'components'/'stocks').glob('*.parquet')})
 pd.DataFrame([dict(ts_code=c,selection_role='latest20_or_historical3' if c in chosen else 'previous_basic_sample_also_available') for c in all_codes]).to_csv(DEST/'components'/'stock_sample.csv',index=False)
 print('EXTRAS_COMPLETE',len(all_codes),flush=True)

def dividends(api,meta,end):
 def fetch(code):
  path=DEST/'corporate_actions'/'per_etf'/f'{code}_{end}.parquet'
  try:
   z=pd.read_parquet(path) if path.exists() else api.query('fund_div',ts_code=code)
   if len(z)>=2000:raise ValueError('fund_div possible cap')
   if not z.empty and not z.ts_code.eq(code).all():raise ValueError('Wrong fund dividend response')
   if 'ann_date' in z:z=z[z.ann_date.astype(str).le(end)]
   save(z,path);return dict(code=code,rows=len(z),ok=True)
  except Exception as exc:return dict(code=code,rows=0,ok=False,error=str(exc)[:240])
 results=[]
 with ThreadPoolExecutor(max_workers=6) as pool:
  for result in pool.map(fetch,meta.ts_code):
   results.append(result)
   if len(results)%100==0:print('DIVIDEND_PROGRESS',len(results),len(meta),flush=True)
 frames=[pd.read_parquet(p) for p in (DEST/'corporate_actions'/'per_etf').glob(f'*_{end}.parquet')]
 z=pd.concat([f for f in frames if not f.empty],ignore_index=True).drop_duplicates() if any(not f.empty for f in frames) else pd.DataFrame()
 save(z,DEST/'dividends.parquet');pd.DataFrame(results).to_csv(DEST/'dividend_coverage.csv',index=False,encoding='utf-8-sig')
 print('DIVIDENDS_COMPLETE',len(results),len(z),flush=True)

def main():
 import sys;sys.stdout.reconfigure(encoding='utf-8')
 ap=argparse.ArgumentParser();ap.add_argument('--end',default='20261112');ap.add_argument('--catalog-only',action='store_true');ap.add_argument('--extras-only',action='store_true');ap.add_argument('--dividends-only',action='store_true');ap.add_argument('--workers',type=int,default=8);args=ap.parse_args()
 DEST.mkdir(exist_ok=True);api=Client();meta=catalog(api,args.end)
 if (DEST/'history_status.json').exists():
  previous=json.loads((DEST/'history_status.json').read_text())
  if pd.Timestamp(args.end)<pd.Timestamp(previous['latest_verified']):raise ValueError('Cannot overwrite this warehouse with an earlier cutoff; use etf_history_store.prices to filter dates.')
 if args.catalog_only:return
 if args.dividends_only:dividends(api,meta,args.end);return
 if args.extras_only:extras(api,meta,args.end);return
 history(api,meta,args.end,args.workers)

if __name__=='__main__':main()
