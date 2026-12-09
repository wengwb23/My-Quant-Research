"""Resume a balanced historical-industry financial evidence expansion."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import sys,json,hashlib,threading
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));import project_paths
import pandas as pd
from download_etf_full_history import Client,save,combine
from research_A_industry_participation import MAP
OUT=ROOT/'data/fullmarket_financial_evidence_20261118'

def main():
 OUT.mkdir(exist_ok=True);base=pd.read_parquet(ROOT/'data/constituent_financial_history_2010_20261113/financial_indicators.parquet');known=set(base.ts_code)
 for p in [*(OUT/'pilot_per_code').glob('*.parquet'),*(OUT/'expanded_per_code').glob('*.parquet')]:
  if len(pd.read_parquet(p)):known.add(p.stem)
 mem=pd.read_parquet(ROOT/'data/industry/membership_history.parquet');a=pd.to_datetime(mem.in_date);b=pd.to_datetime(mem.out_date);mem=mem[a.lt('2026-11-18')&(b.isna()|b.ge('2020-01-01'))&mem.l1_code.isin(MAP.values())].copy();mem['hash']=mem.ts_code.map(lambda c:hashlib.sha256(('E-expansion-v1'+c).encode()).hexdigest());mem=mem.sort_values(['hash','l1_code']).drop_duplicates('ts_code');groups={k:g for k,g in mem.groupby('l1_code')};targets=[]
 counts={k:int(g.ts_code.isin(known).sum()) for k,g in groups.items()};queues={k:list(g[~g.ts_code.isin(known)].ts_code) for k,g in groups.items()}
 # Minimize imbalance in nominal historical member coverage, without return information.
 while len(targets)<800 and any(queues.values()):
  key=min((k for k in groups if queues[k]),key=lambda k:counts[k]/len(groups[k]));code=queues[key].pop(0);targets.append(dict(code=code,l1=key));counts[key]+=1
 pd.DataFrame(targets).to_csv(OUT/'expansion_targets.csv',index=False);client=Client();stop=threading.Event();results=[]
 def fetch(code,start,end):
  path=OUT/'requests'/f'{code}_{start:%Y%m%d}_{end:%Y%m%d}.parquet'
  if path.exists():return pd.read_parquet(path)
  if stop.is_set():raise RuntimeError('Stopped after permission/quota error')
  z=client.query('fina_indicator',ts_code=code,start_date=start.strftime('%Y%m%d'),end_date=end.strftime('%Y%m%d'))
  if len(z)>=100:
   if start==end:raise ValueError('single-date cap')
   mid=start+pd.Timedelta(days=(end-start).days//2);z=combine([fetch(code,start,mid),fetch(code,mid+pd.Timedelta(days=1),end)])
  if len(z):
   assert z.ts_code.eq(code).all();assert pd.to_datetime(z.end_date).between(start,end).all()
  save(z,path);return z
 def worker(code):
  path=OUT/'expanded_per_code'/f'{code}.parquet'
  try:
   z=pd.read_parquet(path) if path.exists() else fetch(code,pd.Timestamp('2019-01-01'),pd.Timestamp('2026-11-18'));save(z,path);return dict(code=code,status='ok',rows=len(z))
  except Exception as e:
   msg=str(e)[:240]
   if any(t in msg for t in ['权限','积分','每天','每日','每小时','次/天']):stop.set()
   return dict(code=code,status='error',error=msg)
 def checkpoint():
  (OUT/'expansion_manifest.json').write_text(json.dumps(dict(target=len(targets),processed=len(results),ok=sum(r['status']=='ok' for r in results),rows=sum(r.get('rows',0) for r in results),stopped=stop.is_set(),selection='historical2020-2026mappedindustry union; balance nominal industry coverage; seededhash order; no returns used. Not random fullmarket sample.',results=results),ensure_ascii=False,indent=2),encoding='utf-8')
 with ThreadPoolExecutor(max_workers=3) as pool:
  futures=[pool.submit(worker,r['code']) for r in targets]
  for f in as_completed(futures):
   results.append(f.result())
   if len(results)%25==0:checkpoint();print('EXPAND',len(results),'/',len(targets),'rows',sum(r.get('rows',0) for r in results),'errors',sum(r['status']=='error' for r in results),flush=True)
 checkpoint()

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
