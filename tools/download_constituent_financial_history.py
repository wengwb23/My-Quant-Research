"""Resume2010+ financial indicators across fixed historical constituent universe."""
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor,as_completed
import sys,json,threading,argparse
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import pandas as pd
from download_etf_full_history import Client,save,combine
OUT=ROOT/'data/constituent_financial_history_2010_20261113'

def main():
 global OUT
 parser=argparse.ArgumentParser();parser.add_argument('--kind',choices=['financial','guidance'],default='financial');args=parser.parse_args()
 endpoint='fina_indicator' if args.kind=='financial' else 'forecast';cap=100 if args.kind=='financial' else 3500;datefield='end_date' if args.kind=='financial' else 'ann_date'
 if args.kind=='guidance':OUT=ROOT/'data/constituent_guidance_history_2010_20261113'
 OUT.mkdir(exist_ok=True);client=Client();stop=threading.Event()
 w=pd.read_parquet(ROOT/'research/results/research_etf_three_drivers_v2_results/index_weights.parquet')
 members=pd.read_parquet(ROOT/'data/industry/membership_history.parquet');banks=set(members[members.l1_code.eq('801780.SI')].ts_code)
 constituents=set(w.con_code);codes=sorted(constituents|banks);results=[]
 pd.DataFrame([dict(code=c,historical_six_index_member=c in constituents,historical_bank=c in banks) for c in codes]).to_csv(OUT/'universe.csv',index=False)
 def fetch(code,a,b):
  path=OUT/'requests'/f'{code}_{a:%Y%m%d}_{b:%Y%m%d}.parquet'
  if path.exists():return pd.read_parquet(path)
  if stop.is_set():raise RuntimeError('Stopped after endpoint permission/quota error')
  z=client.query(endpoint,ts_code=code,start_date=a.strftime('%Y%m%d'),end_date=b.strftime('%Y%m%d'))
  if len(z)>=cap:
   if a==b:raise ValueError('Single date at response cap')
   mid=a+pd.Timedelta(days=(b-a).days//2)
   z=combine([fetch(code,a,mid),fetch(code,mid+pd.Timedelta(days=1),b)]).drop_duplicates()
  if len(z):
   assert z.ts_code.eq(code).all(),'wrong code'
   assert pd.to_datetime(z[datefield]).between(a,b).all(),'wrong response date range'
  save(z,path);return z
 def worker(code):
  path=OUT/'per_code'/f'{code}.parquet';bank=ROOT/f'data/bank_financial_history_20261115/per_code/{code}.parquet'
  reusebank=args.kind=='financial' and bank.exists()
  if stop.is_set() and not path.exists() and not reusebank:return dict(code=code,status='not_requested_after_limit')
  try:
   reused='own' if path.exists() else 'bank' if reusebank else 'downloaded'
   z=pd.read_parquet(path) if path.exists() else pd.read_parquet(bank) if reusebank else fetch(code,pd.Timestamp('20100101'),pd.Timestamp('20261113'))
   if len(z):
    assert z.ts_code.eq(code).all();assert pd.to_datetime(z[datefield]).between('2010-01-01','2026-11-13').all()
   if not path.exists():save(z,path)
   unique=z.drop_duplicates();ann=pd.to_datetime(unique.ann_date,errors='coerce') if len(unique) else pd.Series(dtype='datetime64[ns]')
   return dict(code=code,status='complete' if len(z) else 'empty',source=reused,raw_rows=len(z),unique_rows=len(unique),unknown_ann=int(ann.isna().sum()),future_ann=int(ann.gt('2026-11-13').sum()))
  except Exception as exc:
   msg=type(exc).__name__+': '+str(exc)[:220]
   if any(t in msg for t in ['权限','积分','每天','每日','每小时','次/天','次/小时']):stop.set()
   return dict(code=code,status='error',error=msg)
 def checkpoint(finished=False):
  pd.DataFrame(results).to_csv(OUT/'coverage.csv',index=False)
  summary=dict(updated_at=datetime.now().astimezone().isoformat(),finished=finished,source='Tushare '+endpoint,requested_start='20100101',requested_end='20261113',query_date_field=datefield,universe=len(codes),historical_constituents=len(constituents),historical_bank_stocks=len(banks),processed=len(results),nonempty_complete=sum(r['status']=='complete' for r in results),empty=sum(r['status']=='empty' for r in results),errors=sum(r['status']=='error' for r in results),raw_rows=sum(r.get('raw_rows',0) for r in results),unique_rows=sum(r.get('unique_rows',0) for r in results),stopped_on_quota=stop.is_set(),results=results,
   limitations=['Universe is existing historical six benchmark constituents plus bank archive, not allAshare stocks.','fina_indicator filters fiscal report periods; forecast filters announcement dates. ann_date governs research availability.','Archived corrections are preserved; not certified original published vintages.','Duplicate removal is full-row only; conflicting same-stock/period versions retained.'])
  (OUT/'manifest.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8');return summary
 checkpoint();print('FINANCIAL_TARGET',len(codes),flush=True)
 with ThreadPoolExecutor(max_workers=3) as pool:
  futures=[pool.submit(worker,c) for c in codes]
  for f in as_completed(futures):
   results.append(f.result())
   if len(results)%20==0:
    s=checkpoint();print('FINANCIAL_PROGRESS',s['processed'],s['universe'],'rows',s['unique_rows'],'errors',s['errors'],flush=True)
 frames=[pd.read_parquet(OUT/'per_code'/f'{c}.parquet') for c in codes if (OUT/'per_code'/f'{c}.parquet').exists()]
 if any(len(f) for f in frames):
  z=combine(frames).drop_duplicates();save(z,OUT/('financial_indicators.parquet' if args.kind=='financial' else 'issuer_guidance.parquet'))
  ann=pd.to_datetime(z.ann_date,errors='coerce');save(z[ann.notna()&ann.le('2026-11-13')],OUT/'announced_by_20261113.parquet')
 s=checkpoint(True);print('FINANCIAL_FINAL',s['processed'],s['nonempty_complete'],'unique_rows',s['unique_rows'],'errors',s['errors'],flush=True)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
