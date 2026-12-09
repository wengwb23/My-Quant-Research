"""Archive historical bank financial ratios; no reinterpretation as original vintages."""
from pathlib import Path
import sys,json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import pandas as pd
from download_etf_full_history import Client,save,combine
OUT=ROOT/'data/bank_financial_history_20261115'

def main():
 OUT.mkdir(exist_ok=True);api=Client();members=pd.read_parquet(ROOT/'data/industry/membership_history.parquet')
 codes=sorted(members[members.l1_code.eq('801780.SI')].ts_code.unique());results=[]
 def fetch(code,a,b):
  path=OUT/'requests'/f'{code}_{a:%Y%m%d}_{b:%Y%m%d}.parquet'
  if path.exists():return pd.read_parquet(path)
  z=api.query('fina_indicator',ts_code=code,start_date=a.strftime('%Y%m%d'),end_date=b.strftime('%Y%m%d'))
  # Endpoint dates select REPORT PERIODS, not announcement dates (official doc79).
  if len(z)>=100:
   if a==b:raise ValueError('One-day response reaches100; not marked complete')
   mid=a+pd.Timedelta(days=(b-a).days//2)
   z=combine([fetch(code,a,mid),fetch(code,mid+pd.Timedelta(days=1),b)]).drop_duplicates()
  if len(z):
   assert z.ts_code.eq(code).all(), 'wrong stock code'
   assert pd.to_datetime(z.end_date).between(a,b).all(), 'report period outside request'
  save(z,path);return z
 def worker(code):
  try:
   z=fetch(code,pd.Timestamp('2010-01-01'),pd.Timestamp('2026-11-13'))
   if len(z):assert pd.to_datetime(z.end_date).between(pd.Timestamp('20100101'),pd.Timestamp('20261113')).all(), 'cached report period outside request'
   save(z,OUT/'per_code'/f'{code}.parquet')
   dates=pd.to_datetime(z.ann_date,errors='coerce') if len(z) else pd.Series(dtype='datetime64[ns]')
   return dict(code=code,status='complete' if len(z) else 'empty',rows=len(z),first_ann=str(dates.min().date()) if len(z) else None,last_ann=str(dates.max().date()) if len(z) else None,unknown_ann=int(dates.isna().sum()),ann_after_cutoff=int(dates.gt('2026-11-13').sum()))
  except Exception as exc:return dict(code=code,status='error',error=type(exc).__name__+': '+str(exc)[:250])
 with ThreadPoolExecutor(max_workers=3) as pool:
  for r in pool.map(worker,codes):
   results.append(r)
   if len(results)%10==0:print('BANK_FINANCIALS',len(results),len(codes),flush=True)
 frames=[pd.read_parquet(p) for p in (OUT/'per_code').glob('*.parquet')]
 if any(len(f) for f in frames):save(combine(frames).drop_duplicates(),OUT/'financial_indicators.parquet')
 pd.DataFrame(results).to_csv(OUT/'coverage.csv',index=False)
 (OUT/'manifest.json').write_text(json.dumps(dict(downloaded_at=datetime.now().astimezone().isoformat(),source='Tushare fina_indicator',selection='All stocks ever assigned bank L1 in existing archived membership, not selected by return; membership archive itself may revise.',requested_period_start='20100101',requested_period_end='20261113',stocks=len(codes),results=results,limit='start/end query filters fiscal REPORT PERIODS. Announcement dates retained, unknown/future announcement rows unavailable to asof research. Archive is not immutable original history; default fields may omit specialized banking indicators.'),ensure_ascii=False,indent=2),encoding='utf-8')
 print('BANK_COMPLETE',len(results),'ROWS',sum(r.get('rows',0) for r in results),flush=True)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
