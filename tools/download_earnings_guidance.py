"""Resumable issuer guidance for historical six-sector constituent universe."""
import sys,json,threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import pandas as pd
from download_etf_full_history import Client

def main():
 out=ROOT/'data/earnings_guidance';out.mkdir(exist_ok=True)
 w=pd.read_parquet(ROOT/'research/results/research_etf_three_drivers_v2_results/index_weights.parquet');codes=sorted(w.con_code.unique())
 client=Client();stop=threading.Event()
 def worker(code):
  path=out/f'{code}.parquet'
  try:
   if path.exists():z=pd.read_parquet(path)
   else:
    if stop.is_set():return dict(code=code,status='not_requested_after_error')
    old=ROOT/'research/results/research_etf_earnings_surprise_results/raw'/f'{code}_forecast.parquet'
    z=pd.read_parquet(old) if old.exists() else client.query('forecast',ts_code=code,start_date='20190101',end_date='20261102')
    assert len(z)<3500,'Response cap; not complete'
    if len(z):
     assert z.ts_code.eq(code).all();assert pd.to_datetime(z.ann_date).between(pd.Timestamp('20190101'),pd.Timestamp('20261102')).all()
    z.to_parquet(path,index=False)
   return dict(code=code,status='complete',rows=len(z))
  except Exception as e:stop.set();return dict(code=code,status='error',error=str(e))
 result=[]
 with ThreadPoolExecutor(max_workers=3) as pool:
  for i,row in enumerate(pool.map(worker,codes)):
   result.append(row)
   if i%30==0:print('GUIDANCE',i+1,len(codes),row['status'],flush=True)
 summary=dict(start='20190101',end='20261102',stocks_requested=len(codes),stocks_complete=sum(r['status']=='complete' for r in result),rows=sum(r.get('rows',0) for r in result),details=result,scope='Historical six-sector constituents, not all A shares; empty issuer guidance does not imply no earnings event. Broker consensus availability is a separate data constraint.')
 (out/'manifest.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
 print('COMPLETE',summary['stocks_complete'],'ROWS',summary['rows'],flush=True)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
