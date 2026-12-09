"""Bounded, resumable extra index weights, recent NAVs and dividend snapshots."""
from pathlib import Path
import sys,json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import pandas as pd
from download_etf_full_history import Client,DEST,save,paged,combine
OUT=ROOT/'data/market_supplement_20261115';END='20261113'

def main():
 OUT.mkdir(exist_ok=True);api=Client();catalog=pd.read_parquet(DEST/'catalog.parquet');codes=set(catalog.ts_code)
 results=[]
 def weights(job):
  index,first,last=job;path=OUT/'index_weights'/f'{index}_{first:%Y%m}.parquet'
  try:
   old=DEST/'components/index_weights'/f'{index}_{first:%Y%m}.parquet'
   reused=old.exists() and not path.exists()
   if path.exists():z=pd.read_parquet(path)
   elif reused:z=pd.read_parquet(old)
   else:z=api.query('index_weight',index_code=index,start_date=first.strftime('%Y%m%d'),end_date=last.strftime('%Y%m%d'))
   if len(z)>=2000:raise ValueError('Potential row cap; split request needed, not certified complete')
   if len(z):
    assert z.index_code.eq(index).all() and not z.duplicated(['index_code','con_code','trade_date']).any()
    assert pd.to_datetime(z.trade_date).between(first,last).all()
   if not path.exists():save(z,path)
   return dict(kind='index_weights',code=index,period=str(first.date()),rows=len(z),reused=reused,status='complete' if len(z) else 'empty')
  except Exception as exc:return dict(kind='index_weights',code=index,period=str(first.date()),status='error',error=str(exc)[:250])
 jobs=[]
 for period in pd.period_range('2010Q1','2026Q3',freq='Q'):
  last=period.end_time.normalize();first=last.replace(day=1)
  for index in ['000300.SH','000905.SH','000852.SH']:jobs.append((index,first,last))
 with ThreadPoolExecutor(max_workers=3) as pool:
  for r in pool.map(weights,jobs):
   results.append(r)
   if len(results)%15==0:print('QUARTERLY_WEIGHTS',len(results),len(jobs),flush=True)
 frames=[pd.read_parquet(p) for p in (OUT/'index_weights').glob('*.parquet')]
 nonempty=[f for f in frames if len(f)]
 if nonempty:save(combine(nonempty).drop_duplicates(),OUT/'index_weights.parquet')
 for day in ['20261112','20261113']:
  try:
   path=OUT/'recent_nav'/f'{day}.parquet';z=paged(api,'fund_nav',path,nav_date=day,market='E')
   if len(z):assert z.nav_date.eq(day).all()
   etf=z[z.ts_code.isin(codes)] if len(z) else z
   for code,g in etf.groupby('ts_code') if len(etf) else []:
    target=DEST/'nav'/f'{code}.parquet';old=pd.read_parquet(target) if target.exists() else pd.DataFrame()
    save(combine([old,g]).drop_duplicates(),target)
   results.append(dict(kind='recent_nav',period=day,rows=len(etf),status='complete' if len(etf) else 'empty'))
  except Exception as exc:results.append(dict(kind='recent_nav',period=day,status='error',error=str(exc)[:250]))
  for field in ['ann_date','ex_date','pay_date']:
   try:
    path=OUT/'recent_dividends'/f'{field}_{day}.parquet';z=paged(api,'fund_div',path,**{field:day})
    if len(z):assert field in z and z[field].eq(day).all()
    etf=z[z.ts_code.isin(codes)] if len(z) else z
    results.append(dict(kind='recent_dividends',field=field,period=day,rows=len(etf),status='complete' if len(etf) else 'empty'))
   except Exception as exc:results.append(dict(kind='recent_dividends',field=field,period=day,status='error',error=str(exc)[:250]))
  print('NAV_DIVIDENDS',day,flush=True)
 divframes=[pd.read_parquet(p) for p in (OUT/'recent_dividends').glob('*.parquet')]
 divframes=[f[f.ts_code.isin(codes)] for f in divframes if len(f)]
 if divframes:
  new=combine(divframes).drop_duplicates();save(new,OUT/'recent_etf_dividends.parquet')
  old=pd.read_parquet(DEST/'dividends.parquet');save(combine([old,new]).drop_duplicates(),DEST/'dividends.parquet')
 pd.DataFrame(results).to_csv(OUT/'request_results.csv',index=False)
 (OUT/'manifest.json').write_text(json.dumps(dict(downloaded_at=datetime.now().astimezone().isoformat(),end=END,quarterly_requests=len(jobs),results=results,notes=['Quarter-end month archived weights, not actual ETF fund holdings or immutable publication vintages.','Empty historical index response is recorded, never fabricated.','Recent dividend requests cover announcement/ex/pay dates Nov12/13 only; full historical dividend cache retained.','Raw NAV responses retained with announcement dates; merged NAV files preserve differing historical rows, not silently latest-only.']),ensure_ascii=False,indent=2),encoding='utf-8')
 print(pd.DataFrame(results).groupby(['kind','status']).size().to_string(),flush=True)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
