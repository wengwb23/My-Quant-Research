"""Bounded stratified ordinary-interface access pilot, resumable and explicit scope."""
from pathlib import Path
import sys,json
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));import project_paths
import pandas as pd
from download_etf_full_history import Client
from research_A_industry_participation import MAP

def main():
 out=ROOT/'data/fullmarket_financial_evidence_20261118';out.mkdir(exist_ok=True);old=pd.read_parquet(ROOT/'data/constituent_financial_history_2010_20261113/financial_indicators.parquet');mem=pd.read_parquet(ROOT/'data/industry/membership_history.parquet');start=pd.to_datetime(mem.in_date);end=pd.to_datetime(mem.out_date);mem=mem[start.lt('2020-01-02')&(end.isna()|end.gt('2020-01-02'))&mem.l1_code.isin(MAP.values())];mem=mem[~mem.ts_code.isin(old.ts_code)].drop_duplicates('ts_code').sort_values(['l1_code','in_date','ts_code']);mem['rank']=mem.groupby('l1_code').cumcount();target=mem.sort_values(['rank','l1_code']).head(40);target.to_csv(out/'pilot_target.csv',index=False);client=Client()
 def fetch(code):
  p=out/'pilot_per_code'/f'{code}.parquet';p.parent.mkdir(exist_ok=True)
  try:
   z=pd.read_parquet(p) if p.exists() else client.query('fina_indicator',ts_code=code,start_date='20190101',end_date='20261118',fields='ts_code,ann_date,end_date,dt_netprofit_yoy,tr_yoy')
   assert len(z)<100,'response cap not proved complete'
   if len(z):assert z.ts_code.eq(code).all()
   z.to_parquet(p,index=False);return dict(code=code,status='ok',rows=len(z))
  except Exception as e:return dict(code=code,status='error',error=str(e)[:200])
 with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(fetch,target.ts_code))
 (out/'pilot_manifest.json').write_text(json.dumps(dict(scope='40stock stratified access pilot, NOT fullmarket coverage; historical2020members, sorted old listing, selection biased; not ready for sector validation',results=results),ensure_ascii=False,indent=2),encoding='utf-8');print('PILOT',len(results),'OK',sum(x['status']=='ok' for x in results),'ROWS',sum(x.get('rows',0) for x in results),'ERRORS',sum(x['status']=='error' for x in results))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
