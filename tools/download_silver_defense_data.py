"""Download listed silver LOF prices/adjustments/NAV without altering ETF catalogue."""
from pathlib import Path
import sys,json
import pandas as pd
from download_etf_full_history import Client

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'data/silver_defense_20261113'

def main():
    OUT.mkdir(exist_ok=True);api=Client();audit=[]
    for endpoint in ['fund_basic','fund_daily','fund_adj','fund_nav','fund_div']:
        destination=OUT/f'{endpoint}.parquet'
        if destination.exists():audit.append(dict(endpoint=endpoint,status='reused',rows=len(pd.read_parquet(destination))));continue
        if endpoint=='fund_basic':
            z=api.query(endpoint,ts_code='161226.SZ',market='E');z=z[z.ts_code.eq('161226.SZ')]
        elif endpoint=='fund_div':z=api.query(endpoint,ts_code='161226.SZ')
        else:
            parts=[]
            for start,end in [('20100101','20141231'),('20150101','20191231'),('20200101','20241231'),('20250101','20261113')]:
                cache=OUT/f'{endpoint}_{start}_{end}.parquet'
                if cache.exists():q=pd.read_parquet(cache)
                else:
                    q=api.query(endpoint,ts_code='161226.SZ',start_date=start,end_date=end)
                    if len(q)>=5000:raise ValueError(('potential truncation',endpoint,start,end,len(q)))
                    if len(q):assert q.ts_code.eq('161226.SZ').all()
                    q.to_parquet(cache,index=False)
                parts.append(q)
            z=pd.concat([q for q in parts if len(q)],ignore_index=True) if any(len(q) for q in parts) else pd.DataFrame()
        if len(z):
            assert z.ts_code.eq('161226.SZ').all()
            if endpoint in ['fund_daily','fund_adj']:
                assert not z.trade_date.duplicated().any();assert z.trade_date.le('20261113').all();z['date']=pd.to_datetime(z.trade_date);z=z.sort_values('date')
            if endpoint=='fund_nav':
                z['date']=pd.to_datetime(z.nav_date);z['ann_date']=pd.to_datetime(z.ann_date);z=z[z.date.le('2026-11-13')].sort_values(['date','ann_date'])
            z.to_parquet(destination,index=False)
        else:z.to_parquet(destination,index=False)
        audit.append(dict(endpoint=endpoint,status='downloaded' if len(z) else 'empty',rows=len(z)));print('SILVER_DATA',endpoint,len(z),flush=True)
    (OUT/'manifest.json').write_text(json.dumps(dict(code='161226.SZ',source='Tushare',cutoff='2026-11-13 frozen research comparison',classification='silver futures LOF, not silver spot ETF',audit=audit),ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
