"""Public daily-price/limit-price and disclosed-seat research warehouse."""
from pathlib import Path
import sys,json,argparse,threading
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import project_paths
import pandas as pd
from download_etf_full_history import Client

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--end',default='20261112');ap.add_argument('--sessions',type=int,default=45);args=ap.parse_args()
    out=ROOT/'data/limitup_flow';out.mkdir(exist_ok=True);client=Client()
    cal=client.query('trade_cal',exchange='SSE',start_date=(pd.Timestamp(args.end)-pd.Timedelta(days=180)).strftime('%Y%m%d'),end_date=args.end)
    dates=sorted(cal.loc[cal.is_open.eq(1),'cal_date'].unique())[-args.sessions:]
    assert len(dates)==args.sessions and dates[-1]==args.end
    cal.to_parquet(out/'calendar.parquet',index=False)
    meta=[]
    for status in ['L','D','P']:
        path=out/f'stock_basic_{status}.parquet'
        z=pd.read_parquet(path) if path.exists() else client.query('stock_basic',list_status=status)
        assert len(z)<6000;z.to_parquet(path,index=False);z=z.copy();z['queried_status']=status;meta.append(z)
    pd.concat(meta,ignore_index=True).drop_duplicates('ts_code').to_parquet(out/'stock_metadata.parquet',index=False)
    cap={'daily':6000,'stk_limit':5800,'daily_basic':6000,'top_list':10000,'top_inst':10000}
    jobs=[(d,api) for d in dates for api in cap];stop=threading.Event()
    def worker(job):
        day,api=job;path=out/api/f'{day}.parquet';path.parent.mkdir(exist_ok=True)
        try:
            if path.exists():z=pd.read_parquet(path)
            else:
                if stop.is_set():return dict(date=day,api=api,status='not_requested_after_error')
                old=ROOT/'research/results/research_limitup_flow_results/raw'/f'{api}_{day}.parquet'
                z=pd.read_parquet(old) if old.exists() else client.query(api,trade_date=day)
                assert len(z)<cap[api],f'{api}: row cap, cannot mark complete'
                if api in ['daily','stk_limit','daily_basic']:assert len(z)>0,f'{api}: empty mandatory data'
                if len(z):
                    assert z.trade_date.eq(day).all(),f'{api}: wrong response date'
                    if api in ['daily','stk_limit','daily_basic']:assert not z.ts_code.duplicated().any()
                z.to_parquet(path,index=False)
            return dict(date=day,api=api,status='complete',rows=len(z))
        except Exception as exc:stop.set();return dict(date=day,api=api,status='error',error=str(exc))
    results=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,result in enumerate(pool.map(worker,jobs)):
            results.append(result)
            if i%30==0:print('DOWNLOAD',i+1,len(jobs),result['status'],flush=True)
    manifest=dict(start=dates[0],end=dates[-1],dates=dates,requested_sessions=args.sessions,complete=sum(r['status']=='complete' for r in results),requests=len(jobs),results=results,
        metadata_snapshot_note='Current stock_basic classification snapshot including listed/delisted/paused; not historical point-in-time industry labels. No past-market-wide backtest claim.')
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print('FINISHED',manifest['complete'],manifest['requests'],flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
