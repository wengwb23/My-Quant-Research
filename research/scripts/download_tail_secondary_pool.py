"""Broad5minute Sina ETF snapshot with prior-liquidity ordering and circuit breaker."""
from pathlib import Path
import sys,json,time,threading
from concurrent.futures import ThreadPoolExecutor,as_completed
import pandas as pd
import requests
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(Path(__file__).parent))
from probe_tail_secondary_source import fetch
OUT=ROOT/'research/results/research_etf_tail_followup_results';DATA=ROOT/'data/etf_tail_minutes/sina_20261119'

def main():
    OUT.mkdir(exist_ok=True);DATA.mkdir(parents=True,exist_ok=True);u=pd.read_parquet(ROOT/'data/etf_tail_minutes/20261119/universe.parquet');prior=pd.read_parquet(ROOT/'research/results/research_weekly_asset_trading_coordinates_results/all_product_weekly.parquet')[['signal','code','liquidity','key']].sort_values('signal').drop_duplicates('code',keep='last');u=u.merge(prior[['code','liquidity','key']],on='code',how='left');u['key']=u.key.fillna('unknown:'+u.code);ordered=u.sort_values('liquidity',ascending=False);u['representative_priority']=~ordered.duplicated('key');u=u.sort_values(['representative_priority','liquidity'],ascending=[False,False],na_position='last');u.to_csv(OUT/'secondary_universe.csv',index=False)
    state=dict(last=0.,failures=0);lock=threading.Lock();stop=threading.Event();local=threading.local();records=[]
    def work(code):
        path=DATA/f'{code}_5min.parquet'
        if path.exists():
            d=pd.read_parquet(path);return dict(code=code,status='cached',rows=len(d),first=str(d.trade_time.min()),last=str(d.trade_time.max()))
        if stop.is_set():return dict(code=code,status='not_requested_after_service_errors')
        with lock:
            delay=max(0,.4-(time.monotonic()-state['last']))
            if delay:time.sleep(delay)
            state['last']=time.monotonic()
        if stop.is_set():return dict(code=code,status='not_requested_after_service_errors')
        if not hasattr(local,'session'):local.session=requests.Session()
        try:
            symbol=('sh' if code.endswith('.SH') else 'sz')+code.split('.')[0];d=fetch(symbol,'5',local.session);d=d[d.trade_time.between('2026-01-01','2026-11-19 16:00:00')]
            if d.empty:raise ValueError('no data within requested year')
            tmp=path.with_suffix('.tmp');d.to_parquet(tmp,index=False);tmp.replace(path)
            with lock:state['failures']=0
            return dict(code=code,status='downloaded',rows=len(d),first=str(d.trade_time.min()),last=str(d.trade_time.max()))
        except Exception as exc:
            kind=type(exc).__name__
            if any(word in kind for word in ['Connection','Proxy','Timeout','HTTP','JSONDecode']):
                with lock:
                    state['failures']+=1
                    if state['failures']>=6:stop.set()
            return dict(code=code,status='unavailable',error_type=kind,error=str(exc)[:200])
    print('ETF_REQUESTS',len(u),flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(work,c) for c in u.code]
        for future in as_completed(futures):
            records.append(future.result())
            if len(records)%100==0:
                pd.DataFrame(records).to_csv(OUT/'secondary_download_progress.csv',index=False);print('PROGRESS',len(records),len(u),'OK',sum(x['status'] in ['downloaded','cached'] for x in records),'CIRCUIT',stop.is_set(),flush=True)
    a=pd.DataFrame(records);a.to_csv(OUT/'secondary_download_audit.csv',index=False);summary=dict(planned_ETF=len(u),source='sina_public',freq='5min',snapshot='2026-11-19',actual_success_ETF=a.loc[a.status.isin(['cached','downloaded']),'code'].nunique(),status_counts=a.status.value_counts().to_dict(),circuit_open=stop.is_set(),amount_availability='Check actual returned amount field per file; never estimate missing values')
    (OUT/'download_summary.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
