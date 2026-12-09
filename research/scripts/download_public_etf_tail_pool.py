"""Resumable broad domestic-equity ETF minute snapshot, with a network-error circuit breaker."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import threading,time,json
import numpy as np
import pandas as pd
import akshare as ak
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_etf_tail_trading_results';DATA=ROOT/'data/etf_tail_minutes/20261119'

def main():
    DATA.mkdir(parents=True,exist_ok=True);source=ROOT/'research/results/research_etf_short_shocks_results';old=pd.read_parquet(ROOT/'data/etf_full_history_2010/catalog.parquet');new=pd.concat([pd.read_parquet(source/'inputs'/f'fund_basic_{s}.parquet').dropna(axis=1,how='all') for s in ['L','D']],ignore_index=True);new=new[new.name.fillna('').str.contains('ETF',case=False)&~new.name.fillna('').str.contains('联接')];cat=pd.concat([new,old.dropna(axis=1,how='all')],ignore_index=True).drop_duplicates('ts_code');screen=pd.read_csv(source/'catalog_audit.csv').rename(columns={'status':'screen_status'});cat=cat.merge(screen[['code','screen_status']],left_on='ts_code',right_on='code');listing=pd.to_datetime(cat.list_date,errors='coerce');ending=pd.to_datetime(cat.delist_date,errors='coerce');eligible=cat.screen_status.isin(['effective','insufficient_eligible_history','no_historical_file'])&listing.le('2026-11-19')&(ending.isna()|ending.ge('2026-01-01'));cat['minute_request_eligible']=eligible;cat.to_csv(OUT/'minute_universe_audit.csv',index=False);universe=cat[eligible].copy();universe.to_parquet(DATA/'universe.parquet',index=False)
    # On resumption start with past-liquidity textgroup representatives, then the rest;
    # all qualified codes remain requested, and recent IPOs are never used as mature controls.
    prior=pd.read_parquet(ROOT/'research/results/research_weekly_asset_trading_coordinates_results/all_product_weekly.parquet')[['signal','code','liquidity','key']].sort_values('signal').drop_duplicates('code',keep='last')
    universe=universe.merge(prior[['code','liquidity','key']],on='code',how='left');universe['priority_representative']=~universe.sort_values('liquidity',ascending=False).duplicated('key');universe=universe.sort_values(['priority_representative','liquidity'],ascending=[False,False],na_position='last')
    lock=threading.Lock();circuit=threading.Event();state=dict(last=0.,network_failures=0);results=[]
    def fetch(code,freq):
        path=DATA/f'{code}_{freq}min.parquet'
        if path.exists():
            d=pd.read_parquet(path);return dict(code=code,freq=freq,status='cached',rows=len(d),first=str(d.trade_time.min()),last=str(d.trade_time.max()))
        if circuit.is_set():return dict(code=code,freq=freq,status='skipped_after_network_errors')
        with lock:
            delay=max(0,.3-(time.monotonic()-state['last']))
            if delay:time.sleep(delay)
            state['last']=time.monotonic()
        if circuit.is_set():return dict(code=code,freq=freq,status='skipped_after_network_errors')
        try:
            d=ak.fund_etf_hist_min_em(symbol=code.split('.')[0],period=freq,adjust='',start_date='2026-01-01 09:00:00',end_date='2026-11-19 16:00:00')
            if d.empty:raise ValueError('empty returned requested window')
            d=d.rename(columns={'时间':'trade_time','开盘':'open','收盘':'close','最高':'high','最低':'low','成交量':'vol','成交额':'amount'});d['trade_time']=pd.to_datetime(d.trade_time);d['ts_code']=code;d=d[['ts_code','trade_time','open','high','low','close','vol','amount']]
            if d.trade_time.duplicated().any() or not d.trade_time.between('2026-01-01 09:00:00','2026-11-19 16:00:00').all():raise ValueError('duplicate or out-of-range timestamps')
            for col in ['open','high','low','close','vol','amount']:d[col]=pd.to_numeric(d[col],errors='coerce')
            if d[['vol','amount']].lt(0).any().any():raise ValueError('negative volume or amount')
            d=d.sort_values('trade_time');tmp=path.with_suffix('.tmp');d.to_parquet(tmp,index=False);tmp.replace(path)
            with lock:state['network_failures']=0
            return dict(code=code,freq=freq,status='downloaded',rows=len(d),first=str(d.trade_time.min()),last=str(d.trade_time.max()))
        except Exception as exc:
            kind=type(exc).__name__;msg=str(exc)[:180]
            if any(x in kind for x in ['Connection','Proxy','Timeout','HTTP']):
                with lock:
                    state['network_failures']+=1
                    if state['network_failures']>=6:circuit.set()
            return dict(code=code,freq=freq,status='unavailable',error=msg,error_type=kind)
    jobs=[(row.ts_code,freq) for row in universe.itertuples() for freq in ['1','5']];print('UNIVERSE',len(universe),'REQUESTS',len(jobs),flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending=[pool.submit(fetch,*job) for job in jobs]
        for future in as_completed(pending):
            result=future.result();results.append(result)
            if len(results)%100==0:
                pd.DataFrame(results).to_csv(DATA/'download_progress.csv',index=False);print('PROGRESS',len(results),len(jobs),'OK',sum(x['status'] in ['cached','downloaded'] for x in results),'CIRCUIT',circuit.is_set(),flush=True)
    r=pd.DataFrame(results);r.to_csv(DATA/'download_audit.csv',index=False);r.to_csv(OUT/'public_pool_download_audit.csv',index=False);summary=dict(catalog=len(cat),eligible_ETFs=len(universe),requested=len(jobs),status_counts=r.status.value_counts().to_dict(),successful_ETFs=r.loc[r.status.isin(['cached','downloaded']),'code'].nunique(),circuit_open=circuit.is_set(),source='AkShare officiallibrary fund_etf_hist_min_em / Eastmoney public feed; requestedJan2026 but effective earliestdate audited, not guaranteed full year',snapshot='2026-11-19')
    (DATA/'summary.json').write_text(json.dumps(summary,indent=2));(OUT/'download_summary.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
