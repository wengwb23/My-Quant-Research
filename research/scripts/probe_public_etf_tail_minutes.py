"""Small public-data feasibility probe; never generalize two ETF examples to market."""
from pathlib import Path
import pandas as pd
import akshare as ak
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_etf_tail_trading_results'

def main():
    (OUT/'inputs').mkdir(parents=True,exist_ok=True);audit=[]
    for code,period in [('510300.SH','1'),('159919.SZ','1'),('510300.SH','5')]:
        name=f'public_{code}_{period}min'
        try:
            d=ak.fund_etf_hist_min_em(symbol=code.split('.')[0],period=period,adjust='',start_date='2026-10-01 09:00:00',end_date='2026-11-19 16:00:00')
            if d.empty:raise ValueError('no data in requested dates')
            d=d.rename(columns={'时间':'trade_time','开盘':'open','收盘':'close','最高':'high','最低':'low','成交量':'vol','成交额':'amount'});d['trade_time']=pd.to_datetime(d.trade_time);d['ts_code']=code
            if d.trade_time.duplicated().any() or not d.trade_time.between('2026-10-01 09:00:00','2026-11-19 16:00:00').all():raise ValueError('invalid date coverage')
            d.to_parquet(OUT/'inputs'/f'{name}.parquet',index=False);audit.append(dict(case=name,status='probe_only_verified',rows=len(d),first=str(d.trade_time.min()),last=str(d.trade_time.max())));print(name,len(d),flush=True)
        except Exception as exc:audit.append(dict(case=name,status='unavailable',error=str(exc)[:250]));print(name,'unavailable',flush=True)
    pd.DataFrame(audit).to_csv(OUT/'public_minute_access_audit.csv',index=False)

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
