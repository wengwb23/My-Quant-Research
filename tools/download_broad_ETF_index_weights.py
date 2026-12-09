"""Resumable historical index weight expansion across all uniquely matched mapped ETF themes."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime
import sys,json,threading,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from download_etf_full_history import Client,save
OUT=ROOT/'data/etf_index_reference_20261120'
WEIGHTS=OUT/'historical_weights'


def main():
    WEIGHTS.mkdir(exist_ok=True);requests_dir=OUT/'weight_requests';requests_dir.mkdir(exist_ok=True)
    source=pd.read_parquet(ROOT/'research/results/research_weak_industry_participation_results/broad_ETF_proxy_panel.parquet')
    keys=set(source.loc[source.finite_features&source.breadth20.notna(),'key'])
    mapping=pd.read_csv(OUT/'ETF_index_exact_name_mapping.csv')
    eligible=mapping[mapping.key.isin(keys)&mapping.status.eq('unique_exact_match')].copy()
    eligible.to_csv(OUT/'weight_download_universe.csv',index=False,encoding='utf-8-sig')
    codes=sorted(eligible.index_codes.unique());api=Client();rate_lock=threading.Lock();last=[0.];stop=threading.Event()
    start=pd.Timestamp('2019-01-01');end=pd.Timestamp('2026-11-13')
    def fetch(code,a,b):
        path=requests_dir/f'{code}_{a:%Y%m%d}_{b:%Y%m%d}.parquet'
        if path.exists():z=pd.read_parquet(path)
        else:
            if stop.is_set():raise RuntimeError('Stopped after endpoint permission failure')
            with rate_lock:
                delay=max(0,.65-(time.monotonic()-last[0]))
                if delay:time.sleep(delay)
                last[0]=time.monotonic()
            z=api.query('index_weight',index_code=code,start_date=a.strftime('%Y%m%d'),end_date=b.strftime('%Y%m%d'))
            save(z,path)
        if z.empty:return pd.DataFrame(columns=['index_code','con_code','trade_date','weight'])
        if not {'index_code','con_code','trade_date','weight'}.issubset(z):raise ValueError('Missing weight fields')
        if not z.index_code.eq(code).all():raise ValueError('Wrong index code response')
        dates=pd.to_datetime(z.trade_date)
        if not dates.between(a,b).all():raise ValueError('Wrong response date range')
        # This run observed a 7000-row server cap; split below it, preserve raw requests.
        if len(z)>=4000:
            if a.to_period('M')==b.to_period('M'):raise ValueError('Possible row cap inside one month; manual pagination required')
            mid=(a+pd.Timedelta(days=(b-a).days//2)).normalize()
            parts=[fetch(code,a,mid),fetch(code,mid+pd.Timedelta(days=1),b)]
            parts=[p for p in parts if not p.empty]
            return pd.concat(parts,ignore_index=True) if parts else pd.DataFrame(columns=['index_code','con_code','trade_date','weight'])
        return z
    def worker(code):
        final=WEIGHTS/f'{code}.parquet'
        try:
            z=pd.read_parquet(final) if final.exists() else fetch(code,start,end)
            if z.empty:return dict(index=code,status='empty_history',rows=0)
            months=set(pd.to_datetime(z.trade_date).dt.to_period('M'))
            expected=set(pd.period_range(min(months),max(months),freq='M'))
            gaps=sorted(expected-months);recovered=[]
            for month in gaps:
                q=fetch(code,month.start_time.normalize(),month.end_time.normalize())
                if not q.empty:recovered.append(q)
            if recovered:z=pd.concat([z]+recovered,ignore_index=True)
            if z.duplicated(['index_code','con_code','trade_date']).any():raise ValueError('Duplicate stock/snapshot keys')
            if not np.isfinite(z.weight).all() or z.weight.le(0).any():raise ValueError('Invalid weights')
            sums=z.groupby('trade_date').weight.sum();bad=sums.lt(98)|sums.gt(102)
            # Preserve raw anomalies for audit, do not silently normalize incomplete snapshots.
            save(z,final)
            return dict(index=code,status='available_with_bad_snapshots' if bad.any() else 'available',rows=len(z),stocks=z.con_code.nunique(),
                snapshots=len(sums),bad_weight_sum_snapshots=int(bad.sum()),first=z.trade_date.min(),last=z.trade_date.max())
        except Exception as e:
            msg=str(e)
            if '权限' in msg or '积分' in msg:stop.set()
            return dict(index=code,status='error',error=msg[:240])
    audit=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(worker,c):c for c in codes}
        for i,f in enumerate(as_completed(futures),1):
            result=f.result();audit.append(result)
            pd.DataFrame(audit).to_csv(OUT/'weight_download_coverage.csv',index=False,encoding='utf-8-sig')
            print('WEIGHT',i,'/',len(codes),result['index'],result['status'],result.get('rows',0),flush=True)
    combined=[]
    for r in audit:
        if r['status'].startswith('available'):combined.append(pd.read_parquet(WEIGHTS/f"{r['index']}.parquet"))
    if combined:
        z=pd.concat(combined,ignore_index=True);save(z,OUT/'historical_index_weights.parquet')
    else:z=pd.DataFrame()
    manifest=dict(retrieved_at=datetime.now().astimezone().isoformat(),requested_start=str(start.date()),requested_end=str(end.date()),
        original_ETF_text_groups=len(keys),unique_exact_index_matches=len(codes),unresolved_theme_groups=len(keys)-len(eligible),
        status=pd.DataFrame(audit).status.value_counts().to_dict(),rows=len(z),
        actual_indexes=int(z.index_code.nunique()) if len(z) else 0,
        actual_stocks=int(z.con_code.nunique()) if len(z) else 0,
        note='Index snapshots, not ETF actual holdings or publication-vintage archive. Current reference mapping not a historical investability filter; unknown/ambiguous matches excluded. Download is not a performance backtest.')
    (OUT/'weight_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print('DONE',json.dumps(manifest,ensure_ascii=False),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
