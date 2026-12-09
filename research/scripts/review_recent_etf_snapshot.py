"""Refresh the latest session separately from the frozen strategy archives."""
import sys
import pandas as pd
from download_etf_full_history import Client, save, ROOT

OUT=ROOT/'research/results/review_recent_etf_snapshot_results'
CACHE=ROOT/'data/etf_daily_updates'
STORE=ROOT/'data/etf_full_history_2010'
CODES={'510300.SH':'沪深300','510500.SH':'中证500','512100.SH':'中证1000',
       '159915.SZ':'创业板指','518880.SH':'黄金'}


def main():
    OUT.mkdir(exist_ok=True)
    end=sys.argv[1] if len(sys.argv)>1 else '20261127'
    cutoff=pd.Timestamp(end)
    refresh=OUT/f'{end}_fund_daily.parquet'
    if refresh.exists():
        raw=pd.read_parquet(refresh)
    else:
        raw=Client().query('fund_daily',trade_date=end)
        assert 0<len(raw)<5000
        assert raw.trade_date.astype(str).eq(end).all() and not raw.ts_code.duplicated().any()
        assert set(CODES).issubset(raw.ts_code)
        save(raw,refresh)
    slices=[]; checks=[]
    for file in sorted(CACHE.glob('*_prices.parquet')):
        day=file.name[:8]
        if not '20261113'<day<=end:continue
        q=pd.read_parquet(file)
        assert q.trade_date.astype(str).eq(day).all() and not q.ts_code.duplicated().any()
        sfile=CACHE/f'{day}_shares.parquet'
        shares=pd.read_parquet(sfile) if sfile.exists() else pd.DataFrame()
        if len(shares):
            assert shares.trade_date.astype(str).eq(day).all() and not shares.ts_code.duplicated().any()
        checks.append(dict(date=day,price_rows=len(q),share_rows=len(shares)))
        z=q[q.ts_code.isin(CODES)].copy()
        if len(shares):z=z.merge(shares[['ts_code','fd_share']],on='ts_code',how='left',validate='one_to_one')
        slices.append(z)
    c=pd.concat(slices,ignore_index=True)
    p=c[c.date.eq(cutoff)][['ts_code','close']].merge(raw[['ts_code','close']],on='ts_code',validate='one_to_one')
    assert len(p)==len(CODES) and p.close_x.eq(p.close_y).all()
    pd.DataFrame(checks).to_csv(OUT/'coverage.csv',index=False)
    c.to_csv(OUT/'recent_quotes_and_shares.csv',index=False)
    rows=[]
    for code,name in CODES.items():
        old=pd.read_parquet(STORE/f'daily/{code}.parquet')
        start=old[old.date.eq(pd.Timestamp('2026-11-13'))].iloc[0]
        z=c[c.ts_code.eq(code)].sort_values('date')
        last=z[z.date.eq(cutoff)].iloc[0]
        start_share=z[z.fd_share.notna()].iloc[0] if z.fd_share.notna().any() else None
        comparable=bool(start.adj_factor==last.adj_factor)
        rows.append(dict(code=code,exposure=name,session_return=raw.loc[raw.ts_code.eq(code),'pct_chg'].iloc[0]/100,
                         interval_return=last.adj_close/start.adj_close-1 if comparable else None,
                         start_share_date=start_share.date if start_share is not None else None,
                         share_change=last.fd_share/start_share.fd_share-1 if start_share is not None and pd.notna(last.fd_share) else None,
                         cached_sessions=len(z),same_adjustment_factor=comparable))
    report=pd.DataFrame(rows)
    report.to_csv(OUT/'snapshot.csv',index=False)
    print(f'{end}: {len(raw)} raw quotes')
    print(report.to_string(index=False))


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
