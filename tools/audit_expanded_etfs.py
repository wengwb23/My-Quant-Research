"""Coverage, lagged share-denominator proxies, and normalized volatility-of-volatility."""

# Shared project locations and imports, independent of the script folder.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_root = getattr(_layout_sys.modules.get('project_paths'), 'ROOT', None)
if _layout_root is None:
    _layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '_generated.py')).resolve()
    _layout_root = next(p for p in _layout_file.parents if (p / 'project_paths.py').is_file())
if str(_layout_root) not in _layout_sys.path:
    _layout_sys.path.insert(0, str(_layout_root))
from project_paths import ROOT as PROJECT_ROOT, source_path

from pathlib import Path
import json
import sqlite3
import numpy as np
import pandas as pd

ROOT=PROJECT_ROOT
DATA=ROOT/'data/etf_expanded_20261103'
OUT=ROOT/'research/results/research_etf_neutral_design'


def main():
    OUT.mkdir(exist_ok=True)
    p=pd.read_parquet(DATA/'daily.parquet');meta=pd.read_parquet(DATA/'selected_metadata.parquet')
    assert p.ts_code.nunique()==len(meta) and not p.duplicated(['date','ts_code']).any()
    calendar=pd.DatetimeIndex(sorted(p.date.unique()))
    frames=[];coverage=[]
    for code,g in p.groupby('ts_code',sort=False):
        g=g.sort_values('date').copy();shares=pd.read_parquet(DATA/'raw'/f'{code}_fund_share.parquet')
        if len(shares):
            shares['share_record_date']=pd.to_datetime(shares.trade_date)
            shares=shares[['share_record_date','fd_share']].rename(columns={'fd_share':'prior_record_shares'}).sort_values('share_record_date')
            g=pd.merge_asof(g,shares,left_on='date',right_on='share_record_date',direction='backward',allow_exact_matches=False)
            observed=g.share_record_date.notna()
            g['share_age_sessions']=np.nan
            g.loc[observed,'share_age_sessions']=calendar.searchsorted(g.loc[observed,'date'])-calendar.searchsorted(g.loc[observed,'share_record_date'])
            assert (g.loc[observed,'share_record_date']<g.loc[observed,'date']).all()
        else:
            g['share_record_date']=pd.NaT;g['prior_record_shares']=np.nan;g['share_age_sessions']=np.nan
        g['turnover_prior_record_pct']=g.vol/g.prior_record_shares.where(g.prior_record_shares.gt(0))
        g['turnover_quality_proxy_pct']=g.turnover_prior_record_pct.where(g.share_age_sessions.le(5))
        item=meta[meta.ts_code.eq(code)].iloc[0]
        coverage.append([code,item['name'],item.status,item.category_proxy,len(g),g.date.min(),g.date.max(),
                         item.list_date,item.delist_date,g.adj_factor.notna().mean(),g.fd_share.notna().mean(),
                         g.turnover_quality_proxy_pct.notna().mean(),(g.close<=0).sum(),(g.high<g.low).sum()])
        frames.append(g)
    p=pd.concat(frames,ignore_index=True).sort_values(['date','ts_code'])
    p.to_parquet(DATA/'research_ready.parquet',index=False)
    c=pd.DataFrame(coverage,columns=['code','name','status','category_proxy','daily_rows','first_quote','last_quote',
                                    'catalog_listing','catalog_delisting','adjustment_coverage','same_date_share_coverage',
                                    'prior_recent_share_proxy_coverage','nonpositive_close','inverted_high_low'])
    c.to_csv(OUT/'coverage_by_etf.csv',index=False,encoding='utf-8-sig')
    c.groupby(['category_proxy','status']).agg(etfs=('code','size'),daily_rows=('daily_rows','sum')).to_csv(OUT/'coverage_by_category.csv')
    observed=p.pivot(index='date',columns='ts_code',values='adj_close').reindex(calendar)
    # Preserve missing quotes, no zero-return invention around suspensions or delisting.
    logret=np.log(observed/observed.shift(1));v5=logret.rolling(5,min_periods=5).std()
    vol20=logret.rolling(20,min_periods=20).std()
    cv=v5.rolling(20,min_periods=20).std()/v5.rolling(20,min_periods=20).mean().where(lambda x:x>1e-8)
    turnover=p.pivot(index='date',columns='ts_code',values='turnover_quality_proxy_pct').reindex_like(observed)
    anomaly=turnover/turnover.shift(1).rolling(20,min_periods=20).mean().where(lambda x:x>1e-8)
    feature_frames={'vol20':vol20,'normalized_vov20':cv,'turnover_proxy_pct':turnover,'abnormal_turnover_proxy':anomaly}
    combined=pd.concat({key:value.rename_axis(index='date',columns='ts_code').stack() for key,value in feature_frames.items()},axis=1).reset_index()
    combined.to_parquet(DATA/'factor_panel.parquet',index=False)
    # A portable SQL copy accompanies the columnar research files.
    db=DATA/'etf_research.sqlite'
    with sqlite3.connect(db) as connection:
        meta.to_sql('etf_metadata',connection,if_exists='replace',index=False)
        p.to_sql('etf_daily',connection,if_exists='replace',index=False,chunksize=10000)
        combined.to_sql('etf_factors',connection,if_exists='replace',index=False,chunksize=10000)
        connection.execute('CREATE UNIQUE INDEX IF NOT EXISTS daily_code_date ON etf_daily(ts_code,date)')
        connection.execute('CREATE UNIQUE INDEX IF NOT EXISTS factor_code_date ON etf_factors(ts_code,date)')
        connection.execute('CREATE UNIQUE INDEX IF NOT EXISTS metadata_code ON etf_metadata(ts_code)')
        assert connection.execute('SELECT COUNT(*) FROM etf_daily').fetchone()[0]==len(p)
    assert c.nonpositive_close.sum()==0 and c.inverted_high_low.sum()==0
    errors=json.loads((DATA/'download_attempt.json').read_text(encoding='utf8'))
    audit={'selected_etfs':len(meta),'downloaded_etfs':p.ts_code.nunique(),'active_catalog':int(meta.status.eq('L').sum()),
           'delisted_catalog':int(meta.status.eq('D').sum()),'daily_rows':len(p),'first_quote':str(p.date.min().date()),
           'last_quote':str(p.date.max().date()),'category_proxy_count':meta.category_proxy.nunique(),
           'missing_adjustment_rows':int(p.adj_factor.isna().sum()),'same_date_share_coverage':p.fd_share.notna().mean(),
           'lagged_recent_share_proxy_coverage':p.turnover_quality_proxy_pct.notna().mean(),
           'endpoints_download_errors':[x for x in errors if 'error' in x or x.get('issues')],
           'selection':'All128 dated delisted catalog ETF-name matches, oldest2 active per keyword category, original13 retained; not all ETFs',
           'sources':['fund_basic','fund_daily','fund_adj','fund_share'],
           'sql_database':'data/etf_expanded_20261103/etf_research.sqlite',
           'turnover_units':'vol in100-share lots, shares in10000 units; turnover percent=vol/fd_share',
           'lag_policy':'prior strictly earlier share record, age<=5 market sessions for quality proxy; raw exact-date ratios retained',
           'limitations':['Name/benchmark keyword categories provisional, not verified historical sector classifications',
                          'Only selected active representatives; not full historical all-ETF point-in-time universe',
                          'Includes delisted quote histories, not liquidation distributions or merger conversions',
                          'Share trade_date is not publication timestamp; lag reduces but does not prove absence of revisions/look-ahead',
                          'Missing shares or adjustments stay missing; no assumption factor=1 or shares constant before first record',
                          'Cross-border, bonds and commodities must not be pooled into A-share equity neutral ranks',
                          'Database/factors prepared; no new tradable neutral-strategy performance claimed']}
    (OUT/'database_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in audit.items() if k not in ['limitations','endpoints_download_errors']},ensure_ascii=True,indent=2))

if __name__=='__main__':main()
