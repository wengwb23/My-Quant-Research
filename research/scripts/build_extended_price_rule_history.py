"""Reconstruct longer ETF history; separate legacy auxiliary gates from price rules.

Research only. Never overwrite live signals or dashboard archives.
"""
from pathlib import Path
import re,sys,json,hashlib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from download_etf_broad_validation import GROUPS
from etf_daily_review import CATEGORIES,ORIGINAL_EXCLUDE,EXTRA_EXCLUDE

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/research_extended_price_history_results'
STORE=ROOT/'data/etf_full_history_2010'
CACHE=ROOT/'etf_dashboard_backtest_results'


def choose(rows,scope):
    z=rows.copy()
    if scope not in ['全目录价格需求版','全目录分类纠正版']:z=z[z.original_member]
    if scope=='原720重建遗留版':z=z[z.auxiliary_ok]
    key='canonical_index' if scope in ['全目录价格需求版','全目录分类纠正版'] else 'benchmark_key'
    z=z.sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates(key)
    before=len(z)
    if before<10:return None,dict(status='fewer_than10_distinct_indexes',distinct_indexes=before,industries=0)
    cat='corrected_category' if scope=='全目录分类纠正版' else 'full_category' if scope=='全目录价格需求版' else 'original_category'
    z=z[z[cat].isin(CATEGORIES)&~z.extra_excluded].drop_duplicates(cat).copy()
    if len(z)<5:return None,dict(status='fewer_than5_industries',distinct_indexes=before,industries=len(z))
    z['category']=z[cat]
    breadth=float(z.return20.gt(0).mean())
    z['persistent']=z.A20.gt(z.A20.median())&z.priorA20.gt(z.priorA20.median())
    low=z.sort_values(['vol20','code'])
    selected=(pd.concat([z[z.persistent].sort_values(['A20','vol20','code'],ascending=[False,True,True]),low[~low.persistent]]) if breadth>=.7 else low).head(5).copy()
    selected['weight']=[.3,.25,.2,.15,.1] if breadth>=.7 else [.2]*5
    return (z,selected),dict(status='ok',distinct_indexes=before,industries=len(z),breadth=breadth)


def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(no_live_change=True,no_new_OOS=True,end='2026-11-13 frozen warehouse cutoff',
        experiment='Same A/B/vol20/weights/monthly timing; remove inherited finite turn20/anomaly/vov gates only in price-demand variants. Not silently called original strategy.',
        scopes=['原720重建遗留版','原720价格需求版','全目录价格需求版','全目录分类纠正版'],
        full_scope='Full catalog allL/D, sector-priority name/benchmark mapping using existing sector patterns; static taxonomy limitation. Exact index-code/name aliases dedup where known, otherwise text. No future returns used.',
        classification_fix='Remove exchange organization words before sector matching; nonbank finance before bank. Uncorrected full classification retained as control.',
        periods='2010request retained; only enough real listed industry ETFs and available benchmark observations can generate real signals',
        inference='Expanded older history is temporal stress evidence, not untouched OOS; archived legacy control remains immutable.')
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
    catalog=pd.read_parquet(STORE/'catalog.parquet').drop_duplicates('ts_code').set_index('ts_code')
    original=pd.read_parquet(ROOT/'data/etf_broad_validation/selected_metadata.parquet').drop_duplicates('ts_code').set_index('ts_code')
    meta=catalog.copy();meta['original_member']=meta.index.isin(original.index)
    meta['original_category']=original.category_proxy.reindex(meta.index)
    sector_patterns=[(category,pattern) for category,pattern in GROUPS if category in CATEGORIES]
    text=meta.name.fillna('')+' '+meta.benchmark.fillna('')
    meta['full_category']=text.map(lambda value:next((category for category,pattern in sector_patterns if re.search(pattern,value)),None))
    cleaned=text.str.replace('上海证券交易所|深圳证券交易所','',regex=True)
    meta['corrected_category']=cleaned.map(lambda value:'insurance_finance' if '非银行金融' in value else next((category for category,pattern in sector_patterns if re.search(pattern,value)),None))
    meta['extra_excluded']=text.str.contains(EXTRA_EXCLUDE,case=False,regex=True)|text.str.contains('富时中国国企开放共赢|粤港澳大湾区创新100',regex=True)
    meta['outside_original_foreign']=text.str.contains(ORIGINAL_EXCLUDE,regex=True)
    meta['benchmark_key']=meta.benchmark.astype(str).map(lambda x:re.sub(r'[\s×*%]|收益率|收益','',x))
    exact=pd.read_csv(ROOT/'data/etf_index_reference_20261120/ETF_index_exact_name_mapping.csv')
    exact=exact[exact.status.eq('unique_exact_match')].set_index('key').index_codes.to_dict()
    exact.update({'上海证券交易所50成份指数':'000016.SH','上海证券交易所180成份指数':'000010.SH'})
    meta['canonical_index']=meta.benchmark_key.map(exact).fillna('text:'+meta.benchmark_key)
    meta['quote_file']=meta.index.map(lambda c:(STORE/f'daily/{c}.parquet').exists())
    meta['listed']=pd.to_datetime(meta.list_date,errors='coerce');meta['ended']=pd.to_datetime(meta.delist_date,errors='coerce')
    meta['research_candidate']=meta.fund_type.eq('股票型')&~meta.outside_original_foreign&meta.quote_file
    meta.reset_index().to_csv(OUT/'catalog_audit.csv',index=False,encoding='utf-8-sig')
    cs=sorted(set(meta.index[meta.research_candidate])|{'510300.SH','510500.SH'})
    parts=[pd.read_parquet(STORE/f'daily/{c}.parquet',columns=['date','ts_code','adj_close','amount','vol','fd_share']) for c in cs]
    raw=pd.concat(parts,ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
    calendar=pd.read_parquet(STORE/'trade_calendar.parquet')
    days=pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.is_open.astype(int).eq(1),'cal_date'])).sort_values();days=days[(days>=pd.Timestamp('2010-01-01'))&(days<=pd.Timestamp('2026-11-13'))]
    px=raw.pivot(index='date',columns='ts_code',values='adj_close').reindex(index=days,columns=cs)
    amount=raw.pivot(index='date',columns='ts_code',values='amount').reindex_like(px)
    vol=raw.pivot(index='date',columns='ts_code',values='vol').reindex_like(px)
    shares=raw.pivot(index='date',columns='ts_code',values='fd_share').reindex_like(px)
    seen=pd.DataFrame(np.where(shares.notna(),np.arange(len(days))[:,None],np.nan),index=days,columns=cs).ffill().shift()
    prior=shares.ffill().shift().where(np.arange(len(days))[:,None]-seen.to_numpy()<=5)
    turn=vol/prior
    ret=px.pct_change(fill_method=None);logret=np.log(px/px.shift())
    vol20=logret.rolling(20).std();v5=logret.rolling(5).std()
    vov=v5.rolling(20).std()/v5.rolling(20).mean().where(lambda a:a>1e-8)
    turn20=turn.rolling(20).mean();anomaly=turn.rolling(5).mean()/turn.shift(5).rolling(20).mean().where(lambda a:a>1e-8)
    amount20=amount.rolling(20).mean();history=px.notna().rolling(252,min_periods=1).sum()
    return20=px/px.shift(20)-1;return60=px/px.shift(60)-1
    m=ret['510300.SH'];size=ret['510500.SH']-m;design=np.column_stack([np.ones(len(days)),m,size])
    memberships=meta.reindex(cs)
    archive=pd.read_parquet(CACHE/'months.parquet');oldholds=pd.read_parquet(CACHE/'holdings.parquet')
    scopes=['原720重建遗留版','原720价格需求版','全目录价格需求版','全目录分类纠正版']
    targets=[];periods=[];features=[];parity=[];exclusions=[]
    with threadpool_limits(limits=1):
        for number,r in enumerate(archive.itertuples()):
            if r.entry>pd.Timestamp('2026-11-13'):continue
            i=days.get_loc(r.signal)
            if i<252 or not np.isfinite(px.loc[r.signal,['510300.SH','510500.SH']]).all():
                for scope in scopes:periods.append(dict(scope=scope,signal=r.signal,entry=r.entry,status='benchmark_or_warmup_missing',industries=0,distinct_indexes=0))
                continue
            rawwindow=px.iloc[i-251:i+1].notna().sum()
            valid=(px.iloc[i].gt(0)&rawwindow.ge(240)&amount20.iloc[i].ge(5000)&vol20.iloc[i].notna())
            # Listing dates only make explicit what quote history already implies; no current survival requirement.
            valid &= memberships.listed.le(r.signal)&(memberships.ended.isna()|memberships.ended.gt(r.signal))
            auxiliary=np.isfinite(vov.iloc[i])&np.isfinite(turn20.iloc[i])&np.isfinite(anomaly.iloc[i])
            rows=[];rejected_ols=0;rejected_endpoints=0
            for j in np.flatnonzero(valid.to_numpy()):
                c=cs[j];x=design[i-251:i+1];y=ret.iloc[i-251:i+1,j].to_numpy()
                ok=np.isfinite(x).all(axis=1)&np.isfinite(y)
                if ok.sum()<200 or ok[-60:].sum()<50:rejected_ols+=1;continue
                beta=(np.linalg.lstsq(x[ok],y[ok],rcond=None)[0][1:]+np.linalg.lstsq(x[-60:][ok[-60:]],y[-60:][ok[-60:]],rcond=None)[0][1:])/2
                market_now=px.iloc[i][['510300.SH','510500.SH']]/px.iloc[i-20][['510300.SH','510500.SH']]-1
                market_old=px.iloc[i-20][['510300.SH','510500.SH']]/px.iloc[i-40][['510300.SH','510500.SH']]-1
                now=return20.iat[i,j]-beta[0]*market_now.iloc[0]-beta[1]*(market_now.iloc[1]-market_now.iloc[0])
                old=return20.iat[i-20,j]-beta[0]*market_old.iloc[0]-beta[1]*(market_old.iloc[1]-market_old.iloc[0])
                short=px.iat[i,j]/px.iat[i-5,j]-1-beta[0]*(px.iloc[i]['510300.SH']/px.iloc[i-5]['510300.SH']-1)-beta[1]*(px.iloc[i]['510500.SH']/px.iloc[i-5]['510500.SH']-px.iloc[i]['510300.SH']/px.iloc[i-5]['510300.SH'])
                if not np.isfinite([now,old,short]).all():rejected_endpoints+=1;continue
                md=memberships.iloc[j]
                rows.append(dict(code=c,signal=r.signal,entry=r.entry,original_member=bool(md.original_member),original_category=md.original_category,
                    full_category=md.full_category,corrected_category=md.corrected_category,extra_excluded=bool(md.extra_excluded),benchmark_key=md.benchmark_key,canonical_index=md.canonical_index,
                    amount20=float(amount20.iat[i,j]),vol20=float(vol20.iat[i,j]),return20=float(return20.iat[i,j]),return60=float(return60.iat[i,j]),
                    A20=float(now),priorA20=float(old),beta_market=float(beta[0]),beta_size=float(beta[1]),auxiliary_ok=bool(auxiliary.iloc[j])))
            q=pd.DataFrame(rows)
            exclusions.append(dict(signal=r.signal,price_history_amount_vol_eligible=int(valid.sum()),finite_auxiliary_among_price_eligible=int((valid&auxiliary).sum()),auxiliary_only_excluded=int((valid&~auxiliary).sum()),insufficient_OLS=rejected_ols,missing_A_endpoints=rejected_endpoints))
            for scope in scopes:
                if q.empty:
                    periods.append(dict(scope=scope,signal=r.signal,entry=r.entry,status='no_price_eligible_ETF',industries=0,distinct_indexes=0));continue
                result,record=choose(q,scope);record.update(scope=scope,signal=r.signal,entry=r.entry)
                periods.append(record)
                if result is None:continue
                reps,selected=result
                features.extend(reps.assign(scope=scope,breadth=record['breadth']).to_dict('records'))
                targets.extend(selected[['entry','signal','code','weight']].assign(scope=scope).to_dict('records'))
                if scope=='原720重建遗留版':
                    old=oldholds[oldholds.entry.eq(r.entry)].sort_values('code');new=selected.sort_values('code')
                    same=len(old)==len(new) and old.code.tolist()==new.code.tolist() and np.allclose(old.weight,new.weight)
                    parity.append(dict(signal=r.signal,entry=r.entry,archive_status=r.status,rebuilt_status='ok',targets_match=bool(same),old_breadth=r.breadth,new_breadth=record['breadth']))
            if number%24==0:print('RECONSTRUCT',number,str(r.signal.date()),flush=True)
    pd.DataFrame(targets).to_parquet(OUT/'targets.parquet',index=False)
    pd.DataFrame(periods).to_csv(OUT/'monthly_coverage.csv',index=False)
    pd.DataFrame(features).to_parquet(OUT/'industry_representatives.parquet',index=False)
    pd.DataFrame(parity).to_csv(OUT/'legacy_parity.csv',index=False)
    pd.DataFrame(exclusions).to_csv(OUT/'monthly_exclusions.csv',index=False)
    summary=pd.DataFrame(periods).assign(year=lambda a:a.entry.dt.year).groupby(['scope','year']).agg(months=('entry','size'),valid_months=('status',lambda v:v.eq('ok').sum()),min_industries=('industries','min'),max_industries=('industries','max'))
    summary.to_csv(OUT/'annual_coverage.csv')
    coverage=dict(catalog=len(meta),catalog_with_quote_files=int(meta.quote_file.sum()),domestic_stock_price_candidates=len(cs),original_metadata=len(original),
        industry_classifiable_full=int((meta.research_candidate&meta.full_category.isin(CATEGORIES)&~meta.extra_excluded).sum()),
        industry_classifiable_corrected=int((meta.research_candidate&meta.corrected_category.isin(CATEGORIES)&~meta.extra_excluded).sum()),
        original_missing_price_files=int((meta.original_member&~meta.quote_file).sum()),earliest_quote=str(px.index.min().date()),end='2026-11-13',
        label='Expanded historical stress sample, not untouched OOS',metadata_and_index_identity_are_static=True,
        original_target_hash=hashlib.sha256((CACHE/'holdings.parquet').read_bytes()).hexdigest())
    (OUT/'coverage.json').write_text(json.dumps(coverage,ensure_ascii=False,indent=2))
    print(summary.to_string());print(coverage)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
