"""Weekly P=N+Q across domestic ETF pool, with unchanged D/H common-panel check."""
from pathlib import Path
import json,re
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_weekly_asset_trading_coordinates_results';SHOCK=ROOT/'research/results/research_etf_short_shocks_results';NAV=ROOT/'research/results/research_etf_nav_shocks_results'

def main():
    OUT.mkdir(exist_ok=True)
    (OUT/'protocol.json').write_text(json.dumps(dict(universe='Same refreshed1871catalog, all domestic equity candidates with quotehistory; broaden weekly61priorquotes requirement beyond prior daily120-model subset. Original D/H cohort354ETF/112textgroups/20industry remains common control. No new rule/threshold search.',
        identity='P=log(adjustedclose_t/adjustedclose_t-2); N=log(adjNAV_t/adjNAV_t-2); Q=P-N. At least4trading sessions in completed calendarweek; nextweek outcome only after entire nextcalendarweek complete. Signal price and NAV endpoints exactmarketdates, no fill.',
        aggregation='Current textgroup representative highest prior60amount mean>=40valid. At sector level P,N,Q all arithmetic means on same representatives, keeping identity. Old medianP retained sensitivity, not silently compare differentaggregation.',
        timing='NAV ex-post meaning diagnostics, announcementdate not intraday timestamp. Separate prior-calendarweek feature control, require original NAV announcements strictly before current signaldate. SameETFcode lag for textgroup representatives; sameindustry aggregation lag for sector.',
        inference='Coordinate rank correlations, nextreturn rankIC, exactadjacentweek rankmemory;5000sixcalendar-monthblocks; yearly and priorliquidityterciles. Old history not newOOS; no global multiplecorrection/account/livechanges.'),indent=2))
    w=ROOT/'data/etf_full_history_2010';old=pd.read_parquet(w/'catalog.parquet');nc=[pd.read_parquet(SHOCK/'inputs'/f'fund_basic_{s}.parquet').dropna(axis=1,how='all') for s in ['L','D']];new=pd.concat(nc,ignore_index=True);new=new[new.name.fillna('').str.contains('ETF',case=False)&~new.name.fillna('').str.contains('联接')];cat=pd.concat([new,old.dropna(axis=1,how='all')],ignore_index=True).drop_duplicates('ts_code');screen=pd.read_csv(SHOCK/'catalog_audit.csv');candidates=set(screen.loc[screen.status.isin(['effective','insufficient_eligible_history']),'code']);cat=cat[cat.ts_code.isin(candidates)]
    m=pd.read_parquet(SHOCK/'inputs/market300.parquet');m['date']=pd.to_datetime(m.trade_date);m=m.set_index('date').sort_index();cal=m.index;current_period=cal.max().to_period('W-FRI');weeks={p:pd.DatetimeIndex(g.values) for p,g in pd.Series(cal,index=cal).groupby(cal.to_period('W-FRI'))};jobs=[]
    for period,days in weeks.items():
        if period>=current_period or len(days)<4 or days[-1]<pd.Timestamp('2010-01-01'):continue
        future=weeks.get(period+1)
        entry=exit=pd.NaT
        if future is not None and period+1<current_period:entry=future[0];exit=future[-1]
        jobs.append(dict(period=str(period),ordinal=period.ordinal,signal=days[-1],entry=entry,exit=exit))
    jobs=pd.DataFrame(jobs);prices=[];navs=[]
    for path in (SHOCK/'inputs').glob('fund_daily_*.parquet'):
        f=SHOCK/'inputs'/('fund_adj_'+path.stem.split('_')[-1]+'.parquet')
        if f.exists():
            d=pd.read_parquet(path).merge(pd.read_parquet(f)[['ts_code','trade_date','adj_factor']],on=['ts_code','trade_date'],validate='one_to_one');d['date']=pd.to_datetime(d.trade_date);d['adj_close']=d.close*d.adj_factor;prices.append(d)
    prices=pd.concat(prices,ignore_index=True);navs=pd.concat([pd.read_parquet(p).dropna(axis=1,how='all') for p in (NAV/'inputs').glob('fund_nav_*.parquet')],ignore_index=True)
    frames=[];audit=[]
    for i,row in enumerate(cat.itertuples()):
        code=row.ts_code;path=w/f'daily/{code}.parquet';navpath=w/f'nav/{code}.parquet';record=dict(code=code,quote_file=path.exists(),nav_file=navpath.exists(),price_weeks=0,NAV_weeks=0,conflicts=0);audit.append(record)
        if not path.exists():continue
        d=pd.read_parquet(path);tail=prices[prices.ts_code.eq(code)]
        if not tail.empty:d=pd.concat([d,tail],ignore_index=True)
        d=d.sort_values('date').drop_duplicates('date',keep='last').set_index('date').reindex(cal);c=np.log(d.adj_close.where(d.adj_close>0));liq=d.amount.where(d.amount>0).rolling(60,min_periods=40).mean().shift(1);past_count=d.adj_close.notna().cumsum()
        if navpath.exists():
            nav=pd.read_parquet(navpath);tail=navs[navs.ts_code.eq(code)]
            if not tail.empty:nav=pd.concat([x.dropna(axis=1,how='all') for x in [nav,tail]],ignore_index=True)
            nav['date']=pd.to_datetime(nav.nav_date,errors='coerce');nav['ann']=pd.to_datetime(nav.ann_date,errors='coerce');nav=nav[nav.date.notna()&nav.ann.ge(nav.date)&nav.adj_nav.gt(0)&nav.unit_nav.gt(0)];nav=nav[nav.ann.eq(nav.groupby('date').ann.transform('min'))];conf=nav.groupby('date')[['unit_nav','adj_nav']].nunique().max(axis=1);bad=conf[conf>1].index;record['conflicts']=len(bad);nav=nav[~nav.date.isin(bad)].drop_duplicates('date').set_index('date').reindex(cal)
        else:nav=pd.DataFrame(index=cal,columns=['adj_nav','unit_nav','ann'])
        n=np.log(nav.adj_nav.astype(float).where(nav.adj_nav.astype(float)>0));pp=c-c.shift(2);nn=n-n.shift(2);qq=pp-nn
        ann=pd.concat([nav.ann,nav.ann.shift(2)],axis=1).max(axis=1)
        unitratio=nav.adj_nav/nav.unit_nav;stable=(d.adj_factor.rolling(3,min_periods=3).max()-d.adj_factor.rolling(3,min_periods=3).min()).abs().le(1e-8)&(unitratio.rolling(3,min_periods=3).max()/unitratio.rolling(3,min_periods=3).min()-1).le(1e-4)
        z=jobs.copy();idx=pd.DatetimeIndex(z.signal)
        for name,series in [('P',pp),('N',nn),('Q',qq),('liquidity',liq),('quotes',past_count),('nav_ann',ann),('unit_stable',stable)]:z[name]=series.reindex(idx).to_numpy()
        complete=d.adj_close.notna().groupby(cal.to_period('W-FRI')).all();z['complete_price_week']=z.period.map(lambda x:complete.get(pd.Period(x,'W-FRI'),False))
        listed=pd.to_datetime(row.list_date,errors='coerce');ended=pd.to_datetime(row.delist_date,errors='coerce');valid=z.signal.ge(listed)&(z.signal.lt(ended) if pd.notna(ended) else True)&z.quotes.ge(61)&z.P.notna()&z.liquidity.gt(0)&z.complete_price_week
        z=z[valid].copy();entryp=d.adj_close.reindex(pd.DatetimeIndex(z.entry)).to_numpy();entryopen=(d.open*d.adj_factor).reindex(pd.DatetimeIndex(z.entry)).to_numpy();exitp=d.adj_close.reindex(pd.DatetimeIndex(z.exit)).to_numpy();z['next_return']=exitp/entryopen-1
        text=str(row.benchmark or '');key=re.sub(r'\s+','',text);key=key[:key.index('指数')+2] if '指数' in key else key;z['key']=key if key and key!='nan' else 'unknown:'+code;z['code']=code;frames.append(z);record['price_weeks']=len(z);record['NAV_weeks']=int(z.N.notna().sum())
        if i%200==0:print('ETF',i,flush=True)
    products=pd.concat(frames,ignore_index=True);products.to_parquet(OUT/'all_product_weekly.parquet',index=False);pd.DataFrame(audit).to_csv(OUT/'coverage_by_code.csv',index=False)
    # Choose representative from PRICE-qualified pool before NAV availability is inspected.
    reps=products.sort_values(['signal','key','liquidity','code'],ascending=[True,True,False,True]).drop_duplicates(['signal','key']);reps.to_parquet(OUT/'all_representatives.parquet',index=False)
    original=pd.read_parquet(ROOT/'research/results/research_coordinate_market_reference_results/absolute_relative_panel.parquet');extra=products[['code','signal','N','Q','nav_ann','unit_stable']];core=original.merge(extra,on=['code','signal'],how='left',validate='one_to_one');common=core.dropna(subset=['N','Q']);assert np.allclose(common.P,common.N+common.Q,atol=1e-10)
    common.to_parquet(OUT/'DH_common_products.parquet',index=False)
    products.groupby(products.signal.dt.year).agg(ETF=('code','nunique'),text_groups=('key','nunique'),weeks=('signal','nunique'),product_weeks=('code','size'),NAV_product_weeks=('N','count')).to_csv(OUT/'coverage_yearly.csv')
    summary=dict(catalog=1871,domestic_candidates=len(cat),price_ETF=products.code.nunique(),NAV_ETF=products.loc[products.N.notna(),'code'].nunique(),text_groups=reps.key.nunique(),weeks=products.signal.nunique(),first_signal=str(products.signal.min().date()),last_signal=str(products.signal.max().date()),price_product_weeks=len(products),NAV_product_weeks=int(products.N.notna().sum()),DH_original_ETF=original.code.nunique(),DH_common_ETF=common.code.nunique(),DH_common_groups=common.key.nunique(),DH_common_industries=common.sector.nunique(),DH_common_weeks=common.signal.nunique(),DH_missing_product_weeks=int(core.N.isna().sum()),quote_NAV_cutoff=str(cal.max().date()))
    (OUT/'coverage.json').write_text(json.dumps(summary,indent=2));(OUT/'checks.json').write_text(json.dumps(dict(individual_P_equals_N_plus_Q=True,representative_selected_before_NAV_filter=True,no_NAV_fill=True,full_calendar_weeks_only=True,no_live_change=True),indent=2));print(summary)

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
