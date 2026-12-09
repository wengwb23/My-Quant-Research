"""Exact ex-post shock/forward-return decomposition with NAV and same-text peers."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_etf_nav_shocks_results';SOURCE=ROOT/'research/results/research_etf_short_shocks_results'

def main():
    OUT.mkdir(exist_ok=True)
    (OUT/'protocol.json').write_text(json.dumps(dict(universe='Keep previous1871catalog/1185qualifiedETF/404textgroups and fixed5session-cooldown events. Start all qualified product-days, inspect NAV percode; no replacing absentNAV with price or0.',
        nav='Prefer earliest recorded announcement per navdate; conflicting unit_nav/adj_nav on same earliest announcement excluded. adj_nav provided by vendor; revisions and historicalvintage not certified. Known-afterclose NAV used only ex-post attribution, never intraday predictor.',
        identity='Define c=log(adjusted ETFclose),n=log(adj_nav),b=c-n. Signalclose to day5close market-adjusted return=(n5-n0-beta*Mcc)+(b5-b0). Original nextopen-day5close outcome=asset_component+basis_component-marketadjusted_entrygap. Check to1e-9.',
        current_shock='Priorstudy epsilon=z*sigma. a=r-beta*m-epsilon. NAV shock=(n0-nprev)-a-beta*m; basis shock=(b0-bprev); sum epsilon.',
        sensitivities='All matched; unit-stable complete7quote/NAV-day window without priceadjfactor change and adjNAV/unitNAV factorrelative range>1e-4. Also allproducts price return and future same-day samebenchmarktext otherETF mean, min1other; samekey is proxy not certifiedsameholdings. Fixed sourceevents no retuning.',
        inference='Event outcomes aggregated by date/side then5000 shared circular6calendar-monthblocks; matched-vs-original counts, years, product/groupcoverage. No causal fractions or tradableNAVclaim; no account/livechanges.'),indent=2))
    p=pd.read_parquet(SOURCE/'all_product_daily.parquet');events=pd.read_parquet(SOURCE/'declustered_events.parquet');market=pd.read_parquet(SOURCE/'inputs/market300.parquet');market['date']=pd.to_datetime(market.trade_date);market=market.set_index('date').sort_index();cal=market.index;mr=np.log(market.close/market.close.shift(1));warehouse=ROOT/'data/etf_full_history_2010';newnav=[];newprices=[]
    for path in (OUT/'inputs').glob('fund_nav_*.parquet'):newnav.append(pd.read_parquet(path))
    newnav=pd.concat(newnav,ignore_index=True) if newnav else pd.DataFrame(columns=['ts_code'])
    for path in (SOURCE/'inputs').glob('fund_daily_*.parquet'):
        suffix=path.stem.split('_')[-1];factor=SOURCE/'inputs'/f'fund_adj_{suffix}.parquet'
        if not factor.exists():continue
        d=pd.read_parquet(path).merge(pd.read_parquet(factor)[['ts_code','trade_date','adj_factor']],on=['ts_code','trade_date'],validate='one_to_one');d['date']=pd.to_datetime(d.trade_date);d['adj_close']=d.close*d.adj_factor;newprices.append(d)
    newprices=pd.concat(newprices,ignore_index=True) if newprices else pd.DataFrame(columns=['ts_code']);frames=[];audit=[];raw_examples=[]
    for i,(code,g) in enumerate(p.groupby('code')):
        d=pd.read_parquet(warehouse/f'daily/{code}.parquet');extra=newprices[newprices.ts_code.eq(code)]
        if not extra.empty:d=pd.concat([d,extra],ignore_index=True)
        d=d.sort_values('date').drop_duplicates('date',keep='last').set_index('date').reindex(cal);c=np.log(d.adj_close.where(d.adj_close>0));gap=np.log(d.open.shift(-1)*d.adj_factor.shift(-1)/d.adj_close)
        path=warehouse/f'nav/{code}.parquet';record=dict(code=code,product_days=len(g),nav_file=path.exists(),conflicts=0);audit.append(record)
        if path.exists():
            nav=pd.read_parquet(path);tail=newnav[newnav.ts_code.eq(code)]
            if not tail.empty:nav=pd.concat([x.dropna(axis=1,how='all') for x in [nav,tail]],ignore_index=True)
            nav['date']=pd.to_datetime(nav.nav_date,errors='coerce');nav['ann']=pd.to_datetime(nav.ann_date,errors='coerce');nav=nav[nav.date.notna()&nav.unit_nav.gt(0)&nav.adj_nav.gt(0)]
            nav=nav[nav.ann.ge(nav.date)&nav.ann.notna()];earliest=nav.groupby('date').ann.transform('min');nav=nav[nav.ann.eq(earliest)];conf=nav.groupby('date')[['unit_nav','adj_nav']].nunique().max(axis=1);bad=conf[conf>1].index;record['conflicts']=len(bad);nav=nav[~nav.date.isin(bad)].drop_duplicates('date').set_index('date').reindex(cal)
        else:nav=pd.DataFrame(index=cal,columns=['unit_nav','adj_nav','ann'],dtype=float)
        n=np.log(nav.adj_nav.where(nav.adj_nav>0));basis=c-n;unitratio=nav.adj_nav/nav.unit_nav;factor=d.adj_factor
        unitrange=unitratio.rolling(7,min_periods=7).max().shift(-5)/unitratio.rolling(7,min_periods=7).min().shift(-5)-1
        frange=factor.rolling(7,min_periods=7).max().shift(-5)-factor.rolling(7,min_periods=7).min().shift(-5)
        temp=pd.DataFrame(dict(date=cal,price_return=c-c.shift(1),nav_return=n-n.shift(1),basis_change=basis-basis.shift(1),nav_forward=n.shift(-5)-n,basis_forward=basis.shift(-5)-basis,entry_gap=gap,unit_stable=unitrange.le(1e-4)&frange.abs().le(1e-8),nav_ann=nav.ann,raw_premium=d.close/nav.unit_nav-1,basis_level=basis))
        f=g.merge(temp.reset_index(drop=True),on='date',validate='one_to_one');record['matched_current_NAV']=int(f.nav_return.notna().sum());record['matched_forward_NAV']=int(f.nav_forward.notna().sum());frames.append(f)
        extreme=f[f.raw_premium.abs()>.1]
        if not extreme.empty:raw_examples.append(extreme[['date','code','raw_premium','basis_level','price_return','nav_return']])
        if i%200==0:print('NAV',i,flush=True)
    full=pd.concat(frames,ignore_index=True);full.to_parquet(OUT/'product_nav_daily.parquet',index=False);pd.DataFrame(audit).to_csv(OUT/'nav_coverage_by_code.csv',index=False)
    if raw_examples:pd.concat(raw_examples,ignore_index=True).to_csv(OUT/'raw_unit_premium_flags.csv',index=False)
    groups=full.groupby(['date','key'])
    for col,label in [('price_return','peer_return'),('forward_logreturn','peer_forward')]:
        count=groups[col].transform('count');total=groups[col].transform('sum');full[label]=((total-full[col])/(count-1)).where(count>=2);full[label+'_n']=count-1
    e=events[['date','code','side','unexpected_activity','position']].merge(full,on=['date','code'],validate='one_to_one')
    marketcc=np.log(market.close.shift(-5)/market.close);marketgap=np.log(market.open.shift(-1)/market.close);marketfwd=np.log(market.close.shift(-5)/market.open.shift(-1))
    e['asset_component']=e.nav_forward-e.beta*e.date.map(marketcc);e['basis_component']=e.basis_forward;e['entry_gap_component']=-e.entry_gap+e.beta*e.date.map(marketgap)
    e['identity_error']=e.asset_component+e.basis_component+e.entry_gap_component-e.market_adjusted
    good=e[['asset_component','basis_component','entry_gap_component','market_adjusted','future_risk_ratio']].notna().all(axis=1);assert e.loc[good,'identity_error'].abs().max()<1e-9
    epsilon=e.z*e.sigma;alpha=e.price_return-e.beta*e.date.map(mr)-epsilon;e['NAV_shock']=e.nav_return-alpha-e.beta*e.date.map(mr);e['basis_shock']=e.basis_change;e['shock']=epsilon
    check=e.NAV_shock+e.basis_shock-e.shock;assert check.dropna().abs().max()<1e-9
    e['peer_asset_component']=e.peer_forward-e.beta*e.date.map(marketfwd);e['peer_difference_component']=e.forward_logreturn-e.peer_forward
    peercheck=e.peer_asset_component+e.peer_difference_component-e.market_adjusted;assert peercheck.dropna().abs().max()<1e-9
    e.to_parquet(OUT/'event_decomposition.parquet',index=False)
    original=pd.read_parquet(SOURCE/'declustered_events.parquet');counts=pd.read_parquet(SOURCE/'benchmark_representatives.parquet').groupby('date').size();dates=counts[counts>=10].index;e=e[e.date.isin(dates)]
    panels=[];daily=[]
    for sample,mask,cols in [('NAV_all',good.reindex(e.index),['market_adjusted','asset_component','basis_component','entry_gap_component']),('NAV_unit_stable',good.reindex(e.index)&e.unit_stable,['market_adjusted','asset_component','basis_component','entry_gap_component']),('same_text_peer',e.peer_asset_component.notna()&e.market_adjusted.notna()&e.future_risk_ratio.notna(),['market_adjusted','peer_asset_component','peer_difference_component'])]:
        z=e[mask.fillna(False)].copy();z['sample']=sample;panels.append(z)
        for (date,side),g in z.groupby(['date','side']):
            row=dict(sample=sample,date=date,side=side,n=len(g))
            for col in cols:row[col]=g[col].mean()
            daily.append(row)
    d=pd.DataFrame(daily);d.to_csv(OUT/'daily_decomposition.csv',index=False);matched=pd.concat(panels,ignore_index=True)
    matched.groupby(['sample',matched.date.dt.year]).agg(events=('code','size'),ETF=('code','nunique'),text_groups=('key','nunique'),days=('date','nunique')).to_csv(OUT/'coverage_yearly.csv')
    meta=[]
    for sample,g in matched.groupby('sample'):meta.append(dict(sample=sample,events=len(g),ETF=g.code.nunique(),text_groups=g.key.nunique(),days=g.date.nunique(),first=str(g.date.min().date()),last=str(g.date.max().date())))
    pd.DataFrame(meta).to_csv(OUT/'matched_coverage.csv',index=False)
    rawdates=full.loc[full.nav_return.notna(),'date'];summary=dict(source_ETF=p.code.nunique(),source_groups=p.key.nunique(),NAV_daily_ETF=full.loc[full.nav_return.notna(),'code'].nunique(),NAV_daily_groups=full.loc[full.nav_return.notna(),'key'].nunique(),last_NAV_date=str(rawdates.max().date()),original_mature_events=int(original.market_adjusted.notna().sum()),max_identity_error=float(e.identity_error.abs().max()),max_shock_identity_error=float(check.abs().max()),raw_unit_premium_flags=sum(len(x) for x in raw_examples))
    (OUT/'coverage.json').write_text(json.dumps(summary,indent=2));(OUT/'checks.json').write_text(json.dumps(dict(forward_identity_verified=True,current_shock_identity_verified=True,peer_identity_verified=True,no_NAV_used_in_signal=True,no_live_change=True),indent=2));print(summary);print(pd.DataFrame(meta).to_string(index=False))

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
