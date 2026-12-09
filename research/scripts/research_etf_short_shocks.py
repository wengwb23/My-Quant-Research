"""Broad domestic-equity ETF daily shocks; strictly lagged models, grouped evidence."""
from pathlib import Path
import json,re
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/research_etf_short_shocks_results'

def lagged_fit(y,x):
    good=y.notna()&x.notna();xx=x.where(good);yy=y.where(good)
    def roll(v):return v.rolling(252,min_periods=120).mean().shift(1)
    n=good.astype(float).rolling(252,min_periods=120).sum().shift(1)
    mx=roll(xx);my=roll(yy);vx=roll(xx*xx)-mx*mx;cov=roll(xx*yy)-mx*my
    beta=cov/vx.where(vx>1e-12);alpha=my-beta*mx;var=(roll(yy*yy)-my*my-beta*cov)*n/(n-2)
    sd=np.sqrt(var.where(var>1e-12));return alpha,beta,sd

def main():
    OUT.mkdir(exist_ok=True);inputs=OUT/'inputs';warehouse=ROOT/'data/etf_full_history_2010'
    (OUT/'protocol.json').write_text(json.dumps(dict(universe='Current refreshed exchange-fund L/D plus old1870ETF catalog, ETF name excluding feeders, domestic equity only; broad/theme/unmapped retained, foreign and special structures stratified out. Listed at signal; delisted history retained. Quote files throughNov13 augmented only verifiedNov16-18 daily+adj responses. New codes without oldhistory audit, not fill.',
        model='Daily log ETF adjusted return on CSI300 price-index log return; OLS trailing252market sessions >=120valid, all coefficients/residualsigma shifted1. Z=(r-alpha-beta*market)/sigma. Activity U is log ETFamount AR1 trailing252 >=120valid residual/sigma; amount is not stock turnover or net flows.',
        events='Z>=2 upward or Z<=-2 downward, |Z|<=1 ordinary reference; no bestthreshold search or Gaussian probability assumption. U>2 unexpectedactivity, U<=2 other. Historical benchmarktext representative by PRIOR60meanamount >=40valid, unknownkeys separate. Allproducts coverage only.',
        outcomes='Nextsessionopen to fifthsessionclose logreturn; marketadjusted using signalbeta frozen and CSI300 sameopen-close logreturn; sign(Z)*adjustedreturn for continuation/fade. Future5session RMS marketresidual/signalmodelsigma riskratio. Current unavailable outcomes remain missing. Pure diagnostics, not short-executable/account returns.',
        dependence='Primary events first per benchmarktextgroup with5market-session cooldown (including unlabeled events), to avoid overlapping5session holdings. Daily group means, calendar6monthblocks5000; side and U comparisons; yearly fixed. Oldhistory repeatedlyexplored, new3days not matureOOS; no wholepath multiplicity correction, no livechange.'),indent=2))
    old=pd.read_parquet(warehouse/'catalog.parquet');new=[]
    for s in ['L','D']:
        path=inputs/f'fund_basic_{s}.parquet'
        if path.exists():new.append(pd.read_parquet(path))
    if new:
        nc=pd.concat(new,ignore_index=True);nc=nc[nc.name.fillna('').str.contains('ETF',case=False)&~nc.name.fillna('').str.contains('联接')]
        cat=pd.concat([nc,old],ignore_index=True).drop_duplicates('ts_code',keep='first')
    else:cat=old
    market=pd.read_parquet(inputs/'market300.parquet');market['date']=pd.to_datetime(market.trade_date);market=market.set_index('date').sort_index();calendar=market.index;mr=np.log(market.close/market.close.shift(1));updates=[]
    for path in inputs.glob('fund_daily_*.parquet'):
        date=path.stem.split('_')[-1];adj=inputs/f'fund_adj_{date}.parquet'
        if not adj.exists():continue
        q=pd.read_parquet(path).merge(pd.read_parquet(adj)[['ts_code','trade_date','adj_factor']],on=['ts_code','trade_date'],validate='one_to_one');q['date']=pd.to_datetime(q.trade_date);q['adj_close']=q.close*q.adj_factor;updates.append(q)
    updates=pd.concat(updates,ignore_index=True) if updates else pd.DataFrame(columns=['ts_code'])
    rows=[];audit=[]
    for k,q in enumerate(cat.itertuples()):
        code=q.ts_code;text=str(q.name)+' '+str(q.benchmark);reason=''
        if q.fund_type!='股票型':reason='non_stock'
        elif re.search('QDII|恒生|香港|港股|沪港深|沪深港|纳斯达克|标普|美国|日本|德国|法国|海外|全球|韩国|中韩|亚太|越南|印度',text,re.I):reason='foreign_or_mixed'
        elif re.search('增强|杠杆|反向|期货|期权',text):reason='special_structure'
        path=warehouse/f'daily/{code}.parquet';record=dict(code=code,name=q.name,status=reason or 'candidate',valid_days=0)
        audit.append(record)
        if reason:continue
        if not path.exists():record['status']='no_historical_file';continue
        d=pd.read_parquet(path);extra=updates[updates.ts_code.eq(code)]
        if not extra.empty:d=pd.concat([d,extra],ignore_index=True)
        d=d.sort_values('date').drop_duplicates('date',keep='last').set_index('date').reindex(calendar)
        price=d.adj_close.where(d.adj_close>0);r=np.log(price/price.shift(1));a,b,sd=lagged_fit(r,mr);z=(r-a-b*mr)/sd
        amount=d.amount.where(d.amount>0);logamount=np.log(amount);aa,bb,ss=lagged_fit(logamount,logamount.shift(1));u=(logamount-aa-bb*logamount.shift(1))/ss
        liquidity=amount.rolling(60,min_periods=40).mean().shift(1)
        adjopen=d.open*price/d.close;entry=adjopen.shift(-1);exit5=price.shift(-5);future=np.log(exit5/entry);mfuture=np.log(market.close.shift(-5)/market.open.shift(-1));adjusted=future-b*mfuture
        risks=[(r.shift(-h)-a-b*mr.shift(-h))**2 for h in range(1,6)];risk=np.sqrt(pd.concat(risks,axis=1).mean(axis=1,skipna=False))/sd
        out=pd.DataFrame(dict(date=calendar,code=code,z=z.to_numpy(),activity_u=u.to_numpy(),sigma=sd.to_numpy(),beta=b.to_numpy(),liquidity=liquidity.to_numpy(),forward_logreturn=future.to_numpy(),market_adjusted=adjusted.to_numpy(),future_risk_ratio=risk.to_numpy(),entry_date=pd.Series(calendar,index=calendar).shift(-1).to_numpy(),exit_date=pd.Series(calendar,index=calendar).shift(-5).to_numpy()))
        listed=pd.to_datetime(q.list_date,errors='coerce');ended=pd.to_datetime(q.delist_date,errors='coerce')
        valid=out.date.ge('2010-01-01')&out.date.ge(listed)&(out.date.lt(ended) if pd.notna(ended) else True)&np.isfinite(out[['z','activity_u','liquidity']]).all(axis=1)&out.liquidity.gt(0)
        out=out[valid].copy();key=re.sub(r'\s+','',str(q.benchmark or ''));key=key[:key.index('指数')+2] if '指数' in key else key;out['key']=key if key and key!='nan' else 'unknown:'+code
        record['valid_days']=len(out);record['status']='effective' if len(out) else 'insufficient_eligible_history';rows.append(out)
        if k%200==0:print('CATALOG',k,flush=True)
    panel=pd.concat(rows,ignore_index=True);panel.to_parquet(OUT/'all_product_daily.parquet',index=False);pd.DataFrame(audit).to_csv(OUT/'catalog_audit.csv',index=False)
    reps=panel.sort_values(['date','key','liquidity','code'],ascending=[True,True,False,True]).drop_duplicates(['date','key']);reps['side']=np.select([reps.z>=2,reps.z<=-2],['up','down'],default='ordinary_or_middle');reps['abnormal']=reps.z.abs()>=2;reps['ordinary']=reps.z.abs()<=1;reps['unexpected_activity']=reps.activity_u>2;reps['continuation']=np.sign(reps.z)*reps.market_adjusted;reps['position']=calendar.get_indexer(reps.date)
    events=reps[reps.abnormal].copy();keep=[]
    for key,g in events.sort_values('date').groupby('key'):
        last=-999
        for row in g.itertuples():
            if row.position-last>=5:keep.append(row.Index);last=row.position
    events=events.loc[keep];events.to_parquet(OUT/'declustered_events.parquet',index=False);reps.to_parquet(OUT/'benchmark_representatives.parquet',index=False)
    summary=dict(catalog=len(cat),effective_ETFs=panel.code.nunique(),benchmark_text_groups=reps.key.nunique(),first=str(panel.date.min().date()),last=str(panel.date.max().date()),days=reps.date.nunique(),representative_ETFs=reps.code.nunique(),declustered_events=len(events),mature_events=int(events.market_adjusted.notna().sum()),quote_cutoff=str(calendar.max().date()),exclusions=pd.DataFrame(audit).status.value_counts().to_dict())
    (OUT/'coverage.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    panel.groupby(panel.date.dt.year).agg(ETF=('code','nunique'),text_groups=('key','nunique'),days=('date','nunique'),product_days=('code','size')).to_csv(OUT/'coverage_yearly.csv');reps.groupby('date').agg(products=('code','size'),groups=('key','nunique'),abnormal_fraction=('abnormal','mean')).to_csv(OUT/'coverage_daily.csv')
    assert not reps.duplicated(['date','key']).any();assert (events.entry_date.dropna()>events.loc[events.entry_date.notna(),'date']).all()
    for _,g in events.groupby('key'):assert (g.sort_values('position').position.diff().dropna()>=5).all()
    (OUT/'checks.json').write_text(json.dumps(dict(lagged_regression_and_liquidity=True,no_future_outcome_filter_for_features=True,no_duplicate_group_per_day=True,five_session_event_cooldown=True,no_live_change=True),indent=2));print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
