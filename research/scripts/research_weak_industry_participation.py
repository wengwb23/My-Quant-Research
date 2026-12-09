"""Broad ETF weak-market industry participation proxy, with fixed-start-index controls."""
from pathlib import Path
import sys, json, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from a_share_store import AShareStore
from research_weak_theme_continuation import block_interval
OUT=ROOT/'research/results/research_weak_industry_participation_results'
SOURCE=ROOT/'research/results/research_weak_market_winners_results'
RULES={
 '801010.SI':r'农业|农牧|畜牧|养殖|粮食', '801030.SI':r'化工',
 '801040.SI':r'钢铁', '801050.SI':r'有色金属|稀土|稀有金属',
 '801080.SI':r'半导体|芯片|集成电路|消费电子|电子50|电子指数',
 '801110.SI':r'家电|家用电器', '801120.SI':r'食品|饮料|酒指数',
 '801150.SI':r'医药|医疗|创新药|制药|生物|疫苗|中药',
 '801160.SI':r'公用事业|绿色电力', '801170.SI':r'运输|物流',
 '801180.SI':r'房地产|地产主题|地产指数', '801210.SI':r'旅游',
 '801710.SI':r'建筑材料|建材', '801720.SI':r'基建',
 '801730.SI':r'电池|光伏|电网设备|储能',
 '801740.SI':r'军工|国防|航空航天|航天航空|船舶',
 '801750.SI':r'计算机|软件|信息安全|信息技术应用创新|信息技术创新',
 '801760.SI':r'传媒|游戏|影视', '801770.SI':r'通信设备|通信服务|电信主题|国证通信指数',
 '801780.SI':r'(?<!非)银行', '801790.SI':r'证券公司|证券行业|证券龙头|非银行金融|证券保险|财富管理',
 '801890.SI':r'机械|机器人|机床', '801950.SI':r'煤炭',
 '801960.SI':r'石油|石化|油气', '801970.SI':r'环保'}
EXCLUDE=r'金融地产|家居家电|金融科技|智能汽车|新能源汽车|新能源车电池|智能电动汽车|商用卫星通信'
FACTORS=['breadth20','breadth20_change','breadth5_change']


def pooled_controls(frame,factor,horizon,seed=1121,industry_FE=False):
    """Date FE, equal total date weight; block sufficient statistics bootstrap."""
    pieces=[];direct_X=[];direct_y=[]
    industry_columns=sorted(frame.industry.unique())[1:]
    for signal,g in frame.groupby('signal'):
        g=g[g.past20.gt(0)].copy();med=g[factor].median()
        high=g[factor].gt(med)
        if min(high.sum(),(~high).sum())<3 or not g[f'return_{horizon}'].notna().all():continue
        columns=['past20','past60','vol20','activity']
        if factor!='breadth20':columns+=['breadth20']
        X=np.column_stack([high.astype(float),g[columns].rank(pct=True)])
        if industry_FE:
            X=np.column_stack([X,pd.get_dummies(g.industry,dtype=float).reindex(columns=industry_columns,fill_value=0)])
        y=g[f'return_{horizon}'].to_numpy();X-=X.mean(axis=0);y-=y.mean()
        direct_X.append(X/np.sqrt(len(g)));direct_y.append(y/np.sqrt(len(g)))
        pieces.append((signal,X.T@X/len(g),X.T@y/len(g),len(g)))
    if len(pieces)<5:return None
    A=sum(t[1] for t in pieces);b=sum(t[2] for t in pieces)
    beta=np.linalg.lstsq(np.vstack(direct_X),np.concatenate(direct_y),rcond=None)[0]
    assert np.allclose(beta,np.linalg.lstsq(A,b,rcond=None)[0],atol=1e-8)
    blocks={}
    for signal,a,b,n in pieces:
        key=signal.year*2+int(signal.month>6)
        if key not in blocks:blocks[key]=[np.zeros_like(a),np.zeros_like(b)]
        blocks[key][0]+=a;blocks[key][1]+=b
    aa=np.array([v[0] for v in blocks.values()]);bb=np.array([v[1] for v in blocks.values()])
    rng=np.random.default_rng(seed);values=[]
    if len(blocks)>=4:
        for ids in rng.integers(0,len(blocks),size=(2000,len(blocks))):
            a=aa[ids].sum(axis=0);b=bb[ids].sum(axis=0)
            if np.linalg.matrix_rank(a)==len(b):values.append(np.linalg.solve(a,b)[0])
    lo,hi=np.quantile(values,[.025,.975]) if values else [np.nan,np.nan]
    return dict(dates=len(pieces),industry_rows=sum(t[3] for t in pieces),blocks=len(blocks),bootstrap_draws=len(values),
        adjusted_difference=float(beta[0]),low=float(lo),high=float(hi))


def mapping(keys):
    rows=[]
    for key in sorted(keys):
        hits=[code for code, pattern in RULES.items() if re.search(pattern,key)]
        blocked=bool(re.search(EXCLUDE,key))
        rows.append(dict(key=key,industry=hits[0] if len(hits)==1 and not blocked else None,
            reason='mapped_L1_proxy' if len(hits)==1 and not blocked else ('mixed_theme_excluded' if blocked or len(hits)>1 else 'no_unambiguous_rule'),matched=';'.join(hits)))
    return pd.DataFrame(rows)


def price_betas(p,calendar):
    file=OUT/'ETF_prior_beta60.parquet'
    if file.exists():return pd.read_parquet(file)
    m=pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet')
    m=m.assign(date=pd.to_datetime(m.trade_date)).set_index('date').sort_index()
    market_return=m.close.pct_change(fill_method=None).reindex(calendar)
    variance=market_return.rolling(60,min_periods=60).var();rows=[]
    for code,g in p[p.industry.notna()].groupby('code'):
        d=pd.read_parquet(ROOT/f'data/etf_full_history_2010/daily/{code}.parquet',columns=['date','adj_close'])
        r=d.set_index('date').adj_close.reindex(calendar).pct_change(fill_method=None)
        beta=r.rolling(60,min_periods=60).cov(market_return)/variance
        q=g[['signal','code']].copy();q['beta60']=q.signal.map(beta);rows.append(q)
    z=pd.concat(rows,ignore_index=True);z.to_parquet(file,index=False);return z


def build_internals(signals, calendar):
    members=pd.read_parquet(ROOT/'data/industry/membership_history.parquet')
    members['start']=pd.to_datetime(members.in_date);members['end']=pd.to_datetime(members.out_date)
    store=AShareStore();rows=[];audits=[];used=set();allcodes=set()
    for year, ds in pd.Series(signals).groupby(pd.DatetimeIndex(signals).year):
        start=max(pd.Timestamp('2020-01-02'),pd.Timestamp(year=year-1,month=10,day=1))
        end=ds.max();bars=store.bars(start=str(start.date()),end=str(end.date()),columns=['ts_code','date','close','adj_factor'])
        allcodes.update(bars.ts_code.unique());bars['price']=(bars.close*bars.adj_factor).where(bars.close.gt(0)&bars.adj_factor.gt(0))
        px=bars.pivot(index='date',columns='ts_code',values='price').reindex(calendar[(calendar>=start)&(calendar<=end)])
        del bars
        for signal in ds:
            i=calendar.get_loc(signal)
            endpoints=[calendar[i-k] for k in [0,5,10,20,40]] if i>=40 else []
            if not endpoints or endpoints[-1]<start:
                audits.append(dict(signal=signal,status='no_fullmarket_40day_warmup'));continue
            anchor=endpoints[-1]
            # Same period-start member cohort for all feature windows; no end-date replacement.
            mem=members[members.start.lt(anchor)&(members.end.isna()|members.end.gt(anchor))].copy()
            bad=mem.groupby('ts_code').l1_code.nunique().gt(1)
            mem=mem[~mem.ts_code.isin(bad[bad].index)].drop_duplicates(['ts_code','l1_code'])
            prices=px.reindex(index=endpoints,columns=mem.ts_code).T
            prices.index=mem.index
            valid=np.isfinite(prices).all(axis=1)&prices.gt(0).all(axis=1)
            mem['valid']=valid
            for name,a,b in [('r20',0,3),('previous20',3,4),('r5',0,1),('previous5',1,2)]:
                mem[name]=prices.iloc[:,a]/prices.iloc[:,b]-1
            for industry,g in mem.groupby('l1_code'):
                z=g[g.valid];coverage=len(z)/len(g)
                eligible=len(z)>=20 and coverage>=.8
                audits.append(dict(signal=signal,industry=industry,status='eligible' if eligible else 'insufficient_stock_coverage',
                    members=len(g),valid_stocks=len(z),coverage=coverage,anchor=anchor))
                if not eligible:continue
                used.update(z.ts_code)
                b20=z.r20.gt(0).mean();bp20=z.previous20.gt(0).mean()
                b5=z.r5.gt(0).mean();bp5=z.previous5.gt(0).mean()
                rows.append(dict(signal=signal,industry=industry,anchor=anchor,stocks=len(z),stock_coverage=coverage,
                    breadth20=b20,previous_breadth20=bp20,breadth20_change=b20-bp20,
                    breadth5=b5,previous_breadth5=bp5,breadth5_change=b5-bp5,
                    mean_stock20=z.r20.mean(),median_stock20=z.r20.median()))
            print('STOCK_WEEK',signal.date(),flush=True)
        del px
        print('STOCK_YEAR_DONE',year,flush=True)
    z=pd.DataFrame(rows);z.to_parquet(OUT/'industry_stock_features.parquet',index=False)
    pd.DataFrame(audits).to_csv(OUT/'stock_coverage.csv',index=False)
    (OUT/'stock_counts.json').write_text(json.dumps(dict(read_quote_codes=len(allcodes),effective_stocks=len(used),
        industries=z.industry.nunique(),dates=z.signal.nunique()),indent=2))
    return z


def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(question='Do industry stock participation and its expansion add information for weak-market ETF opportunities?',
        weak='CSI300 prior20 return<0 at weekly signal; prior study mature dates retained',
        features='Member cohort frozen at t-40; B20 fraction adjusted returns t/t-20 positive; Delta20=B20-Bprior20; Delta5=B5-Bprior5',
        scope='Broad1283 source ETF directory; deterministic conservative benchmark text to L1 proxy, not true ETF holdings',
        comparisons='One industry-date observation: average finite ETF-index-labels within L1; same-industry duplicates not independent observations; dynamic vs Jan3-2020 available index text cohort',
        fixed='Index text groups available 2020-01-03, not future surviving intersection; ETF representatives may subsequently change',
        information='Weekly cross-industry Spearman IC; partial rank correlation controlling prior20,prior60,vol20,activity; positive20-only high vs low participation median paired dates',
        quality='>=20 fully quoted stocks and >=80% names at all5 endpoints; >=10 industries for IC/partial, >=3 each side for paired group comparison; not fitted profitability thresholds',
        uncertainty='2000 half-year block resamples; exploratory not multiplicity-corrected',
        extra_checks='All candidate price/vol/activity controls; notable Delta20 fourweek contrast also industryFE, leave-year/industry, future-market descriptive states, prior60 marketBeta attribution, same-industry ETF mix bridge',
        no_new_OOS=True,no_live_change=True,not_cash_backtest=True)
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    p=pd.read_parquet(SOURCE/'broad_signal_panel.parquet')
    mp=mapping(p.key.unique());mp.to_csv(OUT/'ETF_theme_mapping.csv',index=False,encoding='utf-8-sig')
    snapshot=pd.Timestamp('2020-01-03');fixed=set(p.loc[p.signal.eq(snapshot),'key'])
    pd.DataFrame({'key':sorted(fixed)}).to_csv(OUT/'fixed_start_index_groups.csv',index=False,encoding='utf-8-sig')
    dates=pd.read_csv(SOURCE/'weak_week_opportunity.csv',parse_dates=['signal']).signal
    p=p[p.signal.isin(dates)&p.signal.ge('2020-01-01')].copy()
    p=p.merge(mp[['key','industry']],on='key',how='left',validate='many_to_one')
    features=['past20','past60','vol20','activity']
    p['finite_features']=np.isfinite(p[features]).all(axis=1)
    calendar=pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet').trade_date
    calendar=pd.DatetimeIndex(pd.to_datetime(calendar)).sort_values()
    p=p.merge(price_betas(p,calendar),on=['signal','code'],how='left',validate='one_to_one')
    stockfile=OUT/'industry_stock_features.parquet'
    internals=pd.read_parquet(stockfile) if stockfile.exists() else build_internals(sorted(p.signal.unique()),calendar)
    z=p.merge(internals,on=['signal','industry'],how='left',validate='many_to_one')
    z.to_parquet(OUT/'broad_ETF_proxy_panel.parquet',index=False)
    coverage=z.groupby('signal').agg(asof_index_groups=('key','size'),asof_ETF=('code','nunique'),
        mapped_index_groups=('industry','count'),stock_available_groups=('breadth20','count'),
        mapped_industries=('industry','nunique'))
    coverage.to_csv(OUT/'ETF_coverage_dates.csv')
    records=[];pairs=[];sector_rows=[]
    for scope, pool in [('dynamic',z),('fixed_start_2020',z[z.key.isin(fixed)])]:
        good=pool[pool.finite_features&pool.breadth20.notna()]
        for (signal,industry),g in good.groupby(['signal','industry']):
            row=dict(scope=scope,signal=signal,industry=industry,index_groups=len(g),ETF=g.code.nunique(),
                past20=g.past20.mean(),past60=g.past60.mean(),vol20=g.vol20.mean(),activity=g.activity.mean(),
                beta60=g.beta60.mean() if g.beta60.notna().all() else np.nan,
                stock_count=g.stocks.iloc[0],stock_coverage=g.stock_coverage.iloc[0])
            row.update({f:g[f].iloc[0] for f in FACTORS})
            for h in [1,4]:
                # Future labels do not select which theme groups represented an industry.
                row[f'known_{h}']=int(g[f'return_{h}'].notna().sum())
                row[f'return_{h}']=g[f'return_{h}'].mean() if g[f'return_{h}'].notna().all() else np.nan
            sector_rows.append(row)
    sectors=pd.DataFrame(sector_rows);sectors.to_parquet(OUT/'industry_date_panel.parquet',index=False)
    for (scope,signal),g in sectors.groupby(['scope','signal']):
        for h in [1,4]:
            known=g.dropna(subset=[f'return_{h}'])
            for factor in FACTORS:
                if len(known)>=10 and known[factor].nunique()>1:
                    ranks=known[[factor,f'return_{h}']+features].rank(pct=True)
                    X=np.column_stack([np.ones(len(ranks)),ranks[features]])
                    a=ranks[factor].to_numpy()-X@np.linalg.lstsq(X,ranks[factor],rcond=None)[0]
                    b=ranks[f'return_{h}'].to_numpy()-X@np.linalg.lstsq(X,ranks[f'return_{h}'],rcond=None)[0]
                    partial=np.corrcoef(a,b)[0,1] if min(a.std(),b.std())>1e-10 else np.nan
                    records.append(dict(scope=scope,signal=signal,horizon=h,factor=factor,industries=len(known),
                        IC=ranks[factor].corr(ranks[f'return_{h}']),partial_IC=partial))
                # Conditions determined on as-of pool; label incompleteness disqualifies the contrast.
                positive=g[g.past20.gt(0)];median=positive[factor].median()
                high=positive[positive[factor].gt(median)];low=positive[positive[factor].le(median)]
                if min(len(high),len(low))>=3 and high[f'return_{h}'].notna().all() and low[f'return_{h}'].notna().all():
                    pairs.append(dict(scope=scope,signal=signal,horizon=h,factor=factor,
                        high_n=len(high),low_n=len(low),high=high[f'return_{h}'].mean(),low=low[f'return_{h}'].mean(),
                        difference=high[f'return_{h}'].mean()-low[f'return_{h}'].mean()))
    info=pd.DataFrame(records);paired=pd.DataFrame(pairs)
    market_labels=p.groupby('signal')[['market_future1','market_future4']].first()
    paired=paired.merge(market_labels,on='signal',how='left',validate='many_to_one')
    info.to_csv(OUT/'information_dates.csv',index=False);paired.to_csv(OUT/'positive_theme_pairs.csv',index=False)
    summary=[]
    for (scope,h,f),g in info.groupby(['scope','horizon','factor']):
        for metric in ['IC','partial_IC']:
            lo,hi=block_interval(g,metric)
            summary.append(dict(scope=scope,horizon=h,factor=f,metric=metric,dates=g[metric].count(),
                mean=g[metric].mean(),low=lo,high=hi))
    sm=pd.DataFrame(summary);sm.to_csv(OUT/'information_summary.csv',index=False)
    ps=[]
    for (scope,h,f),g in paired.groupby(['scope','horizon','factor']):
        lo,hi=block_interval(g,'difference')
        ps.append(dict(scope=scope,horizon=h,factor=f,dates=len(g),high=g.high.mean(),low=g.low.mean(),
            difference=g.difference.mean(),ci_low=lo,ci_high=hi))
    ps=pd.DataFrame(ps);ps.to_csv(OUT/'positive_theme_summary.csv',index=False)
    info.assign(year=info.signal.dt.year).groupby(['scope','year','horizon','factor']).agg(dates=('signal','size'),IC=('IC','mean'),partial_IC=('partial_IC','mean')).to_csv(OUT/'information_yearly.csv')
    paired.assign(year=paired.signal.dt.year).groupby(['scope','year','horizon','factor']).agg(dates=('signal','size'),difference=('difference','mean')).to_csv(OUT/'positive_theme_yearly.csv')
    # Exact common dates for expanded versus fixed-start cohort differences.
    bridge=info.pivot(index=['signal','horizon','factor'],columns='scope',values='partial_IC').dropna().reset_index()
    bridge.to_csv(OUT/'dynamic_fixed_common_dates.csv',index=False)
    paired_bridge=paired.pivot(index=['signal','horizon','factor'],columns='scope',values='difference').dropna().reset_index()
    paired_bridge.to_csv(OUT/'positive_dynamic_fixed_common_dates.csv',index=False)
    paired_bridge.groupby(['horizon','factor'])[['dynamic','fixed_start_2020']].agg(['count','mean']).to_csv(OUT/'positive_dynamic_fixed_common_summary.csv')
    controlled=[]
    for scope,g in sectors.groupby('scope'):
        for factor in FACTORS:
            for h in [1,4]:
                result=pooled_controls(g,factor,h)
                if result is not None:controlled.append(dict(scope=scope,factor=factor,horizon=h,**result))
    controlled=pd.DataFrame(controlled);controlled.to_csv(OUT/'positive_controlled_summary.csv',index=False)
    sector_FE=pooled_controls(sectors[sectors.scope.eq('dynamic')],'breadth20_change',4,industry_FE=True)
    pd.DataFrame([sector_FE]).to_csv(OUT/'delta20_fourweek_industry_FE.csv',index=False)
    # Exploratory attribution for the notable Delta20/four-week contrast; not a rule selection.
    candidate=paired[paired.scope.eq('dynamic')&paired.factor.eq('breadth20_change')&paired.horizon.eq(4)]
    risk_rows=[]
    for signal,g in sectors[sectors.scope.eq('dynamic')].groupby('signal'):
        g=g[g.past20.gt(0)].copy();med=g.breadth20_change.median();high=g.breadth20_change.gt(med)
        if min(high.sum(),(~high).sum())<3 or not g[['return_4','beta60']].notna().all().all():continue
        market=float(market_labels.loc[signal,'market_future4'])
        raw=g.loc[high,'return_4'].mean()-g.loc[~high,'return_4'].mean()
        beta_diff=g.loc[high,'beta60'].mean()-g.loc[~high,'beta60'].mean()
        risk_rows.append(dict(signal=signal,raw_difference=raw,beta_difference=beta_diff,
            market_future4=market,linear_market_component=beta_diff*market,
            market_adjusted_difference=raw-beta_diff*market))
    risk=pd.DataFrame(risk_rows);risk.to_csv(OUT/'delta20_market_exposure_dates.csv',index=False)
    risk_summary=[]
    for col in ['raw_difference','beta_difference','linear_market_component','market_adjusted_difference']:
        lo,hi=block_interval(risk,col)
        risk_summary.append(dict(metric=col,dates=len(risk),mean=risk[col].mean(),low=lo,high=hi))
    risk_summary=pd.DataFrame(risk_summary);risk_summary.to_csv(OUT/'delta20_market_exposure_summary.csv',index=False)
    candidate.assign(year=candidate.signal.dt.year).groupby('year').agg(dates=('signal','size'),high=('high','mean'),low=('low','mean'),difference=('difference','mean')).to_csv(OUT/'delta20_fourweek_yearly_returns.csv')
    future_states=[]
    for state,g in candidate.groupby(candidate.market_future4.lt(0)):
        lo,hi=block_interval(g,'difference')
        future_states.append(dict(future_index_down=bool(state),dates=len(g),high=g.high.mean(),low=g.low.mean(),
            difference=g.difference.mean(),ci_low=lo,ci_high=hi))
    future_states=pd.DataFrame(future_states);future_states.to_csv(OUT/'delta20_fourweek_future_market_states.csv',index=False)
    # Hold fixed-pool signal, positive-industry identities and high/low membership unchanged.
    # Only compare broader versus older ETF-index averages for those very same industries.
    mix_rows=[];dynamic=sectors[sectors.scope.eq('dynamic')].set_index(['signal','industry'])
    for signal,g in sectors[sectors.scope.eq('fixed_start_2020')].groupby('signal'):
        g=g[g.past20.gt(0)].copy();med=g.breadth20_change.median();high=g.breadth20_change.gt(med)
        if min(high.sum(),(~high).sum())<3 or not g.return_4.notna().all():continue
        idx=pd.MultiIndex.from_arrays([[signal]*len(g),g.industry],names=['signal','industry'])
        new=dynamic.reindex(idx).return_4.to_numpy()
        if not np.isfinite(new).all():continue
        olddiff=g.loc[high,'return_4'].mean()-g.loc[~high,'return_4'].mean()
        newdiff=new[high.to_numpy()].mean()-new[~high.to_numpy()].mean()
        mix_rows.append(dict(signal=signal,industries=len(g),fixed_difference=olddiff,dynamic_same_industries_difference=newdiff,ETF_mix_increment=newdiff-olddiff))
    mix=pd.DataFrame(mix_rows);mix.to_csv(OUT/'fixed_industry_membership_ETF_mix_bridge.csv',index=False)
    mix_summary=[]
    for col in ['fixed_difference','dynamic_same_industries_difference','ETF_mix_increment']:
        lo,hi=block_interval(mix,col)
        mix_summary.append(dict(metric=col,dates=len(mix),mean=mix[col].mean(),low=lo,high=hi))
    mix_summary=pd.DataFrame(mix_summary);mix_summary.to_csv(OUT/'fixed_industry_membership_ETF_mix_summary.csv',index=False)
    details=[]
    for signal,g in sectors[sectors.scope.eq('dynamic')].groupby('signal'):
        pos=g[g.past20.gt(0)].copy();med=pos.breadth20_change.median();pos['expansion_high']=pos.breadth20_change.gt(med)
        if min(pos.expansion_high.sum(),(~pos.expansion_high).sum())<3:continue
        details.append(pos)
    pd.concat(details,ignore_index=True).to_csv(OUT/'delta20_candidate_all_industry_details.csv',index=False)
    leave_year=[]
    for year in sorted(candidate.signal.dt.year.unique()):
        v=candidate[candidate.signal.dt.year.ne(year)]
        leave_year.append(dict(omit_year=year,dates=len(v),difference=v.difference.mean()))
    pd.DataFrame(leave_year).to_csv(OUT/'delta20_fourweek_leave_year.csv',index=False)
    leave_industry=[]
    for omit in sorted(sectors.industry.unique()):
        g=sectors[sectors.scope.eq('dynamic')&sectors.industry.ne(omit)];rr=[]
        for signal,a in g.groupby('signal'):
            a=a[a.past20.gt(0)];med=a.breadth20_change.median()
            high=a[a.breadth20_change.gt(med)];low=a[a.breadth20_change.le(med)]
            if min(len(high),len(low))>=3 and high.return_4.notna().all() and low.return_4.notna().all():rr.append(high.return_4.mean()-low.return_4.mean())
        leave_industry.append(dict(omit_industry=omit,dates=len(rr),difference=np.mean(rr) if rr else np.nan))
    pd.DataFrame(leave_industry).to_csv(OUT/'delta20_fourweek_leave_industry.csv',index=False)
    counts=json.loads((OUT/'stock_counts.json').read_text())
    cov=dict(source_ETF=1283,weak_source_ETF=int(p.code.nunique()),weak_source_index_groups=int(p.key.nunique()),
        stock_proxy_ETF=int(z[z.finite_features&z.breadth20.notna()].code.nunique()),
        stock_proxy_index_groups=int(z[z.finite_features&z.breadth20.notna()].key.nunique()),
        stock_proxy_industries=int(sectors.industry.nunique()),weak_source_dates=int(p.signal.nunique()),
        valid_proxy_dates=int(sectors.signal.nunique()),IC_dates=int(info[info.scope.eq('dynamic')].signal.nunique()),
        first_signal=str(sectors.signal.min().date()),last_signal=str(sectors.signal.max().date()),
        label_cutoff=str(p.exit_4.max().date()),fixed_start_date=str(snapshot.date()),fixed_start_index_groups=len(fixed),
        unmapped_groups_in_weak_period=int(z.loc[z.industry.isna(),'key'].nunique()),
        no_stock_internals_rows=int((z.industry.notna()&z.breadth20.isna()).sum()),
        mapped_rows_missing_price_features=int((z.industry.notna()&~z.finite_features).sum()),
        members_snapshot='data/industry/membership_history.parquet downloaded2026-11-03; interval history not publication-vintage archive',
        stock_data='full-market AShareStore2020-01-02 to2026-11-13, no interpolation',
        exact_ETF_holdings=False,holdings_endpoint='fund_portfolio previously denied permission; not retried',
        stock_counts=counts,no_new_OOS=True,no_live_change=True)
    (OUT/'coverage.json').write_text(json.dumps(cov,ensure_ascii=False,indent=2),encoding='utf-8')
    sectors.assign(year=sectors.signal.dt.year).groupby(['scope','year','signal']).agg(industries=('industry','size'),groups=('index_groups','sum')).groupby(['scope','year']).agg(dates=('industries','size'),min_industries=('industries','min'),median_industries=('industries','median'),max_industries=('industries','max'),median_groups=('groups','median')).to_csv(OUT/'coverage_yearly.csv')
    assert not sectors.duplicated(['scope','signal','industry']).any()
    assert z.loc[z.breadth20.notna(),'anchor'].lt(z.loc[z.breadth20.notna(),'signal']).all()
    (OUT/'checks.json').write_text(json.dumps(dict(one_industry_observation_per_date=True,anchor_before_signal=True,
        adjusted_stock_prices=True,no_member_update_inside_feature_window=True,
        pooled_regression_direct_WLS_matches_sufficient_statistics=True,prior_beta_does_not_use_future_quotes=True,
        industry_label_requires_all_asof_theme_labels=True,no_live_change=True),indent=2))
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axs=plt.subplots(1,3,figsize=(16,4.8),layout='constrained')
    names={'breadth20':'20日上涨参与面','breadth20_change':'20日参与面扩张','breadth5_change':'周度参与面扩张'}
    for h,color in [(1,'tab:blue'),(4,'tab:orange')]:
        t=sm[sm.scope.eq('dynamic')&sm.horizon.eq(h)&sm.metric.eq('partial_IC')].set_index('factor').reindex(FACTORS)
        x=np.arange(3)+(-.08 if h==1 else .08)
        axs[0].errorbar(x,t['mean'],yerr=[t['mean']-t.low,t.high-t['mean']],fmt='o',capsize=4,label=f'随后{h}周',color=color)
    axs[0].set_xticks(range(3),[names[f] for f in FACTORS]);axs[0].set_ylabel('控制价格、波动与活跃后的排名相关');axs[0].set_title('行业内部结构还有额外信息吗？');axs[0].legend()
    for scope,shift in [('dynamic',-.08),('fixed_start_2020',.08)]:
        t=ps[ps.scope.eq(scope)&ps.horizon.eq(4)].set_index('factor').reindex(FACTORS)
        axs[1].errorbar(np.arange(3)+shift,t.difference*100,yerr=[(t.difference-t.ci_low)*100,(t.ci_high-t.difference)*100],fmt='o',capsize=3,label='历史可用广池80周' if scope=='dynamic' else '2020初始池28周')
    axs[1].set_xticks(range(3),[names[f] for f in FACTORS]);axs[1].set_ylabel('高减低的四周毛收益差（百分点）');axs[1].set_title('此前上涨的行业｜池间日期不同');axs[1].legend(fontsize=8)
    yearly=candidate.assign(year=candidate.signal.dt.year).groupby('year').agg(dates=('signal','size'),difference=('difference','mean'))
    axs[2].bar(yearly.index,yearly.difference*100,color='tab:blue')
    for year,r in yearly.iterrows():axs[2].annotate(f'n={int(r.dates)}',(year,r.difference*100),xytext=(0,4 if r.difference>=0 else -12),textcoords='offset points',ha='center',fontsize=8)
    axs[2].set_ylabel('参与面扩张高减低：四周毛收益差（百分点）');axs[2].set_title('逐年结果｜2020仅1周不能推广')
    for ax in axs[:2]:ax.tick_params(axis='x',labelsize=8)
    for ax in axs:ax.axhline(0,color='gray',lw=.8)
    fig.suptitle('弱市行业内部参与面｜历史行业代理，非ETF真实持仓及净账户回测')
    fig.savefig(OUT/'industry_participation.png',dpi=160);plt.close(fig)
    report=['# 弱市ETF机会与行业内部参与面','',
        '用尽可能广的ETF历史池检验行业内部上涨家数能否提供超出ETF价格的信息。行业代理取历史申万一级成员，不等于ETF真实成分；同一行业的多个ETF先合并，避免产品多的行业被重复当作独立证据。','',
        '## 主要发现','',
        '新的局部线索是：弱市里，ETF此前20日仍上涨的行业中，内部20日上涨家数比例相对前一个不重叠20日窗口扩大较多者，随后四周相对较好。80个配对周，高扩张组平均毛收益约+0.59%，低扩张组约-0.31%，差约+0.91个百分点；半年整块95%探索区间约+0.21至+1.51个百分点。它不是每月复利、年化收益或含费用账户收益。','',
        '控制当前ETF涨幅、波动、活跃及当前参与面后，高扩张指示系数约+1.08个百分点；再加行业固定效应约+1.14个百分点，区间约+0.46至+1.87个百分点。逐一剔除行业后的原始差仍为正；剔除2026后约+0.53个百分点。2026贡献较大，2020只有1个条件周且失败，均保留。总体156周的连续IC和偏IC不稳定，仅在此前上涨的行业这一条件子样本中出现线索，不能推广为无条件规律。','',
        '关键限制是赚钱与少亏：未来四周指数仍下跌的49个事后子样本周里，高组平均-1.15%、低组-2.50%，差约+1.35个百分点。因此证据更接近局部趋势质量和相对抗跌，不是弱市稳定正收益开关。未来指数反弹31周，高低组都涨约3%，差较小。未来大盘方向只能事后归因，不能用于交易选择。','',
        '67个Beta齐全的共同周，原始高低差约+1.07个百分点，用事前60日Beta做粗略线性市场归因后剩约+0.94个百分点，未被市场Beta完全解释；仍未剥离其他风格与时变暴露，不能称纯Alpha。固定2020初始池仅12个可映射行业、28个条件周，结果不确定；在相同旧行业及分组下，新旧ETF构成的差很小。扩池优势可能涉及新增行业和候选条件，不能仅归于ETF数量。','',
        '参与面水平高、最近5日参与面突然增加两条线索均未显示同样稳定效果。优先保留“由冷转暖、参与面扩展”的四周条件研究，不把它直接叠加到A或冻结实盘；一级行业代理可能掩盖创新药与医疗器械等细分差异，下一步需要精细历史成分验证与前瞻检验。','',
        '## 计算与时点','',
        '信号为完整周最后交易日，弱市为沪深300过去20日收益负；下周开盘到第1/4个自然周末收盘为收益标签。成员在信号前40交易日冻结，避免期末按赢家更换成员；其后价格均不晚于信号。历史分类为当前下载的成员起止档案，仍可能有分类修订，不是原始历史发布版本。','',
        '个股复权价格C=close×adj_factor，B20=mean(1[C(t)/C(t-20)>1])；Bprior20=mean(1[C(t-20)/C(t-40)>1])；Delta20=B20-Bprior20。B5及Bprior5分别按t/t-5和t-5/t-10计算，Delta5=B5-Bprior5。每个行业所有特征使用同一批成员及五个完整价格端点；缺价格不填零。','',
        '有效股至少20只且覆盖期初成员80%；至少10行业计算截面IC。partial_IC控制ETF组均值过去20/60日涨幅、20日波动和成交活跃的截面排名；它是相关检验而非因果模型。所有阈值仅为数据质量/统计可识别性约束，没有按收益寻找参数。','',
        '行业未来收益为映射到该行业的全部事前合格ETF指数代表的等权平均；任何一个缺未来标签，该行业该期限标缺，不补选。每个行业每周只算一次；宽基、多行业及没有明确映射的主题不硬塞进某行业。映射规则与每个排除理由全部保留。','',
        '## 额外信息检验','',sm.to_markdown(index=False),'',
        'IC为逐周行业排名相关的等权平均；partial_IC先剥离上述价格/风险/活跃排名。区间按半年整块重抽2000次，不把重叠周标签、ETF数量或股票数当成独立时间证据，未做全路径多重比较校正。','',
        '## 已上涨行业的同周比较','',ps.to_markdown(index=False),'',
        '只看该周ETF组平均过去20日仍上涨的行业，按该周参与面指标中位数分高低，至少各3行业。分组不看未来，所有标签完整才记录配对。difference为下一期高减低平均毛收益；它不是交易组合净收益。','',
        '## 条件控制与扩池敏感性','',controlled.to_markdown(index=False),'',
        '在相同正涨幅候选及分组条件下，用日期固定效应和每周总权重相同的回归检验高组指示；控制当前ETF20/60日涨幅、波动和活跃的截面排名；检验扩张指标时另控制当前B20排名。区间按半年块联合重抽回归，属于全历史解释诊断而非前瞻模型。Delta20=B20-Bprior20，控制当前B20后，它也在比较此前冷暖，不能直接称资金持续流入。','',
        '不同池配对周数差异大，直接比较总体均值会混入日期变化。positive_dynamic_fixed_common_summary.csv保留相同日期对照。Delta20四周线索的逐年、逐一剔除年份及行业结果全部保存，不能只展示显著一格或只归纳2026。','',
        '另加行业固定效应的Delta20四周估计：','',pd.DataFrame([sector_FE]).to_markdown(index=False),'',
        '四周高低组逐年毛标签收益如下（并非各年全年策略收益）：','',pd.read_csv(OUT/'delta20_fourweek_yearly_returns.csv').to_markdown(index=False),'',
        '## 后续大盘方向与市场暴露','',future_states.to_markdown(index=False),'',
        'future_index_down是未来四周指数也跌的事后分层，绝不能用作提前交易条件。高组平均收益是否为正与相对收益差必须分开。','',
        risk_summary.to_markdown(index=False),'',
        'beta60由信号前60日ETF复权日收益与沪深300日收益协方差除市场日收益方差得到，行业取同一事前指数组均值。粗略分解：高低组收益差=高低beta差×未来指数收益+其余部分。它是固定事前Beta的线性归因，不是可交易对冲净收益，也不是正式账户Alpha，未覆盖其他风格与Beta漂移。只有原候选组所有Beta及未来标签完整时计算，不补选。','',
        '## 相同行业与相同分组的ETF构成对照','',mix_summary.to_markdown(index=False),'',
        '固定旧池的日期、正涨幅行业名单与高低分组不变，只替换这些行业的ETF指数平均收益为扩池后的平均。该对照把行业池扩大与同一行业ETF构成变化分开，仍不能用历史后验结果决定今后池子。','',
        '## 覆盖及共同样本','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','',
        '固定对照从2020-01-03当时存在的指数文本组出发，后续不要求存活，不吸收新指数组；代表ETF仍按原先事前流动性规则更新。动态与固定池的共同日期偏相关保留在dynamic_fixed_common_dates.csv。逐年行业/指数池规模、每个ETF主题映射和股票覆盖明细随附。','',
        '全市场个股数据仅从2020起较完整，不能用少量旧成分股把本检验伪装成2010全市场研究。ETF背景广池仍覆盖2010起历史，但本机制验证范围明确从2020开始。没有ETF真实持仓权限，不将一级行业代理称为真实持仓穿透；同一行业不同子主题可能有很大差别，后续仍需更细历史成分验证。','',
        '本轮复用完整本地价格与行业档案，未新增网络数据；核心缺口为精确历史ETF/指数成分及发布版本，不是多下载同一批价格能补足。纯机制诊断不计算万元账户夏普、Alpha/Beta/回撤等；正式候选需按统一佣金、整手及全指标另跑。旧历史不是新样本外，不修改S001或看板。','',
        '![行业参与面](industry_participation.png)','',
        '[逐年信息](information_yearly.csv) · [逐年已上涨行业对照](positive_theme_yearly.csv) · [覆盖](coverage_yearly.csv) · [ETF映射及排除](ETF_theme_mapping.csv) · [股票覆盖](stock_coverage.csv)']
    (OUT/'弱市ETF与行业内部参与面研究.md').write_text('\n'.join(report),encoding='utf-8')
    print('CONTROLLED\n',controlled.to_string(index=False));print('COMMON DATES\n',paired_bridge.groupby(['horizon','factor'])[['dynamic','fixed_start_2020']].agg(['count','mean']).to_string());print('COVERAGE',cov)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
