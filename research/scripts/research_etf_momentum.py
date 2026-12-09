"""Fixed monthly ETF factor comparisons, preserving the original 13-proxy pool.

No fitting/tuning; signal at prior month end, entry/exit at following first-day closes.
"""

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
import numpy as np
import pandas as pd
from research_context import hac

ROOT=PROJECT_ROOT
OUT=ROOT/'research/results/research_etf_momentum_results'
RULES=['equal_all','low_vol','momentum60','momentum120','momentum_blend','trend_quality','lowvol_momentum']


def features(px):
    r=np.log(px/px.shift(1))
    m60=px.shift(5)/px.shift(60)-1;m120=px.shift(5)/px.shift(120)-1
    history_vol=r.shift(5).rolling(55,min_periods=55).std()
    return {'vol20':r.rolling(20,min_periods=20).std(),'momentum60':m60,'momentum120':m120,
            'trend_quality':np.log1p(m60)/history_vol.where(history_vol.gt(1e-8))/np.sqrt(55),
            'up_days_share':r.shift(5).gt(0).where(r.shift(5).notna()).rolling(55,min_periods=55).mean()}


def universe_audit():
    meta=pd.read_parquet(ROOT/'data/sector_etfs/metadata.parquet')
    meta.to_csv(OUT/'original_universe_metadata.csv',index=False,encoding='utf-8-sig')
    directory=ROOT/'data/etf_catalog_20261104'
    rows=[]
    for status in ['L','D','I']:
        path=directory/f'fund_{status}.parquet'
        if path.exists():
            a=pd.read_parquet(path);rows.append([status,len(a),int(a.name.fillna('').str.contains('ETF',case=False).sum())])
    pd.DataFrame(rows,columns=['fund_status','exchange_funds','etf_name_matches_not_verified_classification']).to_csv(OUT/'catalog_inventory.csv',index=False)
    assert meta.ts_code.nunique()==13
    return {'fixed_proxy_etfs':len(meta),'distinct_benchmark_strings':meta.benchmark.nunique(),
            'listing_dates':dict(zip(meta.ts_code,meta.list_date.astype(str))),
            'ETF_specific_catalog_permission':not (directory/'etf_basic_unavailable.txt').exists(),
            'limitations':['Fixed existing products, not a reconstructed full historical ETF universe',
                           'Benchmark strings are distinct; holdings overlap not independently measured',
                           'Medicine tracks CSI300 subset, auto CSI800 subset, liquor proxy actually tracks CSI alcohol index',
                           'Fund catalog includes delisted funds but price histories are not yet expanded to them']}


def scores(f,signal,codes):
    x=pd.DataFrame({name:frame.loc[signal,codes] for name,frame in f.items()})
    rank=x.rank(pct=True)
    x['low_vol']=-x.vol20
    x['momentum_blend']=(rank.momentum60+rank.momentum120)/2
    x['lowvol_momentum']=((1-rank.vol20)+x.momentum_blend)/2
    return x


def build():
    p=pd.read_parquet(ROOT/'data/sector_etfs/adjusted.parquet')
    dates=pd.DatetimeIndex(sorted(pd.read_parquet(ROOT/'data/benchmark.parquet').date.unique()))
    observed=p.pivot(index='date',columns='ts_code',values='adj_close').reindex(dates)
    px=observed.ffill(limit=5);f=features(px)
    old=pd.read_csv(ROOT/'research/results/research_monthly_results/monthly_cohorts.csv',parse_dates=['signal','entry','exit'])
    periods=old[old.strategy.eq('equal_all')&old.cost_bps.eq(5)].sort_values('entry')
    weights=pd.read_csv(ROOT/'research/results/research_monthly_results/monthly_weights.csv',parse_dates=['entry'])
    frames=[];panels=[];plans=[];coverage=[]
    for row in periods.itertuples():
        codes=weights[weights.entry.eq(row.entry)&weights.strategy.eq('equal_all')].etf.sort_values()
        s=scores(f,row.signal,codes).replace([np.inf,-np.inf],np.nan)
        s=s.dropna(subset=list(f));codes=s.index
        if len(codes)<6:raise RuntimeError('Insufficient common eligible pool; do not silently drop cohort')
        # This is a data validation assertion, not an endpoint-based eligibility screen.
        if not observed.loc[[row.entry,row.exit],codes].notna().all().all():
            raise RuntimeError('Missing actual entry/exit quote; account needs deferred-exit implementation')
        s['forward_return']=px.loc[row.exit,codes]/px.loc[row.entry,codes]-1
        s['signal']=row.signal;s['entry']=row.entry;s['exit']=row.exit
        panels.append(s.reset_index().rename(columns={'ts_code':'etf'}))
        coverage.append([row.signal,row.entry,row.exit,len(codes),len(weights[weights.entry.eq(row.entry)&weights.strategy.eq('equal_all')])])
        for rule in RULES:
            chosen=codes if rule=='equal_all' else s.sort_values([rule],ascending=False,kind='stable').index[:5]
            w=pd.Series(1/len(chosen),index=chosen)
            path=(px.loc[row.entry:row.exit,chosen]/px.loc[row.entry,chosen]).mul(w,axis=1).sum(axis=1)
            assert np.isclose(path.iloc[0],1.) and path.notna().all()
            returns=path.pct_change().fillna(0)
            frames.append(pd.DataFrame({'date':path.index,'gross_return':returns.to_numpy(),'strategy':rule}))
            for code in chosen:plans.append([rule,row.signal,row.entry,row.exit,code,w[code]])
    panel=pd.concat(panels,ignore_index=True);h=pd.DataFrame(plans,columns=['strategy','signal','entry','exit','etf','weight'])
    panel.to_parquet(OUT/'feature_panel.parquet',index=False);h.to_csv(OUT/'monthly_weights.csv',index=False)
    pd.DataFrame(coverage,columns=['signal','entry','exit','common_eligible','original_eligible']).to_csv(OUT/'pool_coverage.csv',index=False)
    j=len(px)//2;prefix=features(px.iloc[:j+1])
    for name in f:np.testing.assert_allclose(prefix[name].iloc[-1],f[name].iloc[j],equal_nan=True)
    return panel,h,pd.concat(frames,ignore_index=True),px


def evaluate(panel,h,paths):
    summary=[];monthly=[];daily=[]
    periods=h[['entry','exit']].drop_duplicates().sort_values('entry')
    for rule,g in paths.groupby('strategy'):
        gross=g.groupby('date').gross_return.apply(lambda v:float((1+v).prod()-1))
        legs=pd.Series(0,index=gross.index,dtype=int)
        for row in periods.itertuples():legs.loc[row.entry]+=1;legs.loc[row.exit]+=1
        # Each cohort has its own buy-and-hold drift; shared dates compound both fee legs.
        for cost in [0,5,10]:
            r=(1+gross)*(1-cost/1e4)**legs-1;wealth=(1+r).cumprod()
            years=(r.index[-1]-r.index[0]).days/365.25
            dd=(wealth/wealth.cummax().clip(lower=1)-1).min()
            summary.append([rule,cost,len(periods),wealth.iloc[-1]**(1/years)-1,r.std()*np.sqrt(252),dd,wealth.iloc[-1]])
            daily.append(pd.DataFrame({'date':r.index,'strategy':rule,'oneway_bps':cost,'return':r.to_numpy(),'wealth':wealth.to_numpy()}))
            compounded=1.
            for row in periods.itertuples():
                chosen=h[h.strategy.eq(rule)&h.entry.eq(row.entry)].set_index('etf').weight
                s=panel[panel.entry.eq(row.entry)].set_index('etf')
                value=float(s.forward_return.reindex(chosen.index).dot(chosen))
                net=(1+value)*(1-cost/1e4)**2-1
                monthly.append([rule,cost,row.entry,row.exit,net]);compounded*=1+net
            assert np.isclose(compounded,wealth.iloc[-1],rtol=1e-10)
    summary=pd.DataFrame(summary,columns=['strategy','oneway_bps','months','cagr','annual_vol','max_drawdown','wealth'])
    monthly=pd.DataFrame(monthly,columns=['strategy','oneway_bps','entry','exit','return'])
    summary.to_csv(OUT/'summary.csv',index=False);monthly.to_csv(OUT/'monthly_returns.csv',index=False)
    pd.concat(daily,ignore_index=True).to_parquet(OUT/'daily_ledger.parquet',index=False)
    paired=[];yearly=[]
    for cost,g in monthly.groupby('oneway_bps'):
        wide=g.pivot(index='entry',columns='strategy',values='return')
        for rule in RULES:
            for benchmark in ['equal_all','low_vol']:
                if rule==benchmark:continue
                diff=wide[rule]-wide[benchmark];v=diff.to_numpy();rng=np.random.default_rng(42);boot=[]
                for _ in range(2000):
                    start=rng.integers(0,len(v),int(np.ceil(len(v)/6)))
                    idx=((start[:,None]+np.arange(6))%len(v)).ravel()[:len(v)];boot.append(v[idx].mean())
                lo,hi=np.quantile(boot,[.025,.975])
                paired.append([rule,benchmark,cost,len(v),diff.mean(),hac(diff,lag=3),lo,hi])
                for year,a in diff.groupby(diff.index.year):yearly.append([rule,benchmark,cost,year,len(a),a.mean()])
    pd.DataFrame(paired,columns=['strategy','benchmark','oneway_bps','months','mean_monthly_active','hac_t','ci_low','ci_high']).to_csv(OUT/'paired_comparisons.csv',index=False)
    pd.DataFrame(yearly,columns=['strategy','benchmark','oneway_bps','year','months','mean_monthly_active']).to_csv(OUT/'yearly_comparisons.csv',index=False)
    records=[]
    for signal,g in panel.groupby('signal'):
        for name in ['vol20','momentum60','momentum120','trend_quality','up_days_share']:
            records.append([signal,name,g[name].corr(g.forward_return,method='spearman')])
    a=pd.DataFrame(records,columns=['signal','factor','ic']);a.to_csv(OUT/'factor_ic.csv',index=False)
    a.groupby('factor').agg(months=('ic','size'),mean_ic=('ic','mean'),hac_t=('ic',lambda v:hac(v,lag=3))).to_csv(OUT/'factor_summary.csv')
    print(summary[summary.oneway_bps.eq(5)].to_string(index=False),flush=True)


def main():
    OUT.mkdir(exist_ok=True);audit=universe_audit();panel,h,paths,px=build();evaluate(panel,h,paths)
    # Reconcile the established baseline exactly before drawing any factor conclusions.
    old=pd.read_csv(ROOT/'research/results/research_monthly_results/monthly_cohorts.csv',parse_dates=['entry'])
    new=pd.read_csv(OUT/'monthly_returns.csv',parse_dates=['entry'])
    for current,legacy in [('equal_all','equal_all'),('low_vol','low_vol5')]:
        a=new[new.strategy.eq(current)&new.oneway_bps.eq(5)].set_index('entry')['return']
        b=old[old.strategy.eq(legacy)&old.cost_bps.eq(5)].set_index('entry').net_ret
        np.testing.assert_allclose(a,b.reindex(a.index),atol=1e-12)
    audit.update({'start':str(h.entry.min().date()),'end':str(h.exit.max().date()),'months':h.entry.nunique(),
                  'features':'60/120-session momentum skips latest5; trend quality uses same55-session log-return / volatility; blend equal percentile ranks',
                  'execution':'prior month-end signal, first trading-day close buy, next month first trading-day close sell; full buy/sell even repeat ETF',
                  'checks':['prefix invariance','all actual entry/exit quotes present; no future quote filtering','daily/monthly compound reconciliation','old equal/lowvol cohort returns reproduced exactly'],
                  'limitations_extra':['Fixed13 survivor/product selection bias remains; no expanded historical pool claim',
                                       '81 reused historical months, no pristine holdout or multiple-test correction',
                                       'No execution orderbook, intraday limits, lot rounding, minimum commission or market impact model',
                                       'No model trained in this round; fixed factor ranks only']})
    (OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')

if __name__=='__main__':main()
