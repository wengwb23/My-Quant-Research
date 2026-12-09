"""Module and breadth diagnostics. Gross returns isolate signals, not account performance."""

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

import numpy as np
import pandas as pd
import statsmodels.api as sm
from research_etf_extended_history import ROOT,DATA,OUT as HISTORY,CATEGORIES
from etf_strategy_weights import RANK_WEIGHTS_5

OUT=ROOT/'research/results/research_etf_mechanism_results'


def main():
    z=pd.read_parquet(ROOT/'research/results/research_etf_broad_validation_results/feature_panel.parquet')
    meta=pd.read_parquet(DATA/'selected_metadata.parquet').set_index('ts_code')
    foreign=(meta.name.fillna('')+' '+meta.benchmark.fillna('')).str.contains(
        'QDII|中韩|韩国|韩交所|沪港深|恒生|香港|港股|跨境',case=False)
    z=z[z.category.isin(CATEGORIES)&~z.code.isin(meta.index[foreign])]
    p=pd.read_parquet(DATA/'research_ready.parquet',columns=['date','ts_code','adj_close'])
    px=p.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
    audit=pd.read_parquet(HISTORY/'monthly.parquet').query("status=='ok'")
    rows=[]
    exposures=[]
    for record in audit.itertuples():
        t=record.signal
        b=z[z.signal.eq(t)].sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('category').set_index('code')
        x=px.loc[:t]; now=x.iloc[-1]/x.iloc[-21]-1; prev=x.iloc[-21]/x.iloc[-41]-1
        adj=b.resid_ret20
        older=prev[b.index]-b.beta_market*prev['510300.SH']-b.beta_size*(prev['510500.SH']-prev['510300.SH'])
        raw_flag=now[b.index].gt(now[b.index].median())&prev[b.index].gt(prev[b.index].median())
        adj_flag=adj.gt(adj.median())&older.gt(older.median())
        low=b.assign(score=-b.vol20).sort_values(['score','vol20','code'],ascending=[False,True,True])
        def ranked(score,flag=None):
            order=b.assign(score=score).sort_values(['score','vol20','code'],ascending=[False,True,True])
            if flag is not None:
                order=pd.concat([order.loc[flag.reindex(order.index)],low.loc[~flag.reindex(low.index)]])
            return order.head(5)
        selected={'lowvol':low.head(5),'raw':ranked(now[b.index]),'adjusted':ranked(adj),
                  'raw_persistent':ranked(now[b.index],raw_flag),'adjusted_persistent':ranked(adj,adj_flag)}
        record_row=dict(signal=t,entry=record.entry,breadth=record.breadth,
                        market20=now['510300.SH'],size20=now['510500.SH']-now['510300.SH'],
                        market_vol=x['510300.SH'].pct_change().tail(20).std(),n=len(b))
        for key,chosen in selected.items():
            record_row[key]=chosen.forward_return.mean(skipna=False)
            exposures.append(dict(entry=record.entry,rule=key,beta_market=chosen.beta_market.mean(),
                                  beta_size=chosen.beta_size.mean(),vol20=chosen.vol20.mean(),
                                  raw20=now[chosen.index].mean()))
        for base in ('raw','adjusted','raw_persistent','adjusted_persistent'):
            record_row['switch_'+base]=record_row[base] if record.breadth>=.7 else record_row['lowvol']
        record_row['switch_tilt']=(selected['adjusted_persistent'].forward_return.dot(RANK_WEIGHTS_5)
                                  if record.breadth>=.7 else record_row['lowvol'])
        assert np.isclose(record_row['switch_adjusted_persistent'],record.adjusted_switch)
        record_row['active']=record_row['adjusted_persistent']-record_row['lowvol']
        rows.append(record_row)
    result=pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    result.to_parquet(OUT/'monthly.parquet',index=False)
    pd.DataFrame(exposures).to_parquet(OUT/'exposure_proxies.parquet',index=False)
    recent=result[result.entry.dt.year.ge(2020)].copy()
    recent['breadth_bin']=pd.cut(recent.breadth,[-.001,.2,.4,.6,.8,1.001])
    grouped=recent.groupby('breadth_bin',observed=True).agg(months=('active','size'),mean_active=('active','mean'),
                    median_active=('active','median'),market20=('market20','mean'))
    grouped.to_csv(OUT/'breadth_bins.csv')
    print('BINS',grouped.round(4).to_string())
    print('CORRELATION',recent[['breadth','market20','size20']].corr().round(3).to_string())
    regressions=[]
    for sample,g in [('early',result[result.entry.dt.year.lt(2020)]),('recent',recent),
                     ('recent_before2023',recent[recent.entry.dt.year.lt(2023)]),
                     ('recent_2023on',recent[recent.entry.dt.year.ge(2023)])]:
        for label,columns in [('breadth',['breadth']),('controls',['market20','size20','market_vol']),
                              ('both',['breadth','market20','size20','market_vol'])]:
            fit=sm.OLS(g.active,sm.add_constant(g[columns])).fit(cov_type='HAC',cov_kwds={'maxlags':3})
            for name in fit.params.index:
                regressions.append(dict(sample=sample,model=label,term=name,coefficient=fit.params[name],
                   t=fit.tvalues[name],r2=fit.rsquared,n=len(g)))
    reg=pd.DataFrame(regressions);reg.to_csv(OUT/'breadth_regressions.csv',index=False)
    print(reg[reg.term.eq('breadth')].round(4).to_string(index=False))
    for label,g in [('early',result[result.entry.dt.year.lt(2020)]),('recent',recent)]:
        for first,second in [('raw','lowvol'),('adjusted','raw'),('raw_persistent','raw'),
            ('adjusted_persistent','adjusted'),('switch_raw','raw'),
            ('switch_adjusted','adjusted'),('switch_adjusted_persistent','adjusted_persistent'),
            ('switch_adjusted_persistent','switch_raw_persistent'),('switch_tilt','switch_adjusted_persistent')]:
            print(label,first,'minus',second,round(100*(g[first]-g[second]).mean(),4))
    print(pd.DataFrame(exposures).query("entry>='2020-01-01'").groupby('rule')[['beta_market','beta_size','vol20']].mean().round(4).to_string())


if __name__=='__main__':
    main()
