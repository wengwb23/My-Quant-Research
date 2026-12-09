"""Market-vs-size ablation and comparable market-return state rules."""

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
import numpy as np
import pandas as pd
import statsmodels.api as sm
from research_etf_extended_history import ROOT, DATA, OUT as HISTORY, CATEGORIES
from research_context import hac

OUT=ROOT/'research/results/research_etf_mechanism_deep_results'


def main():
    OUT.mkdir(exist_ok=True)
    panel=pd.read_parquet(ROOT/'research/results/research_etf_broad_validation_results/feature_panel.parquet')
    meta=pd.read_parquet(DATA/'selected_metadata.parquet').set_index('ts_code')
    foreign=(meta.name.fillna('')+' '+meta.benchmark.fillna('')).str.contains(
        'QDII|中韩|韩国|韩交所|沪港深|恒生|香港|港股|跨境',case=False)
    panel=panel[panel.category.isin(CATEGORIES)&~panel.code.isin(meta.index[foreign])]
    prices=pd.read_parquet(DATA/'research_ready.parquet',columns=['date','ts_code','adj_close'])
    px=prices.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
    returns=px.pct_change(fill_method=None)
    periods=pd.read_parquet(HISTORY/'monthly.parquet').query("status=='ok'")
    records=[]
    for row in periods.itertuples():
        b=panel[panel.signal.eq(row.signal)].sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('category').set_index('code')
        i=px.index.get_loc(row.signal)
        now=px.iloc[i]/px.iloc[i-20]-1
        old=px.iloc[i-20]/px.iloc[i-40]-1
        ret=returns.iloc[i-251:i+1]
        betas=[]
        for code in b.index:
            sample=ret[[code,'510300.SH']].dropna()
            short=sample.loc[sample.index>=px.index[i-59]]
            fit=lambda x: np.linalg.lstsq(np.column_stack([np.ones(len(x)),x['510300.SH']]),x[code],rcond=None)[0][1]
            betas.append((fit(sample)+fit(short))/2)
        single=pd.Series(betas,index=b.index)
        scores={'raw':now[b.index],
                'market_only':now[b.index]-single*now['510300.SH'],
                'market_size':b.resid_ret20}
        previous={'raw':old[b.index],'market_only':old[b.index]-single*old['510300.SH'],
                  'market_size':old[b.index]-b.beta_market*old['510300.SH']-b.beta_size*(old['510500.SH']-old['510300.SH'])}
        # Neutralization uses contemporaneously known ETF style proxies, not Barra exposures.
        controls=b[['vol20','amount20','beta_market','beta_size']].copy()
        controls['amount20']=np.log(controls.amount20)
        controls['mom12_1']=px.iloc[i-20][b.index]/px.iloc[i-252][b.index]-1
        valid=controls.notna().all(axis=1)&np.isfinite(controls).all(axis=1)
        ranks=controls.loc[valid].rank(pct=True)
        design=sm.add_constant(ranks,has_constant='add').to_numpy()
        y=scores['market_size'].loc[valid].rank(pct=True).to_numpy()
        if valid.sum()>=10:
            scores['style_neutral_rank']=pd.Series(y-design@np.linalg.lstsq(design,y,rcond=None)[0],index=b.index[valid])
            scores['market_size_same_coverage']=scores['market_size'].loc[valid]
        rec=dict(signal=row.signal,entry=row.entry,exit=row.exit,breadth=row.breadth,
                 market20=now['510300.SH'],size20=now['510500.SH']-now['510300.SH'],lowvol=row.lowvol)
        for name,score in scores.items():
            for persistent in (False,True):
                if name in ('style_neutral_rank','market_size_same_coverage') and persistent:continue
                order=b.assign(score=score).dropna(subset=['score']).sort_values(['score','vol20','code'],ascending=[False,True,True])
                if persistent:
                    flag=score.gt(score.median())&previous[name].gt(previous[name].median())
                    low=b.sort_values(['vol20','code'])
                    order=pd.concat([order.loc[flag.reindex(order.index)],low.loc[~flag.reindex(low.index)]])
                chosen=order.head(5)
                rec[name+('_persistent' if persistent else '')]=chosen.forward_return.mean(skipna=False)
                if not persistent:
                    rec[name+'_size_beta']=chosen.beta_size.mean()
        records.append(rec)
    result=pd.DataFrame(records)
    result.to_parquet(OUT/'monthly.parquet',index=False)
    for label,g in [('early',result[result.entry.dt.year.lt(2020)]),('recent',result[result.entry.dt.year.ge(2020)]),
                    ('recent_wide',result[result.entry.dt.year.ge(2020)&result.breadth.ge(.7)])]:
        print(label,len(g))
        for first,second in [('market_only','raw'),('market_size','market_only'),
                             ('market_size_persistent','market_only_persistent'),
                             ('style_neutral_rank','market_size_same_coverage')]:
            d=(g[first]-g[second]).dropna()
            print(first,'minus',second,'mean pp',100*d.mean(),'t',hac(d,3))
    recent=result[result.entry.dt.year.ge(2020)].copy()
    tests=[]
    for test in recent.itertuples():
        train=recent[recent.exit.lt(test.signal)]
        if len(train)<36:continue
        # Match historical momentum-branch frequency using only completed training periods.
        fraction=train.breadth.ge(.7).mean()
        cutoff=train.market20.quantile(1-fraction)
        active=test.market_size_persistent-test.lowvol
        tests.append(dict(entry=test.entry,exit=test.exit,signal=test.signal,train_n=len(train),
            prior_market_cutoff=cutoff,market20=test.market20,breadth=test.breadth,
            active=active,always=active,lowvol=0.,
            breadth_rule=active if test.breadth>=.7 else 0.,
            market_positive=active if test.market20>0 else 0.,
            market_matched=active if test.market20>=cutoff else 0.,
            breadth_on=test.breadth>=.7,matched_on=test.market20>=cutoff))
    test=pd.DataFrame(tests)
    test.to_parquet(OUT/'forward_state_comparison.parquet',index=False)
    for name in ['lowvol','always','breadth_rule','market_positive','market_matched']:
        print('FORWARD',name,len(test),'mean pp',100*test[name].mean())
    diff=test.breadth_rule-test.market_matched
    print('paired difference',100*diff.mean(),'t',hac(diff,3),'disagree',test.breadth_on.ne(test.matched_on).sum())
    print(test[test.breadth_on.ne(test.matched_on)][['entry','breadth','market20','prior_market_cutoff','breadth_on','matched_on','active']].to_string(index=False))
    print('By year',test.groupby(test.entry.dt.year)[['breadth_rule','market_matched']].mean().mul(100).round(4).to_string())


if __name__=='__main__':
    main()
