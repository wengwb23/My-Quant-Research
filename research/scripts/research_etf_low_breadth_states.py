"""Pre-signal low-breadth state diagnostics on the frozen industry universe."""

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
from research_context import hac

OUT=ROOT/'research/results/research_etf_low_breadth_states_results'


def main():
    OUT.mkdir(exist_ok=True)
    z=pd.read_parquet(ROOT/'research/results/research_etf_broad_validation_results/feature_panel.parquet')
    meta=pd.read_parquet(DATA/'selected_metadata.parquet').set_index('ts_code')
    foreign=(meta.name.fillna('')+' '+meta.benchmark.fillna('')).str.contains(
        'QDII|中韩|韩国|韩交所|沪港深|恒生|香港|港股|跨境',case=False)
    z=z[z.category.isin(CATEGORIES)&~z.code.isin(meta.index[foreign])]
    raw=pd.read_parquet(DATA/'research_ready.parquet',columns=['date','ts_code','adj_close'])
    px=raw.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
    audit=pd.read_parquet(HISTORY/'monthly.parquet').query("status=='ok'")
    mechanism=pd.read_parquet(ROOT/'research/results/research_etf_mechanism_results/monthly.parquet').set_index('entry')
    rows=[]
    for r in audit.itertuples():
        b=z[z.signal.eq(r.signal)].sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('category')
        codes=b.code
        x=px.loc[:r.signal]
        rr20=x.iloc[-1][codes]/x.iloc[-21][codes]-1
        rr5=x.iloc[-1][codes]/x.iloc[-6][codes]-1
        before5=x.iloc[-6][codes]/x.iloc[-26][codes]-1
        daily=x[codes].pct_change(fill_method=None).tail(20)
        market20=x.iloc[-1]['510300.SH']/x.iloc[-21]['510300.SH']-1
        market5=x.iloc[-1]['510300.SH']/x.iloc[-6]['510300.SH']-1
        next_return=px.loc[r.exit,codes]/px.loc[r.entry,codes]-1
        winners=rr20.nlargest(5).index
        losers=rr20.nsmallest(5).index
        row=dict(signal=r.signal,entry=r.entry,exit=r.exit,n=len(codes),breadth20=r.breadth,
                 breadth5=rr5.gt(0).mean(),breadth_change=r.breadth-before5.gt(0).mean(),
                 median20=rr20.median(),median5=rr5.median(),market20=market20,market5=market5,
                 dispersion20=rr20.std(),correlation=daily.corr().to_numpy()[np.triu_indices(len(codes),1)].mean(),
                 forward_breadth=next_return.gt(0).mean(),forward_industry_median=next_return.median(),
                 lowvol=r.lowvol,market=r.market,
                 strength=mechanism.at[r.entry,'adjusted_persistent'])
        row['raw_winners']=next_return.reindex(winners).mean(skipna=False)
        row['raw_losers']=next_return.reindex(losers).mean(skipna=False)
        row['loser_minus_winner']=row['raw_losers']-row['raw_winners']
        row['strength_active']=row['strength']-row['lowvol']
        rows.append(row)
    frame=pd.DataFrame(rows)
    frame.to_parquet(OUT/'monthly_states.parquet',index=False)
    recent=frame[frame.entry.dt.year.ge(2020)&frame.breadth20.lt(.7)].copy()
    groups={
        'short_broad_rebound':recent.breadth5.ge(.7),
        'short_broad_decline':recent.breadth5.le(.3),
        'breadth_improving':recent.breadth_change.gt(0),
        'market_up':recent.market20.gt(0),
        'extreme_below10':recent.breadth20.lt(.1),
    }
    report=[]
    for name,flag in groups.items():
        for state in (True,False):
            g=recent[flag.eq(state)]
            record=dict(test=name,state=state,months=len(g))
            for col in ['lowvol','market','forward_breadth','forward_industry_median','strength_active',
                        'raw_winners','raw_losers','loser_minus_winner']:
                record[col]=g[col].mean()
            report.append(record)
    summary=pd.DataFrame(report)
    summary.to_csv(OUT/'state_summary.csv',index=False)
    print(summary.round(4).to_string(index=False))
    print('2026',recent[recent.entry.dt.year.eq(2026)][['entry','breadth20','breadth5','breadth_change','market20','forward_breadth','lowvol','market','strength_active']].round(4).to_string(index=False))
    # Test continuous predictors with past market return as a control.
    regressions=[]
    for target in ['market','lowvol','strength_active','forward_breadth']:
        for cols in [['breadth20','market20'],['breadth20','market20','breadth5','breadth_change']]:
            fit=sm.OLS(recent[target],sm.add_constant(recent[cols])).fit(cov_type='HAC',cov_kwds={'maxlags':3})
            for term in fit.params.index:
                regressions.append(dict(target=target,model='expanded' if len(cols)>2 else 'base',
                                        term=term,coefficient=fit.params[term],t=fit.tvalues[term],r2=fit.rsquared))
    regressions=pd.DataFrame(regressions)
    regressions.to_csv(OUT/'regressions.csv',index=False)
    print(regressions[regressions.term.isin(['breadth5','breadth_change'])].round(4).to_string(index=False))
    for label,g in [('early',frame[frame.entry.dt.year.lt(2020)&frame.breadth20.lt(.7)]),('recent',recent)]:
        for flag in [True,False]:
            k=g[g.breadth5.ge(.7).eq(flag)]
            print('replication',label,flag,len(k),k[['market','lowvol','strength_active','forward_breadth']].mean().round(4).to_dict())
    for year in [2020,2022,2026]:
        k=recent[recent.entry.dt.year.ne(year)]
        hi=k[k.breadth5.ge(.7)];lo=k[k.breadth5.lt(.7)]
        print('omit',year,'lowvol difference',hi.lowvol.mean()-lo.lowvol.mean(),
              'strength diff',hi.strength_active.mean()-lo.strength_active.mean())


if __name__=='__main__':
    main()
