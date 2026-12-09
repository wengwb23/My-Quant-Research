"""Continuous breadth effect on momentum minus low-vol; no optimized switching cutoff."""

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
from research_etf_extended_history import ROOT
from research_context import hac

OUT=ROOT/'research/results/research_etf_breadth_effectiveness_results'
MOMENTUM=['raw','adjusted','raw_persistent','adjusted_persistent']


def main():
    OUT.mkdir(exist_ok=True)
    x=pd.read_parquet(ROOT/'research/results/research_etf_mechanism_results/monthly.parquet').sort_values('entry')
    recent=x[x.entry.dt.year.ge(2020)].copy()
    rows=[]
    # Quintiles are descriptive bins, with equal numbers of observations as far as ties permit.
    for sample,g in [('2014-2019',x[x.entry.dt.year.lt(2020)]),('2020-2022',recent[recent.entry.dt.year.lt(2023)]),
                     ('2023on',recent[recent.entry.dt.year.ge(2023)]),('2020on',recent)]:
        g=g.copy()
        g['quintile']=pd.qcut(g.breadth,5,labels=False,duplicates='drop')+1
        for strategy in MOMENTUM:
            active=g[strategy]-g.lowvol
            rho=g.breadth.corr(active,method='spearman')
            for bucket,b in g.groupby('quintile'):
                d=b[strategy]-b.lowvol
                rows.append(dict(sample=sample,momentum=strategy,quintile=int(bucket),months=len(b),
                     breadth_min=b.breadth.min(),breadth_max=b.breadth.max(),
                     momentum_mean=b[strategy].mean(),lowvol_mean=b.lowvol.mean(),
                     spread=d.mean(),median=d.median(),win_fraction=d.gt(0).mean(),rho=rho))
    bins=pd.DataFrame(rows);bins.to_csv(OUT/'descriptive_quintiles.csv',index=False)
    print(bins[bins.momentum.isin(['raw','adjusted_persistent'])].round(4).to_string(index=False))
    # Rank regression gives a continuous monotonic-effect test with serial correlation correction.
    regs=[]
    for sample,g in [('early',x[x.entry.dt.year.lt(2020)]),('recent',recent),
                     ('2020-22',recent[recent.entry.dt.year.lt(2023)]),('2023on',recent[recent.entry.dt.year.ge(2023)])]:
        for strategy in MOMENTUM:
            ranks=pd.DataFrame({'target':(g[strategy]-g.lowvol).rank(pct=True),
                               'breadth':g.breadth.rank(pct=True),'market20':g.market20.rank(pct=True),
                               'size20':g.size20.rank(pct=True),'vol':g.market_vol.rank(pct=True)})
            for controlled in (False,True):
                columns=['breadth','market20','size20','vol'] if controlled else ['breadth']
                f=sm.OLS(ranks.target,sm.add_constant(ranks[columns])).fit(cov_type='HAC',cov_kwds={'maxlags':3})
                regs.append(dict(sample=sample,momentum=strategy,controls=controlled,n=len(g),
                                 coefficient=f.params.breadth,t=f.tvalues.breadth,
                                 rho=g.breadth.corr(g[strategy]-g.lowvol,method='spearman')))
    reg=pd.DataFrame(regs);reg.to_csv(OUT/'continuous_rank_tests.csv',index=False)
    print('CONTINUOUS',reg.round(4).to_string(index=False))
    # Assign percentile using only completed previous months; no future cut-points.
    records=[]
    for r in recent.itertuples():
        train=recent[recent.entry.dt.to_period('M')<r.entry.to_period('M')-1]
        if len(train)<24:continue
        pct=((train.breadth<r.breadth).sum()+.5*(train.breadth==r.breadth).sum())/len(train)
        bucket=min(5,int(pct*5)+1)
        for strategy in MOMENTUM:
            records.append(dict(entry=r.entry,momentum=strategy,percentile=pct,quintile=bucket,
                         active=getattr(r,strategy)-r.lowvol,momentum_return=getattr(r,strategy),lowvol=r.lowvol))
    forward=pd.DataFrame(records);forward.to_parquet(OUT/'past_only_percentiles.parquet',index=False)
    print('PAST ONLY',forward[forward.momentum.eq('adjusted_persistent')].groupby('quintile').agg(
        n=('active','size'),mean=('active','mean'),median=('active','median'),wins=('active',lambda s:s.gt(0).mean())).round(4).to_string())
    omission=[]
    for y in sorted(recent.entry.dt.year.unique()):
        g=recent[recent.entry.dt.year.ne(y)]
        for strategy in MOMENTUM:
            omission.append(dict(omitted_year=y,momentum=strategy,rho=g.breadth.corr(g[strategy]-g.lowvol,method='spearman')))
    pd.DataFrame(omission).to_csv(OUT/'leave_year_out.csv',index=False)
    print('OMISSION',pd.DataFrame(omission).groupby('momentum').rho.agg(['min','max']).round(4))
    # Effect shape beyond the quintile averages.
    for strategy in MOMENTUM:
        d=recent[strategy]-recent.lowvol
        top=d[recent.breadth>=recent.breadth.quantile(.8)]
        rest=d[recent.breadth<recent.breadth.quantile(.8)]
        print('TAIL',strategy,len(top),top.mean(),len(rest),rest.mean())


if __name__=='__main__':
    main()
