"""Joint breadth and A mechanisms using monthly cross-sectional return decomposition."""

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
from research_context import hac
from research_etf_extended_history import ROOT

OUT=ROOT/'research/results/research_etf_breadth_A_interaction_results'
SOURCE=ROOT/'research/results/research_etf_stock_style_proxy_results_coverage_0.8'


def metric(values):
    x=values.dropna()
    return dict(n=len(x),mean=x.mean(),median=x.median(),t=hac(x,3),
                omit_best3=x.drop(x.nlargest(3).index).mean())


def main():
    OUT.mkdir(exist_ok=True)
    panel=pd.read_parquet(SOURCE/'etf_style_exposures.parquet')
    controls=pd.read_parquet(ROOT/'research/results/research_etf_mechanism_results/monthly.parquet').set_index('entry')
    rows=[]
    for date,g in panel.groupby('entry'):
        g=g.dropna(subset=['original','forward','all_style_future_residual']).copy()
        if len(g)<8:continue
        rank=g.original.rank(pct=True)
        standardized=(rank-rank.mean())/rank.std(ddof=0)
        g['style_piece']=g.forward-g.all_style_future_residual
        row=dict(entry=date,n=len(g),breadth=g.breadth.iloc[0],
                 market20=controls.at[date,'market20'],size20=controls.at[date,'size20'],
                 market_vol=controls.at[date,'market_vol'],A_dispersion=g.original.std())
        # Slopes are additive: a one-SD higher A rank is associated with this return difference.
        for key,col in [('actual','forward'),('residual','all_style_future_residual'),('style','style_piece')]:
            row[key+'_slope']=np.mean(standardized*g[col])
            row[key+'_ic']=rank.corr(g[col],method='spearman')
            high=g.nlargest(5,'original')[col].mean()
            low=g.nsmallest(5,'original')[col].mean()
            row[key+'_top_bottom']=high-low
        assert np.isclose(row['actual_slope'],row['residual_slope']+row['style_slope'])
        for name in ['Size','Momentum','Liquidity','EarningsYield','market','spread']:
            row[name+'_A_corr']=rank.corr(g['beta_'+name],method='spearman')
        rows.append(row)
    m=pd.DataFrame(rows).sort_values('entry')
    m['quintile']=pd.qcut(m.breadth,5,labels=False,duplicates='drop')+1
    m.to_parquet(OUT/'monthly_interaction.parquet',index=False)
    stats=[]
    columns=['actual_slope','residual_slope','style_slope','actual_ic','residual_ic',
             'actual_top_bottom','residual_top_bottom','style_top_bottom']
    for label,g in [('all',m),('broad70',m[m.breadth.ge(.7)]),('below70',m[m.breadth.lt(.7)]),
                    *[(f'quintile{q}',g) for q,g in m.groupby('quintile')],
                    ('pre2023',m[m.entry.dt.year.lt(2023)]),('2023on',m[m.entry.dt.year.ge(2023)])]:
        for col in columns:
            stats.append(dict(sample=label,metric=col,**metric(g[col])))
    summary=pd.DataFrame(stats)
    summary.to_csv(OUT/'conditional_summary.csv',index=False)
    print(summary[summary.metric.isin(['actual_slope','residual_slope','style_slope'])].round(5).to_string(index=False))
    regressions=[]
    for target in ['actual_slope','residual_slope','style_slope','actual_ic','residual_ic']:
        for cols in [['breadth'],['breadth','market20','size20','market_vol']]:
            fit=sm.OLS(m[target],sm.add_constant(m[cols])).fit(cov_type='HAC',cov_kwds={'maxlags':3})
            ci=fit.conf_int().loc['breadth']
            regressions.append(dict(target=target,controls=len(cols)>1,coef=fit.params.breadth,
                                     low=ci.iloc[0],high=ci.iloc[1],t=fit.tvalues.breadth,r2=fit.rsquared))
    reg=pd.DataFrame(regressions)
    reg.to_csv(OUT/'continuous_interaction.csv',index=False)
    print('INTERACTION',reg.round(5).to_string(index=False))
    print('YEAR',m.groupby(m.entry.dt.year)[['actual_slope','residual_slope','style_slope','residual_ic']].mean().round(4).to_string())
    print('CORRELATIONS',m.groupby(m.breadth.ge(.7))[[c for c in m if c.endswith('_A_corr')]].mean().round(4).to_string())
    print('BEST',m.nlargest(4,'residual_slope')[['entry','breadth','actual_slope','residual_slope','style_slope']].to_string(index=False))


if __name__=='__main__':main()
