"""Decompose A into historical intercept, recent residual and compounding correction."""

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
from research_etf_extended_history import ROOT,DATA,OUT as HISTORY,CATEGORIES
from research_context import hac

OUT=ROOT/'research/results/research_etf_A_definition_results'


def main():
 OUT.mkdir(exist_ok=True)
 z=pd.read_parquet(ROOT/'research/results/research_etf_broad_validation_results/feature_panel.parquet')
 meta=pd.read_parquet(DATA/'selected_metadata.parquet').set_index('ts_code')
 foreign=(meta.name.fillna('')+' '+meta.benchmark.fillna('')).str.contains('QDII|中韩|韩国|韩交所|沪港深|恒生|香港|港股|跨境',case=False)
 z=z[z.category.isin(CATEGORIES)&~z.code.isin(meta.index[foreign])]
 px=pd.read_parquet(DATA/'research_ready.parquet',columns=['date','ts_code','adj_close']).pivot(index='date',columns='ts_code',values='adj_close').sort_index()
 ret=px.pct_change(fill_method=None)
 factors=pd.DataFrame({'market':ret['510300.SH'],'spread':ret['510500.SH']-ret['510300.SH']})
 hist=pd.read_parquet(HISTORY/'monthly.parquet').query("status=='ok' and entry>='2020-01-01'")
 rows=[]; diagnostics=[]
 for period in hist.itertuples():
  b=z[z.signal.eq(period.signal)].sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('category').set_index('code')
  i=px.index.get_loc(period.signal)
  recent=ret.iloc[i-19:i+1]
  cumulative=px.iloc[i]/px.iloc[i-20]-1
  market_c=cumulative['510300.SH'];spread_c=cumulative['510500.SH']-market_c
  data=[]
  for code in b.index:
   sample=factors.iloc[i-251:i+1].assign(y=ret[code]).dropna()
   short=sample.loc[sample.index>=px.index[i-59]]
   fit=lambda a:np.linalg.lstsq(np.column_stack([np.ones(len(a)),a[['market','spread']]]),a.y,rcond=None)[0]
   alpha,bm,bs=(fit(sample)+fit(short))/2
   expected20=20*alpha
   residual=(recent[code]-alpha-bm*recent['510300.SH']-bs*(recent['510500.SH']-recent['510300.SH'])).sum(min_count=20)
   A=cumulative[code]-bm*market_c-bs*spread_c
   correction=A-expected20-residual
   assert np.isclose(A,b.at[code,'resid_ret20'])
   data.append(dict(code=code,A=A,historical_alpha20=expected20,recent_residual=residual,compounding=correction,
                    A_without_alpha=A-expected20,forward=b.at[code,'forward_return']))
  g=pd.DataFrame(data).set_index('code')
  g=g.dropna()
  rows.append(g.assign(entry=period.entry,breadth=period.breadth).reset_index())
  for score in ['A','historical_alpha20','recent_residual','A_without_alpha']:
   chosen=g.sort_values([score,'code'],ascending=[False,True]).head(5)
   diagnostics.append(dict(entry=period.entry,breadth=period.breadth,score=score,
         gross=chosen.forward.mean(),ic=g[score].corr(g.forward,method='spearman'),
         corr_original=g[score].corr(g.A,method='spearman')))
 components=pd.concat(rows,ignore_index=True);components.to_parquet(OUT/'A_components.parquet',index=False)
 diagnostics=pd.DataFrame(diagnostics);diagnostics.to_parquet(OUT/'score_diagnostics.parquet',index=False)
 print('CORRS',diagnostics.groupby('score')[['ic','corr_original']].mean().round(4))
 for label,x in [('all',diagnostics),('wide',diagnostics[diagnostics.breadth.ge(.7)]),('other',diagnostics[diagnostics.breadth.lt(.7)])]:
  w=x.pivot(index='entry',columns='score',values='gross')
  print(label,len(w))
  for name in ['historical_alpha20','recent_residual','A_without_alpha']:
   d=w[name]-w.A;print(name,100*d.mean(),hac(d,3))
 # Identify which component supplies the cross-sectional ranking, with top/bottom spreads.
 terms=[]
 for date,g in components.groupby('entry'):
  hi=g.nlargest(5,'A');lo=g.nsmallest(5,'A')
  terms.append(dict(entry=date,breadth=g.breadth.iloc[0],**{c:hi[c].mean()-lo[c].mean() for c in
               ['A','historical_alpha20','recent_residual','compounding']}))
 terms=pd.DataFrame(terms);terms.to_parquet(OUT/'ranking_components.parquet',index=False)
 print('RANK COMPONENTS',terms.groupby(terms.breadth.ge(.7))[['A','historical_alpha20','recent_residual','compounding']].mean().round(4))
 # Diagnose the original spread using independent research proxies, plus sector excess returns.
 styles=pd.read_parquet(ROOT/'research/results/research_etf_stock_style_proxy_results_coverage_0.8/factor_returns.parquet')
 sectors=pd.read_parquet(ROOT/'research/results/research_monthly_hierarchy_results/sector_proxy_daily.parquet')['mean'].unstack('industry')
 keep=sectors.columns[sectors.loc['2020':].notna().mean().ge(.98)]
 sector_excess=sectors[keep].sub(factors.market,axis=0)
 sector_excess.columns=['sector_'+c for c in keep]
 frame=factors.join(styles).join(sector_excess).loc['2020':].dropna()
 groups={'styles':['market',*styles.columns],
         'industries':['market',*sector_excess.columns],
         'both':['market',*styles.columns,*sector_excess.columns]}
 fits=[]
 for label,cols in groups.items():
  f=sm.OLS(frame.spread,sm.add_constant(frame[cols])).fit()
  n=len(frame)//2
  train=sm.OLS(frame.spread.iloc[:n],sm.add_constant(frame[cols].iloc[:n],has_constant='add')).fit()
  pred=train.predict(sm.add_constant(frame[cols].iloc[n:],has_constant='add'))
  y=frame.spread.iloc[n:]
  r2=1-((y-pred)**2).sum()/((y-frame.spread.iloc[:n].mean())**2).sum()
  fits.append(dict(model=label,n=len(frame),sectors=len(keep),r2=f.rsquared,forward_explanatory_r2=r2))
 print('SPREAD',pd.DataFrame(fits).round(4).to_string(index=False))
 pd.DataFrame(fits).to_csv(OUT/'spread_explanation.csv',index=False)
 print('STYLE CORR',frame[['spread',*styles.columns]].corr().loc['spread'].round(4).to_dict())


if __name__=='__main__':main()
