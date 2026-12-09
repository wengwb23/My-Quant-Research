"""Barra-inspired portfolio exposure diagnostics using explicitly self-built factors."""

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
from pathlib import Path
from research_etf_extended_history import ROOT,DATA,OUT as HISTORY
from etf_strategy_weights import RANK_WEIGHTS_5

SOURCE=ROOT/'research/results/research_etf_stock_style_proxy_results_coverage_0.8'
OUT=ROOT/'research/results/research_etf_barra_proxy_results'


def main():
 OUT.mkdir(exist_ok=True)
 styles=pd.read_parquet(SOURCE/'factor_returns.parquet')
 px=pd.read_parquet(DATA/'research_ready.parquet',columns=['date','ts_code','adj_close']).pivot(index='date',columns='ts_code',values='adj_close').sort_index()
 market=px['510300.SH'].pct_change(fill_method=None)
 spread=px['510500.SH'].pct_change(fill_method=None)-market
 ledger=pd.read_parquet(ROOT/'research/results/research_etf_tilt_grid_rolling_results_10000/daily_nav.parquet').query("years==0 and rule=='tilt_500'").set_index('date').value.sort_index()
 rf=pd.read_parquet(ROOT/'data/china_cgb_1y.parquet').sort_values('date')
 y=pd.merge_asof(pd.DataFrame({'date':ledger.index}),rf,on='date',direction='backward',allow_exact_matches=False,tolerance=pd.Timedelta(days=14)).set_index('date').yield_pct
 daily_rf=(1+y.shift()/100)**(1/252)-1
 d=styles.join(pd.DataFrame({'market':market,'spread':spread,'strategy':ledger.pct_change(fill_method=None),'rf':daily_rf})).dropna()
 models={'market':['market'],'old_two_factor':['market','spread'],
         'stock_styles':['market','Size','Momentum','Liquidity','EarningsYield'],
         'all_proxies':['market','spread','Size','Momentum','Liquidity','EarningsYield']}
 rows=[]
 for sample,g in [('all',d),*[(str(y),g) for y,g in d.groupby(d.index.year)]]:
  for name,cols in models.items():
   X=g[cols].copy();X['market']-=g.rf
   f=sm.OLS(g.strategy-g.rf,sm.add_constant(X)).fit(cov_type='HAC',cov_kwds={'maxlags':5})
   for term in f.params.index:
    ci=f.conf_int().loc[term]
    rows.append(dict(sample=sample,model=name,term=term,coefficient=f.params[term],
                    t=f.tvalues[term],low=ci.iloc[0],high=ci.iloc[1],r2=f.rsquared,n=len(g),
                    start=g.index[0],end=g.index[-1]))
 report=pd.DataFrame(rows)
 report.to_csv(OUT/'portfolio_factor_regressions.csv',index=False)
 factor_corr=d[['market','spread','Size','Momentum','Liquidity','EarningsYield']].corr()
 factor_corr.to_csv(OUT/'factor_correlations.csv')
 print('DAILY',d.index.min(),d.index.max(),len(d))
 print(report[report['sample'].eq('all')].round(5).to_string(index=False))
 exposure=pd.read_parquet(SOURCE/'etf_style_exposures.parquet').set_index(['entry','code'])
 history=pd.read_parquet(HISTORY/'monthly.parquet').query("status=='ok' and entry>='2020-01-01'")
 monthly=[]
 cols=['beta_market','beta_spread','beta_Size','beta_Momentum','beta_Liquidity','beta_EarningsYield']
 for r in history.itertuples():
  codes=r.adjusted_switch_codes.split(',')
  keys=pd.MultiIndex.from_product([[r.entry],codes])
  valid=keys.isin(exposure.index)
  if not valid.all():continue
  w=np.array(RANK_WEIGHTS_5) if r.breadth>=.7 else np.repeat(.2,5)
  b=exposure.reindex(keys)
  monthly.append(dict(entry=r.entry,branch='strength' if r.breadth>=.7 else 'lowvol',
                      **{c:np.dot(w,b[c]) for c in cols}))
 monthly=pd.DataFrame(monthly)
 monthly.to_parquet(OUT/'monthly_portfolio_exposures.parquet',index=False)
 print('MONTHLY',monthly.groupby('branch')[cols].mean().round(4).to_string())
 ic=pd.read_parquet(SOURCE/'score_comparison.parquet')
 print('IC',ic.groupby('model')[['ic','future_residual_ic']].agg(['size','mean']).round(4).to_string())
 print('CORR',factor_corr.round(3).to_string())


if __name__=='__main__':main()
