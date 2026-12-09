"""Style exposure diagnostics for the live 5-step ETF allocation."""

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
from research_etf_extended_history import ROOT,DATA,OUT as HISTORY
from etf_strategy_weights import RANK_WEIGHTS_5

OUT=ROOT/'research/results/research_etf_live_style_exposure_results'


def main():
    OUT.mkdir(exist_ok=True)
    monthly=pd.read_parquet(HISTORY/'monthly.parquet').query("status=='ok' and entry>='2020-01-01'")
    features=pd.read_parquet(ROOT/'research/results/research_etf_broad_validation_results/feature_panel.parquet').set_index(['entry','code'])
    metadata=pd.read_parquet(DATA/'selected_metadata.parquet').set_index('ts_code')
    px=pd.read_parquet(DATA/'research_ready.parquet',columns=['date','ts_code','adj_close']).pivot(index='date',columns='ts_code',values='adj_close').sort_index()
    exposures=[]; holdings=[]
    for r in monthly.itertuples():
        codes=r.adjusted_switch_codes.split(',')
        weights=np.array(RANK_WEIGHTS_5) if r.breadth>=.7 else np.repeat(.2,5)
        f=features.loc[[(r.entry,c) for c in codes]].copy()
        values={key:np.dot(weights,f[key]) for key in ['beta_market','beta_size','vol20','amount20']}
        hist=px.loc[:r.signal]
        mom=hist.iloc[-21][codes]/hist.iloc[-253][codes]-1
        values['momentum12_1']=np.dot(weights,mom) if mom.notna().all() else np.nan
        exposures.append(dict(entry=r.entry,branch='strength' if r.breadth>=.7 else 'lowvol',**values))
        for c,w in zip(codes,weights):
            holdings.append(dict(entry=r.entry,branch='strength' if r.breadth>=.7 else 'lowvol',
                                 code=c,category=metadata.at[c,'category_proxy'],weight=w))
    e=pd.DataFrame(exposures);e.to_parquet(OUT/'monthly_exposures.parquet',index=False)
    h=pd.DataFrame(holdings);h.to_parquet(OUT/'monthly_holdings.parquet',index=False)
    print('EX ANTE',e.groupby('branch')[['beta_market','beta_size','vol20','momentum12_1','amount20']].mean().round(4).to_string())
    print('COUNTS',e.branch.value_counts().to_dict())
    print('SECTORS',h.groupby(['branch','category']).weight.sum().div(h.groupby('branch').entry.nunique(),level='branch').groupby(level=0,group_keys=False).nlargest(7).to_string())
    print('CURRENT',e.tail(1).to_string(index=False))
    prices=px[['510300.SH','510500.SH']].pct_change(fill_method=None)
    rf=pd.read_parquet(ROOT/'data/china_cgb_1y.parquet').sort_values('date')
    ledger=pd.read_parquet(ROOT/'research/results/research_etf_tilt_grid_rolling_results_10000/daily_nav.parquet').query("years==0 and rule=='tilt_500'").set_index('date').value.sort_index()
    strategy=ledger.pct_change(fill_method=None)
    known=pd.merge_asof(pd.DataFrame({'date':ledger.index}),rf,on='date',direction='backward',allow_exact_matches=False,tolerance=pd.Timedelta(days=14)).set_index('date').yield_pct
    daily_rf=(1+known.shift()/100)**(1/252)-1
    d=pd.DataFrame(dict(strategy=strategy,market=prices['510300.SH'],size=prices['510500.SH']-prices['510300.SH'],rf=daily_rf)).reindex(ledger.index).dropna()
    d['branch']=''
    for r in monthly.itertuples():
        d.loc[(d.index>r.entry)&(d.index<=r.exit),'branch']='strength' if r.breadth>=.7 else 'lowvol'
    summaries=[]
    for label,g in [('full',d),('lowvol',d[d.branch.eq('lowvol')]),('strength',d[d.branch.eq('strength')]),
                     *[(str(y),g) for y,g in d.groupby(d.index.year)]]:
        target=g.strategy-g.rf
        for model,cols in [('market',['market']),('market_size',['market','size'])]:
            X=g[cols].copy();X['market']-=g.rf
            f=sm.OLS(target,sm.add_constant(X)).fit(cov_type='HAC',cov_kwds={'maxlags':5})
            row=dict(sample=label,model=model,n=len(g),alpha=252*f.params['const'],market_beta=f.params['market'],
                     size_beta=f.params.get('size',np.nan),r2=f.rsquared,
                     market_low=f.conf_int().loc['market',0],market_high=f.conf_int().loc['market',1])
            if model=='market_size':
                row.update(size_low=f.conf_int().loc['size',0],size_high=f.conf_int().loc['size',1])
            summaries.append(row)
    s=pd.DataFrame(summaries);s.to_csv(OUT/'realized_regressions.csv',index=False)
    print('REALIZED',s.round(4).to_string(index=False))


if __name__=='__main__':main()
