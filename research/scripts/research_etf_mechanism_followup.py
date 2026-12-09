"""Mechanism diagnostics with lagged controls and expanding monthly predictions."""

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

OUT=ROOT/'research/results/research_etf_mechanism_followup_results'


def fit_hac(y,x):
    return sm.OLS(y,sm.add_constant(x,has_constant='add')).fit(cov_type='HAC',cov_kwds={'maxlags':3})


def main():
    OUT.mkdir(exist_ok=True)
    base=pd.read_parquet(ROOT/'research/results/research_etf_mechanism_results/monthly.parquet')
    exits=pd.read_parquet(HISTORY/'monthly.parquet')[['entry','exit']]
    base=base.merge(exits,on='entry',validate='one_to_one')
    z=pd.read_parquet(ROOT/'research/results/research_etf_broad_validation_results/feature_panel.parquet')
    meta=pd.read_parquet(DATA/'selected_metadata.parquet').set_index('ts_code')
    foreign=(meta.name.fillna('')+' '+meta.benchmark.fillna('')).str.contains(
        'QDII|中韩|韩国|韩交所|沪港深|恒生|香港|港股|跨境',case=False)
    z=z[z.category.isin(CATEGORIES)&~z.code.isin(meta.index[foreign])]
    raw=pd.read_parquet(DATA/'research_ready.parquet',columns=['date','ts_code','adj_close'])
    px=raw.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
    factors=[]; attribution=[]; breadth=[]
    for r in base.itertuples():
        b=z[z.signal.eq(r.signal)].sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('category').set_index('code').copy()
        hist=px.loc[:r.signal]; i=len(hist)-1
        now=hist.iloc[-1]/hist.iloc[-21]-1
        b['raw20']=now[b.index]
        b['mom12_1']=hist.iloc[-21][b.index]/hist.iloc[max(0,i-252)][b.index]-1 if i>=252 else np.nan
        b['log_amount']=np.log(b.amount20)
        b['forward']=b.forward_return
        next_market=px.at[r.exit,'510300.SH']/px.at[r.entry,'510300.SH']-1
        next_size=px.at[r.exit,'510500.SH']/px.at[r.entry,'510500.SH']-1-next_market
        b['predicted_forward']=b.beta_market*next_market+b.beta_size*next_size
        b['forward_residual']=b.forward-b.predicted_forward
        for label,cols in [('liquidity_vol_beta',['log_amount','vol20','beta_market','beta_size']),
                           ('plus_old_momentum',['log_amount','vol20','beta_market','beta_size','mom12_1'])]:
            q=b[['resid_ret20','raw20','forward','forward_residual',*cols]].dropna()
            if len(q)<len(cols)+4:continue
            ranks=q.rank(pct=True)
            X=sm.add_constant(ranks[cols],has_constant='add').to_numpy()
            residual=lambda y:y-X@np.linalg.lstsq(X,y,rcond=None)[0]
            for factor in ('raw20','resid_ret20'):
                factors.append(dict(entry=r.entry,model=label,factor=factor,n=len(q),
                    ic=ranks[factor].corr(ranks.forward),
                    partial_ic=pd.Series(residual(ranks[factor].to_numpy())).corr(pd.Series(residual(ranks.forward.to_numpy()))),
                    factor_past_momentum_corr=q[factor].corr(q.mom12_1,method='spearman') if 'mom12_1' in q else np.nan))
        for name,col in [('raw','raw20'),('adjusted','resid_ret20')]:
            selected=b.sort_values([col,'vol20','code'],ascending=[False,True,True]).head(5)
            attribution.append(dict(entry=r.entry,rule=name,market_piece=selected.beta_market.mean()*next_market,
                  size_piece=selected.beta_size.mean()*next_size,unexplained=selected.forward_residual.mean(),
                  gross=selected.forward.mean(),beta_market=selected.beta_market.mean(),beta_size=selected.beta_size.mean()))
        breadth.append(dict(entry=r.entry,median20=b.raw20.median(),dispersion20=b.raw20.std(),
                            equal_market20=b.raw20.mean(),breadth=r.breadth))
    factor=pd.DataFrame(factors);factor.to_parquet(OUT/'partial_ic.parquet',index=False)
    att=pd.DataFrame(attribution);att.to_parquet(OUT/'forward_attribution.parquet',index=False)
    monthly=base.merge(pd.DataFrame(breadth).drop(columns='breadth'),on='entry',validate='one_to_one')
    monthly=monthly[monthly.entry.dt.year.ge(2020)].copy()
    monthly['high']=monthly.breadth.ge(.7).astype(float)
    monthly['market20_sq']=monthly.market20**2
    monthly.to_parquet(OUT/'breadth_panel.parquet',index=False)
    print('Partial IC: means and HAC t')
    for label,g in factor[factor.entry.dt.year.ge(2020)].groupby(['model','factor']):
        print(label,len(g),g.ic.mean(),g.partial_ic.mean(),hac(g.partial_ic,3))
    print('Attribution adjusted minus raw, percent monthly')
    for label,g in [('early',att[att.entry.dt.year.lt(2020)]),('recent',att[att.entry.dt.year.ge(2020)])]:
        w=g.pivot(index='entry',columns='rule',values=['gross','market_piece','size_piece','unexplained'])
        difference=w.xs('adjusted',axis=1,level=1)-w.xs('raw',axis=1,level=1)
        print(label,100*difference.mean(), 'residual t',hac(difference.unexplained,3))
    controls=['market20','market20_sq','size20','market_vol']
    regressions=[]
    for excluded in [None,*sorted(monthly.entry.dt.year.unique())]:
        g=monthly if excluded is None else monthly[monthly.entry.dt.year.ne(excluded)]
        fit=fit_hac(g.active,g[['high',*controls]])
        regressions.append(dict(excluded_year=excluded,months=len(g),effect=fit.params['high'],t=fit.tvalues['high']))
    reg=pd.DataFrame(regressions);reg.to_csv(OUT/'leave_year_out.csv',index=False)
    print('LEAVE YEAR',reg.round(4).to_string(index=False))
    # Never train on labels that end on/after the test signal.
    predictions=[]
    for test in monthly.itertuples():
        train=monthly[monthly.exit.lt(test.signal)]
        if len(train):
            assert train.exit.max()<test.signal
        if len(train)<36:continue
        row=dict(entry=test.entry,actual=test.active,lowvol=test.lowvol,high=test.high)
        for model,columns in [('market',controls),('breadth',['high',*controls])]:
            fit=sm.OLS(train.active,sm.add_constant(train[columns],has_constant='add')).fit()
            testx=pd.DataFrame([{col:getattr(test,col) for col in columns}])
            row[model]=float(fit.predict(sm.add_constant(testx,has_constant='add')).iloc[0])
        row['train_n']=len(train);row['last_training_entry']=train.entry.max()
        predictions.append(row)
    pred=pd.DataFrame(predictions);pred.to_parquet(OUT/'expanding_predictions.parquet',index=False)
    for label in ('market','breadth'):
        print('OOS',label,len(pred),'mse',np.mean((pred[label]-pred.actual)**2),
            'decision accuracy',((pred[label]>0)==(pred.actual>0)).mean(),
            'timing uplift mean',np.where(pred[label]>0,pred.actual,0).mean())
    for label,g in [('all',monthly),('past_market_positive',monthly[monthly.market20.gt(0)])]:
        print('CONDITIONAL',label,g.groupby('high').agg(n=('active','size'),active=('active','mean'),median=('active','median')).to_string())
    for label,cols in [('equal_market',['high','equal_market20','size20','market_vol']),
                       ('median_dispersion',['high','market20','size20','market_vol','median20','dispersion20'])]:
        fit=fit_hac(monthly.active,monthly[cols])
        print('ALTERNATE',label,fit.params['high'],fit.tvalues['high'])


if __name__=='__main__':
    main()
