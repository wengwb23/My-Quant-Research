"""Robustness and forward prediction checks for improving breadth in low-breadth states."""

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
from research_context import hac

SOURCE=ROOT/'research/results/research_etf_low_breadth_states_results'
OUT=ROOT/'research/results/research_etf_breadth_improvement_results'


def model(y,x):
    return sm.OLS(y,sm.add_constant(x,has_constant='add')).fit(cov_type='HAC',cov_kwds={'maxlags':3})


def main():
    OUT.mkdir(exist_ok=True)
    a=pd.read_parquet(SOURCE/'monthly_states.parquet')
    history=pd.read_parquet(HISTORY/'monthly.parquet').set_index('entry')
    quotes=pd.read_parquet(DATA/'research_ready.parquet',columns=['date','ts_code','adj_close'])
    px=quotes.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
    controls=[]
    for r in a.itertuples():
        names=history.at[r.entry,'lowvol_codes'].split(',')
        hist=px.loc[:r.signal,names]
        ret20=hist.iloc[-1]/hist.iloc[-21]-1
        ret5=hist.iloc[-1]/hist.iloc[-6]-1
        rv=hist.pct_change(fill_method=None).tail(20).std().mean()
        controls.append(dict(entry=r.entry,lowvol_past20=ret20.mean(),lowvol_past5=ret5.mean(),lowvol_risk=rv))
    a=a.merge(pd.DataFrame(controls),on='entry',validate='one_to_one')
    low=a[a.breadth20.lt(.7)].copy().sort_values('entry')
    low.to_parquet(OUT/'states.parquet',index=False)
    recent=low[low.entry.dt.year.ge(2020)].copy()
    specifications={
        'base':['breadth20','market20'],
        'change':['breadth20','market20','breadth_change'],
        'past_returns':['breadth20','market20','lowvol_past20','lowvol_past5','breadth_change'],
        'risk':['breadth20','market20','lowvol_past20','lowvol_past5','lowvol_risk','breadth_change'],
        'all_industry':['breadth20','market20','median20','dispersion20','breadth_change'],
    }
    regs=[]
    for name,cols in specifications.items():
        fit=model(recent.lowvol,recent[cols])
        if 'breadth_change' in cols:
            ci=fit.conf_int().loc['breadth_change']
            regs.append(dict(spec=name,n=len(recent),coefficient=fit.params['breadth_change'],t=fit.tvalues['breadth_change'],
                             low=ci.iloc[0],high=ci.iloc[1],r2=fit.rsquared))
    report=pd.DataFrame(regs);report.to_csv(OUT/'regressions.csv',index=False)
    print('REGRESSIONS',report.round(4).to_string(index=False))
    # Compare improving and non-improving groups with year omissions.
    checks=[]
    for omit in [None,*sorted(recent.entry.dt.year.unique())]:
        g=recent if omit is None else recent[recent.entry.dt.year.ne(omit)]
        better=g.breadth_change.gt(0)
        fit=model(g.lowvol,g[specifications['change']])
        checks.append(dict(omitted_year=omit,n=len(g),improving_n=int(better.sum()),
                  spread=g.loc[better,'lowvol'].mean()-g.loc[~better,'lowvol'].mean(),
                  coefficient=fit.params['breadth_change'],t=fit.tvalues['breadth_change']))
    checks=pd.DataFrame(checks);checks.to_csv(OUT/'leave_year_out.csv',index=False)
    print('YEAR CHECKS',checks.round(4).to_string(index=False))
    # Historical expanding predictions use only completed low-breadth holding periods.
    predictions=[]
    for r in recent.itertuples():
        train=recent[recent.exit.lt(r.signal)]
        if len(train)<24:continue
        assert train.exit.max()<r.signal
        out=dict(entry=r.entry,signal=r.signal,exit=r.exit,actual=r.lowvol,change=r.breadth_change,
                 improving=r.breadth_change>0,train_n=len(train),latest_training_exit=train.exit.max(),
                 train_average=train.lowvol.mean())
        for name in ('base','change','past_returns'):
            cols=specifications[name]
            fit=sm.OLS(train.lowvol,sm.add_constant(train[cols],has_constant='add')).fit()
            test=pd.DataFrame([{c:getattr(r,c) for c in cols}])
            out[name]=float(fit.predict(sm.add_constant(test,has_constant='add')).iloc[0])
        predictions.append(out)
    pred=pd.DataFrame(predictions)
    pred.to_parquet(OUT/'expanding_predictions.parquet',index=False)
    for key in ['train_average','base','change','past_returns']:
        print('PREDICTION',key,len(pred),'MSE',np.mean((pred[key]-pred.actual)**2),
              'direction',((pred[key]>0)==(pred.actual>0)).mean())
    delta=(pred.base-pred.actual)**2-(pred.change-pred.actual)**2
    print('MSE delta',delta.mean(),'HAC t',hac(delta,3))
    for label,g in [('early',low[low.entry.dt.year.lt(2020)]),('recent',recent),
                    ('recent_pre2023',recent[recent.entry.dt.year.lt(2023)]),
                    ('recent_2023on',recent[recent.entry.dt.year.ge(2023)])]:
        for state,z in g.groupby(g.breadth_change.gt(0)):
            print('GROUP',label,state,len(z),'mean',z.lowvol.mean(),'median',z.lowvol.median(),
                  'positive',z.lowvol.gt(0).sum(),'equalmed',z.forward_industry_median.mean(),
                  'winners',z.raw_winners.mean(),'losers',z.raw_losers.mean())
    # Timing interpretation only: fixed rule, no cash interest or execution costs.
    for name,on in [('always',pd.Series(True,index=pred.index)),('improving',pred.improving),
                    ('base_positive',pred.base.gt(0)),('change_positive',pred.change.gt(0))]:
        active=np.where(on,pred.actual,0.)
        print('TIMING',name,'invested',on.sum(),'mean',active.mean(),'return_linked',np.prod(1+active)-1)
    print('TEST PERIOD',pred.entry.min(),pred.exit.max())


if __name__=='__main__':
    main()
