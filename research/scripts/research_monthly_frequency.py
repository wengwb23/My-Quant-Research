"""20-session abnormal-turnover frequency, fixed sectors and matched model pools."""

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
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import research_monthly_hierarchy as previous
from research_weekly_stocks import load,engine_checks
from research_context import hac

ROOT=PROJECT_ROOT
OUT=ROOT/'research/results/research_monthly_frequency_results'


def frequencies(d,threshold=1.5):
    t=d['turn'];den=t.shift(1).rolling(20,min_periods=20).mean().where(lambda v:v>1e-8)
    a=t/den;r=d['adj_close']/d['adj_close'].shift(1)-1
    valid=a.notna()&r.notna()
    event=a.ge(threshold)
    roll=lambda v:v.where(valid).rolling(20,min_periods=20).mean()
    return {'freq_total':roll(event.astype(float)),
            'freq_up':roll((event&r.gt(0)).astype(float)),
            'freq_down':roll((event&r.lt(0)).astype(float))}


def build(d):
    z=pd.read_parquet(ROOT/'research/results/research_monthly_hierarchy_results/feature_panel.parquet')
    f=frequencies(d)
    for name,frame in f.items():
        z[name]=[frame.at[r.signal,r.code] for r in z.itertuples()]
    before=len(z);z=z.dropna(subset=list(f)).copy()
    z['freq_balance']=z.freq_up-z.freq_down
    z['target']=z.forward_month-z.groupby(['signal','industry']).forward_month.transform('mean')
    j=len(d['turn'])//2
    prefix=frequencies({k:v.iloc[:j+1] for k,v in d.items()})
    for name in f:np.testing.assert_allclose(prefix[name].iloc[-1],f[name].iloc[j],equal_nan=True)
    # A constant-turnover series must have zero events; one isolated doubling contributes 1/20.
    ix=pd.bdate_range('2020-01-01',periods=65);t=pd.DataFrame(1.,index=ix,columns=['x'])
    px=pd.DataFrame(np.exp(np.arange(65)*.001),index=ix,columns=['x'])
    test=frequencies({'turn':t,'adj_close':px});assert test['freq_total'].iloc[-1,0]==0
    t.iloc[-1,0]=2.;test=frequencies({'turn':t,'adj_close':px})
    assert np.isclose(test['freq_total'].iloc[-1,0],.05) and np.isclose(test['freq_up'].iloc[-1,0],.05)
    z.to_parquet(OUT/'feature_panel.parquet',index=False)
    return z,before-len(z)


def predict(z):
    raw=previous.BASE+['ret1','anomaly1','anomaly5','range_relative','freq_total','freq_balance']
    x=z.groupby(['signal','industry'])[raw].rank(pct=True)-.5
    x['day_direction']=np.sign(z.ret1)
    x['direction_x_anomaly']=x.day_direction*(x.anomaly1+.5)
    x['direction_x_anomaly_x_range']=x.day_direction*(x.anomaly1+.5)*(x.range_relative+.5)
    old=previous.BASE+previous.ANOMALY+previous.RANGE
    models={'base_ridge':old,'anomaly_ridge':old+['freq_total'],'full_ridge':old+['freq_total','freq_balance']}
    z=z.copy();audit=[];coefs=[]
    for name in models:z[name]=np.nan
    for year in range(2020,int(z.entry.dt.year.max())+1):
        test=z[z.entry.dt.year.eq(year)]
        if test.empty:continue
        cutoff=test.signal.min();train=z[z.exit.lt(cutoff)&z.target.notna()]
        if train.signal.nunique()<36:continue
        w=1/(train.groupby('signal').industry.transform('nunique')*train.groupby(['signal','industry']).code.transform('size'));w/=w.mean()
        for name,cols in models.items():
            m=Ridge(alpha=100).fit(x.loc[train.index,cols],train.target,sample_weight=w)
            z.loc[test.index,name]=m.predict(x.loc[test.index,cols])
            coefs.extend([[year,name,c,v] for c,v in zip(cols,m.coef_)])
        assert train.exit.max()<cutoff
        audit.append([year,cutoff,train.exit.max(),train.signal.nunique(),len(train)])
    pd.DataFrame(audit,columns=['year','cutoff','last_training_exit','training_months','training_rows']).to_csv(OUT/'training_audit.csv',index=False)
    pd.DataFrame(coefs,columns=['year','model','feature','coefficient']).to_csv(OUT/'coefficients.csv',index=False)
    z['low_turn']=-x.turn20;z['frequency_high']=x.freq_total;z['frequency_low']=-x.freq_total
    z['frequency_up']=x.freq_balance
    z=z[z.entry.dt.year.ge(2020)&z.full_ridge.notna()].copy()
    oldchoices=pd.read_csv(ROOT/'research/results/research_monthly_hierarchy_results/sector_choices.csv',parse_dates=['signal'])
    selections=oldchoices[oldchoices.selected].groupby('signal').industry.apply(list).to_dict()
    rows=[];kept=[]
    for signal,g in z.groupby('signal'):
        selected=selections[signal]
        if any(g[g.industry.eq(ind)].shape[0]<4 for ind in selected):continue
        kept.append(signal)
        def add(name,b,weight):
            for r in b.itertuples():rows.append([name,signal,r.entry,r.exit,r.code,r.industry,weight])
        for ind,b in g.groupby('industry'):add('all_industry_equal',b,1/g.industry.nunique()/len(b))
        for ind in selected:
            b=g[g.industry.eq(ind)];add('selected_industry_all',b,.2/len(b))
            for rule in ['low_turn','frequency_high','frequency_low','frequency_up']+list(models):
                add('selected_'+rule,b.sort_values([rule,'code'],ascending=[False,True]).iloc[:4],.05)
    z=z[z.signal.isin(kept)];h=pd.DataFrame(rows,columns=['strategy','signal','entry','exit','code','industry','weight'])
    z.to_parquet(OUT/'scored_panel.parquet',index=False);h.to_parquet(OUT/'planned_holdings.parquet',index=False)
    for name,g in h.groupby('strategy'):
        assert np.allclose(g.groupby('entry').weight.sum(),1)
        if name.startswith('selected_'):
            assert np.allclose(g.groupby(['entry','industry']).weight.sum(),.2)
            if name!='selected_industry_all':assert g.groupby('entry').size().eq(20).all()
    return z,h


def diagnostics(z):
    records=[];dist=[]
    for signal,g in z.groupby('signal'):
        dist.append([signal,len(g),g.freq_total.mean(),g.freq_total.median(),(g.freq_total==0).mean(),g.freq_up.mean(),g.freq_down.mean()])
        for target in ['forward_first5','forward_rest','forward_month']:
            for name in ['anomaly1','freq_total','freq_up','freq_down','freq_balance']:
                b=g[[name,target,'industry']].dropna()
                x=b.groupby('industry')[name].rank(pct=True);x-=x.groupby(b.industry).transform('mean')
                y=b.groupby('industry')[target].rank(pct=True);y-=y.groupby(b.industry).transform('mean')
                records.append([signal,name,target,x.corr(y)])
    ic=pd.DataFrame(records,columns=['signal','factor','target','ic']);ic.to_csv(OUT/'factor_ic.csv',index=False)
    ic.groupby(['factor','target']).agg(months=('ic','size'),mean_ic=('ic','mean'),hac_t=('ic',lambda a:hac(a,lag=3))).to_csv(OUT/'factor_summary.csv')
    pd.DataFrame(dist,columns=['signal','n','mean_frequency','median_frequency','zero_fraction','mean_up_frequency','mean_down_frequency']).to_csv(OUT/'frequency_distribution.csv',index=False)


def main():
    OUT.mkdir(exist_ok=True);engine_checks();d,dates,_=load();z,dropped=build(d);z,h=predict(z);diagnostics(z)
    # Reuse the identical account evaluator, redirecting only this process's output directory.
    previous.OUT=OUT;previous.evaluate(d,dates,h)
    audit={'months':z.signal.nunique(),'stock_months':len(z),'dropped_historical_rows_missing_frequency':dropped,
           'missing_future_labels_retained':int(z.forward_month.isna().sum()),
           'event':'turnover / mean(previous20 turnover) >= 1.5',
           'frequency':'last20 market sessions including signal day; all20 event observations required; missing is not zero',
           'direction':'sign of adjusted daily return on each event date, not sign of monthly return',
           'models':'base=previous full13 features; anomaly=base+frequency; full=base+frequency+up-minus-down frequency',
           'checks':['constant turnover zero events','isolated doubling one event /20','future-prefix invariance','training exit before signal','fixed previous industry sets','20 names, industry20%, total100%','daily/monthly accounting'],
           'limitations':['Same historical CSI300, 81 previously explored months; no pristine holdout or multiple-test correction',
                          'Identical execution, corporate-action, stale-quote, lot-size and cost limitations as monthly hierarchy',
                          'Ties in discrete frequency ranks broken by code; 1.5 threshold fixed, no optimization']}
    (OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
