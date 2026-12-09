"""Monthly peer-relative turnover events; fixed historical sector allocations."""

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
import research_monthly_hierarchy as old
from research_monthly_frequency import frequencies
from research_weekly_stocks import load, engine_checks
from research_context import hac

ROOT=PROJECT_ROOT
OUT=ROOT/'research/results/research_monthly_peer_turnover_results'
PEER=['peer_log_anomaly','idiosyncratic_frequency','common_frequency','relative_up_frequency','relative_down_frequency','relative_event_balance']

def peer_features(d):
    t=d['turn'];a=t/t.shift(1).rolling(20,min_periods=20).mean().where(lambda x:x>1e-8)
    ret=d['adj_close'].pct_change(fill_method=None)
    m=pd.read_parquet(ROOT/'research/results/research_industry_results/daily_industry_map.parquet').copy()
    for name,frame in [('a',a),('r',ret)]:
        s=frame.rename_axis(index='date',columns='code').stack().rename(name).reset_index()
        m=m.merge(s,on=['date','code'],how='left',validate='one_to_one')
    m['la']=np.log(m.a.where(m.a>0));key=['date','industry']
    # Leave the stock itself out of both contemporaneous peer estimates.
    for col in ['la','r']:
        grp=m.groupby(key)[col];n=grp.transform('count')-m[col].notna().astype(int)
        m['peer_'+col]=((grp.transform('sum')-m[col])/n).where(n>=4)
    m['peer_log_anomaly']=m.la-m.peer_la
    valid=m[['la','r','peer_la','peer_r']].notna().all(axis=1)
    own=m.a.ge(1.5);relative=m.peer_log_anomaly.ge(np.log(1.5))
    events={'idiosyncratic_frequency':own&relative,'common_frequency':own&m.peer_la.ge(np.log(1.5)),
            'relative_up_frequency':own&relative&m.r.gt(m.peer_r),
            'relative_down_frequency':own&relative&m.r.lt(m.peer_r)}
    result={'peer_log_anomaly':m.pivot(index='date',columns='code',values='peer_log_anomaly').reindex(t.index)}
    for name,event in events.items():
        m[name]=event.astype(float).where(valid)
        wide=m.pivot(index='date',columns='code',values=name).reindex(index=t.index,columns=t.columns)
        result[name]=wide.rolling(20,min_periods=20).mean()
    result['relative_event_balance']=result['relative_up_frequency']-result['relative_down_frequency']
    return result

def run():
    OUT.mkdir(exist_ok=True);engine_checks();d,dates,_=load()
    z=pd.read_parquet(ROOT/'research/results/research_monthly_hierarchy_results/feature_panel.parquet')
    f={**frequencies(d),**peer_features(d)}
    for name,frame in f.items():z[name]=[frame.at[r.signal,r.code] if r.code in frame.columns else np.nan for r in z.itertuples()]
    before=len(z);z=z.dropna(subset=list(f)).copy();feature_dropped=before-len(z);z['freq_balance']=z.freq_up-z.freq_down
    z['target']=z.forward_month-z.groupby(['signal','industry']).forward_month.transform('mean')
    # A common subtraction does not change within-industry anomaly ranks.
    check=z.groupby(['signal','industry']).anomaly1.transform('median')
    np.testing.assert_allclose(z.groupby(['signal','industry']).anomaly1.rank(),(z.anomaly1-check).groupby([z.signal,z.industry]).rank())
    base=old.BASE+old.ANOMALY+old.RANGE+['freq_total','freq_balance']
    raw=old.BASE+['ret1','anomaly1','anomaly5','range_relative','freq_total','freq_balance']+PEER
    x=z.groupby(['signal','industry'])[raw].rank(pct=True)-.5
    x['day_direction']=np.sign(z.ret1);x['direction_x_anomaly']=x.day_direction*(x.anomaly1+.5)
    x['direction_x_anomaly_x_range']=x.direction_x_anomaly*(x.range_relative+.5)
    models={'base_ridge':base,'anomaly_ridge':base+PEER[:3],'full_ridge':base+PEER}
    audit=[];coefs=[]
    for name in models:z[name]=np.nan
    for year in range(2020,int(z.entry.dt.year.max())+1):
        test=z[z.entry.dt.year.eq(year)]
        if test.empty:continue
        cutoff=test.signal.min();tr=z[z.exit.lt(cutoff)&z.target.notna()]
        if tr.signal.nunique()<36:continue
        w=1/(tr.groupby('signal').industry.transform('nunique')*tr.groupby(['signal','industry']).code.transform('size'));w/=w.mean()
        for name,cols in models.items():
            model=Ridge(alpha=100).fit(x.loc[tr.index,cols],tr.target,sample_weight=w)
            z.loc[test.index,name]=model.predict(x.loc[test.index,cols])
            coefs.extend([[year,name,c,v] for c,v in zip(cols,model.coef_)])
        assert tr.exit.max()<cutoff
        audit.append([year,cutoff,tr.exit.max(),tr.signal.nunique(),len(tr)])
    z=z[z.entry.dt.year.ge(2020)&z.full_ridge.notna()].copy()
    z['low_turn']=-x.turn20;z['idiosyncratic']=x.idiosyncratic_frequency
    z['common']=x.common_frequency;z['relative_up']=x.relative_event_balance;z['relative_down']=-x.relative_event_balance
    choices=pd.read_csv(ROOT/'research/results/research_monthly_hierarchy_results/sector_choices.csv',parse_dates=['signal'])
    choices=choices[choices.selected].groupby('signal').industry.apply(list).to_dict()
    plans=[];kept=[]
    for signal,g in z.groupby('signal'):
        selected=choices[signal]
        if any(sum(g.industry.eq(i))<4 for i in selected):continue
        kept.append(signal)
        def add(name,b,w):
            for r in b.itertuples():plans.append([name,signal,r.entry,r.exit,r.code,r.industry,w])
        for ind,b in g.groupby('industry'):add('all_industry_equal',b,1/g.industry.nunique()/len(b))
        for ind in selected:
            b=g[g.industry.eq(ind)];add('selected_industry_all',b,.2/len(b))
            for rule in ['low_turn','idiosyncratic','common','relative_up','relative_down']+list(models):
                add('selected_'+rule,b.sort_values([rule,'code'],ascending=[False,True]).head(4),.05)
    z=z[z.signal.isin(kept)];h=pd.DataFrame(plans,columns=['strategy','signal','entry','exit','code','industry','weight'])
    assert np.allclose(h.groupby(['strategy','entry']).weight.sum(),1)
    z.to_parquet(OUT/'scored_panel.parquet',index=False);h.to_parquet(OUT/'planned_holdings.parquet',index=False)
    pd.DataFrame(audit,columns=['year','cutoff','last_training_exit','training_months','training_rows']).to_csv(OUT/'training_audit.csv',index=False)
    pd.DataFrame(coefs,columns=['year','model','feature','coefficient']).to_csv(OUT/'coefficients.csv',index=False)
    records=[]
    for signal,g in z.groupby('signal'):
        for factor in PEER:
            b=g[[factor,'forward_month','industry']].dropna()
            xr=b.groupby('industry')[factor].rank(pct=True);yr=b.groupby('industry').forward_month.rank(pct=True)
            xr-=xr.groupby(b.industry).transform('mean');yr-=yr.groupby(b.industry).transform('mean')
            records.append([signal,factor,xr.corr(yr)])
    ic=pd.DataFrame(records,columns=['signal','factor','ic']);ic.to_csv(OUT/'factor_ic.csv',index=False)
    ic.groupby('factor').agg(mean_ic=('ic','mean'),hac_t=('ic',lambda s:hac(s,lag=3))).to_csv(OUT/'factor_summary.csv')
    old.OUT=OUT;old.evaluate(d,dates,h)
    (OUT/'audit.json').write_text(json.dumps({'months':z.signal.nunique(),'stock_months':len(z),'rows_missing_new_features':feature_dropped,'rows_excluded_including_training_history':before-len(z),
        'missing_future_labels_retained':int(z.forward_month.isna().sum()),'data_end':str(dates.max().date()),
        'definitions':{'own_event':'turnover / prior20 mean >=1.5','peer':'leave-one-out mean log abnormal turnover, minimum4 valid peers',
        'idiosyncratic':'own event AND own abnormal turnover / peer geometric mean >=1.5',
        'common':'own event AND peer geometric mean >=1.5','direction':'stock daily return minus leave-one-out peer mean'},
        'limitations':['Previously explored historical CSI300 pool, not a pristine holdout','Historical industry restatement and membership snapshot limitations',
        'No market-cap control available in current daily_basic data','Unresolved corporate actions, stale quotes, lots and simplified cost assumptions',
        'Discrete-frequency ties broken by stock code; exploratory comparisons without multiple-test correction']},ensure_ascii=False,indent=2),encoding='utf8')

if __name__=='__main__':
    with threadpool_limits(limits=1):run()
