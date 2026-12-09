"""Fixed turnover hypotheses, size controls, annual walk-forward and funded accounts."""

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
from scipy.stats import norm
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import research_monthly_hierarchy as old
from research_monthly_peer_turnover import peer_features, PEER
from research_monthly_frequency import frequencies
from research_weekly_stocks import load,engine_checks
from research_context import hac

ROOT=PROJECT_ROOT
OUT=ROOT/'research/results/research_monthly_turnover_candidates_results'
NEW=['quiet_surge','cooling','signed_pressure','price_stall','downside_pressure','rare_surge']
SIGN={'quiet_surge':1,'cooling':1,'signed_pressure':-1,'price_stall':1,'downside_pressure':1,'rare_surge':1}

def candidates(d):
    t=d['turn'];a=t/t.shift(1).rolling(20,min_periods=20).mean().where(lambda v:v>1e-8)
    mapping=pd.read_parquet(ROOT/'research/results/research_industry_results/daily_industry_map.parquet')
    r=d['adj_close'].pct_change(fill_method=None)
    long=r.rename_axis(index='date',columns='code').stack().rename('r').reset_index()
    m=mapping.merge(long,on=['date','code'],how='left',validate='one_to_one')
    g=m.groupby(['date','industry']).r;n=g.transform('count')-m.r.notna().astype(int)
    m['relative']=(m.r-(g.transform('sum')-m.r)/n).where(n>=4)
    residual=m.pivot(index='date',columns='code',values='relative').reindex(index=t.index,columns=t.columns)
    scale=residual.shift(1).rolling(20,min_periods=20).std().where(lambda v:v>1e-8)
    u=residual/scale;la=np.log(a.where(a>0)).clip(lower=0)
    positive=lambda v:v.where(v>1e-8)
    # Background deliberately excludes the entire recent20-day event window.
    background=t.shift(20).rolling(60,min_periods=60).mean()
    f={'background_turn':background,'surge_strength':la.rolling(20,min_periods=20).max(),
       'cooling':np.log(positive(t.shift(5).rolling(20,min_periods=20).mean())/positive(t.rolling(5,min_periods=5).mean())),
       'signed_pressure':(la*u).rolling(20,min_periods=20).mean(),
       'price_stall':(la/(1+u.abs())).rolling(20,min_periods=20).mean(),
       'downside_pressure':(la*(-u).clip(lower=0)).rolling(20,min_periods=20).mean(),
       'rare_surge':la.rolling(5,min_periods=5).max()/(1+a.shift(5).ge(1.5).astype(float).where(a.shift(5).notna()).rolling(20,min_periods=20).sum())}
    return f

def build(d):
    z=pd.read_parquet(ROOT/'research/results/research_monthly_hierarchy_results/feature_panel.parquet')
    f={**frequencies(d),**peer_features(d),**candidates(d)}
    for name,frame in f.items():z[name]=[frame.at[r.signal,r.code] for r in z.itertuples()]
    size=pd.read_parquet(ROOT/'data/monthly_stock_size/monthly_size.parquet')
    z=z.merge(size[['signal','code','circ_mv','total_mv']],on=['signal','code'],how='left',validate='one_to_one')
    n=len(z);missing_size=int(z.circ_mv.isna().sum())
    z=z.replace([np.inf,-np.inf],np.nan).dropna(subset=list(f)+['circ_mv']).copy()
    z=z[z.circ_mv.gt(0)].copy();z['log_size']=np.log(z.circ_mv);z['freq_balance']=z.freq_up-z.freq_down
    ranks=z.groupby(['signal','industry'])[['background_turn','surge_strength']].rank(pct=True)
    z['quiet_surge']=(1-ranks.background_turn)*ranks.surge_strength
    z['target']=z.forward_month-z.groupby(['signal','industry']).forward_month.transform('mean')
    z.to_parquet(OUT/'feature_panel.parquet',index=False)
    return z,{'original_rows':n,'missing_size_rows':missing_size,'missing_feature_rows':n-len(z)}

def predict(z):
    base=old.BASE+old.ANOMALY+old.RANGE+['freq_total','freq_balance']+PEER
    raw=list(dict.fromkeys(old.BASE+['ret1','anomaly1','anomaly5','range_relative','freq_total','freq_balance']+PEER+['log_size']+NEW))
    x=z.groupby(['signal','industry'])[raw].rank(pct=True)-.5
    x['day_direction']=np.sign(z.ret1);x['direction_x_anomaly']=x.day_direction*(x.anomaly1+.5)
    x['direction_x_anomaly_x_range']=x.direction_x_anomaly*(x.range_relative+.5)
    models={'previous_ridge':base,'base_ridge':base+['log_size'],
            'anomaly_ridge':base+['log_size','quiet_surge','cooling'],'full_ridge':base+['log_size']+NEW}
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
            if year==2020:
                labels=z.target.copy();labels.loc[z.exit.ge(cutoff)]=np.nan
                check=Ridge(alpha=100).fit(x.loc[tr.index,cols],labels.loc[tr.index],sample_weight=w)
                np.testing.assert_allclose(model.predict(x.loc[test.index,cols]),check.predict(x.loc[test.index,cols]))
        assert tr.exit.max()<cutoff
        audit.append([year,cutoff,tr.exit.max(),tr.signal.nunique(),len(tr)])
    z['low_turn']=-x.turn20
    # Each hypothesis has a fixed intended direction, no selection on test outcomes.
    for f in NEW:z['blend_'+f]=.5*(-x.turn20)+.5*SIGN[f]*x[f]
    z['pure_cooling']=x.cooling;z['pure_quiet_surge']=x.quiet_surge
    z=z[z.entry.dt.year.ge(2020)&z.full_ridge.notna()].copy()
    choices=pd.read_csv(ROOT/'research/results/research_monthly_hierarchy_results/sector_choices.csv',parse_dates=['signal'])
    choices=choices[choices.selected].groupby('signal').industry.apply(list).to_dict()
    rows=[];kept=[]
    for signal,g in z.groupby('signal'):
        selected=choices[signal]
        if any(sum(g.industry.eq(ind))<4 for ind in selected):continue
        kept.append(signal)
        def add(name,b,w):
            for r in b.itertuples():rows.append([name,signal,r.entry,r.exit,r.code,r.industry,w])
        for ind,b in g.groupby('industry'):add('all_industry_equal',b,1/g.industry.nunique()/len(b))
        for ind in selected:
            b=g[g.industry.eq(ind)];add('selected_industry_all',b,.2/len(b))
            for rule in ['low_turn','pure_cooling','pure_quiet_surge']+['blend_'+f for f in NEW]+list(models):
                add('selected_'+rule,b.sort_values([rule,'code'],ascending=[False,True]).head(4),.05)
    z=z[z.signal.isin(kept)];h=pd.DataFrame(rows,columns=['strategy','signal','entry','exit','code','industry','weight'])
    assert np.allclose(h.groupby(['strategy','entry']).weight.sum(),1)
    assert np.allclose(h[h.strategy.str.startswith('selected_')].groupby(['strategy','entry','industry']).weight.sum(),.2)
    z.to_parquet(OUT/'scored_panel.parquet',index=False);h.to_parquet(OUT/'planned_holdings.parquet',index=False)
    pd.DataFrame(audit,columns=['year','cutoff','last_training_exit','training_months','training_rows']).to_csv(OUT/'training_audit.csv',index=False)
    pd.DataFrame(coefs,columns=['year','model','feature','coefficient']).to_csv(OUT/'coefficients.csv',index=False)
    return z,h

def diagnostics(z):
    records=[];controls=['log_size','turn20','vol20','ret5','ret20','anomaly1','anomaly5','freq_total']
    for signal,g in z.groupby('signal'):
        for factor in NEW:
            b=g[[factor,'forward_month','industry']+controls].dropna()
            rank=b.groupby('industry')[[factor,'forward_month']+controls].rank(pct=True)
            rank-=rank.groupby(b.industry).transform('mean')
            # FWL on contemporaneous cross section, only for retrospective factor diagnostics.
            c=np.column_stack([np.ones(len(b)),rank[controls].to_numpy()])
            xx=rank[factor].to_numpy();yy=rank.forward_month.to_numpy()
            xr=xx-c@np.linalg.lstsq(c,xx,rcond=None)[0];yr=yy-c@np.linalg.lstsq(c,yy,rcond=None)[0]
            records.append([signal,factor,len(b),rank[factor].corr(rank.forward_month),np.corrcoef(xr,yr)[0,1]])
    a=pd.DataFrame(records,columns=['signal','factor','n','ic','partial_ic']);a.to_csv(OUT/'factor_ic.csv',index=False)
    rows=[]
    for period,part in [('all',a),('2020_2022',a[a.signal.dt.year<=2022]),('2023_2026',a[a.signal.dt.year>=2023])]:
        for name,g in part.groupby('factor'):
            t=hac(g.partial_ic,lag=3)
            rows.append([period,name,len(g),g.ic.mean(),g.partial_ic.mean(),t,2*norm.sf(abs(t))])
    s=pd.DataFrame(rows,columns=['period','factor','months','mean_ic','partial_ic','partial_hac_t','approx_p'])
    s['bh_q']=np.nan
    for _,g in s.groupby('period'):
        ix=g.approx_p.sort_values().index;adj=s.loc[ix,'approx_p'].to_numpy()*len(ix)/np.arange(1,len(ix)+1)
        s.loc[ix,'bh_q']=np.minimum.accumulate(adj[::-1])[::-1].clip(max=1)
    s.to_csv(OUT/'factor_summary.csv',index=False)

def main():
    OUT.mkdir(exist_ok=True);engine_checks();d,dates,_=load();z,coverage=build(d);z,h=predict(z);diagnostics(z)
    old.OUT=OUT;old.evaluate(d,dates,h)
    audit={'coverage':coverage,'months':z.signal.nunique(),'stock_months':len(z),'start':str(z.entry.min().date()),'end':str(z.exit.max().date()),
       'missing_future_labels_retained':int(z.forward_month.isna().sum()),'fixed_threshold':1.5,'new_factor_count':len(NEW),
       'training':'annual expanding Ridge alpha100; labels completed strictly before annual first signal; min36 months',
       'fees':'buy5bp sell15bp baseline; additional0/30bp scenarios',
       'limitations':['Previously explored history; chronological splits are stability diagnostics, not pristine holdouts',
          'Historical industry/membership and unresolved corporate-action/lot/impact limitations persist',
          'Size data queried now may contain historical revisions; no historical publication vintage',
          'BH adjustment covers six new single-factor tests, not the entire historical research search']}
    (OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
