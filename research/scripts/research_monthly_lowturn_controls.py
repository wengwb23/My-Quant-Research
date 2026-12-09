"""Separate low turnover from size, volatility and market exposures; fixed universe."""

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
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
import research_monthly_lowturn_pressure as account
from research_context import hac
from research_weekly_stocks import load,engine_checks

ROOT=PROJECT_ROOT
OUT=ROOT/'research/results/research_monthly_lowturn_controls_results'
PREV=ROOT/'research/results/research_monthly_lowturn_pressure_results'

def historical_beta(px,market):
    y=px.pct_change(fill_method=None)
    x=pd.DataFrame(np.broadcast_to(market.reindex(y.index).to_numpy()[:,None],y.shape),index=y.index,columns=y.columns)
    x=x.where(y.notna());y=y.where(x.notna());avg=lambda v:v.rolling(120,min_periods=60).mean()
    return (avg(x*y)-avg(x)*avg(y))/(avg(x*x)-avg(x)**2).where(lambda v:v>1e-10)

def prepare(d):
    z=pd.read_parquet(PREV/'scored_panel.parquet').sort_values(['signal','industry','code']).reset_index(drop=True)
    b=pd.read_parquet(ROOT/'data/benchmark.parquet').set_index('date').close.sort_index()
    market=b.pct_change(fill_method=None);beta=historical_beta(d['adj_close'],market)
    cut=pd.Timestamp('2021-12-31');prefix=historical_beta(d['adj_close'].loc[:cut],market.loc[:cut])
    np.testing.assert_allclose(beta.loc[cut],prefix.loc[cut],equal_nan=True)
    z['beta120']=[beta.at[r.signal,r.code] for r in z.itertuples()]
    missing=int(z.beta120.isna().sum())
    # Preserve the common universe; any missing beta is marked and imputed contemporaneously.
    z['beta_missing']=z.beta120.isna().astype(int)
    z.beta120=z.beta120.fillna(z.groupby(['signal','industry']).beta120.transform('median'))
    z.beta120=z.beta120.fillna(z.groupby('signal').beta120.transform('median'))
    assert z.beta120.notna().all()
    raw=['turn20','log_size','vol20','beta120','ret20']
    ranks=z.groupby(['signal','industry'])[raw].rank(pct=True)
    for name in raw:z['rank_'+name]=ranks[name]
    z['low_turn']=-ranks.turn20;z['large_size']=ranks.log_size;z['low_vol']=-ranks.vol20
    for name in ['residual_size_vol','residual_full']:z[name]=np.nan
    for signal,g in z.groupby('signal'):
        r=ranks.loc[g.index]-ranks.loc[g.index].groupby(g.industry).transform('mean')
        for name,cols in [('residual_size_vol',['log_size','vol20']),('residual_full',['log_size','vol20','beta120','ret20'])]:
            x=np.column_stack([np.ones(len(g)),r[cols],g.beta_missing]);y=-r.turn20.to_numpy()
            residual=y-x@np.linalg.lstsq(x,y,rcond=None)[0]
            z.loc[g.index,name]=residual
            # Orthogonality holds for the diagnostic signal, not necessarily for top-four holdings.
            np.testing.assert_allclose(x.T@residual,0,atol=1e-8)
    return z,missing

def plans(z):
    rows=[];pairs=[]
    for signal,g in z[z.selected_sector].groupby('signal'):
        assert g.industry.nunique()==5
        for industry,b in g.groupby('industry'):
            def add(name,picked,weights=None):
                for j,r in enumerate(picked.itertuples()):rows.append([name,r.signal,r.entry,r.exit,r.code,r.industry,.2/len(picked) if weights is None else weights[j]])
            add('industry_equal',b)
            for rule in ['low_turn','large_size','low_vol','residual_size_vol','residual_full']:
                add(rule,b.sort_values([rule,'code'],ascending=[False,True]).head(4))
            treated=b.sort_values(['low_turn','code'],ascending=[False,True]).head(4)
            controls=b[~b.code.isin(treated.code)].sort_values('code')
            assert len(controls)>0
            cols=['rank_log_size','rank_vol20','rank_beta120']
            distance=((treated[cols].to_numpy()[:,None,:]-controls[cols].to_numpy()[None,:,:])**2).sum(axis=2)
            if len(controls)>=4:
                ti,ci=linear_sum_assignment(distance);method='without_replacement'
            else:
                ti=np.arange(4);ci=distance.argmin(axis=1);method='with_replacement_sparse_industry'
            for i,j in zip(ti,ci):
                t=treated.iloc[i];c=controls.iloc[j]
                add('matched_controls',controls.iloc[[j]],[.05])
                gaps=t[cols].to_numpy(dtype=float)-c[cols].to_numpy(dtype=float)
                pairs.append([signal,industry,t.code,c.code,method,float(np.sqrt(distance[i,j]/3)),*gaps,
                              t.forward_month-c.forward_month])
    h=pd.DataFrame(rows,columns=['strategy','signal','entry','exit','code','industry','weight'])
    h=h.groupby(['strategy','signal','entry','exit','code','industry'],as_index=False).weight.sum()
    assert np.allclose(h.groupby(['strategy','entry']).weight.sum(),1)
    assert np.allclose(h.groupby(['strategy','entry','industry']).weight.sum(),.2)
    a=pd.DataFrame(pairs,columns=['signal','industry','treated_code','control_code','method','rms_rank_distance','size_rank_gap','vol_rank_gap','beta_rank_gap','gross_forward_difference'])
    return h,a

def diagnostics(z):
    rows=[]
    for scope,b in [('all',z),('five',z[z.selected_sector])]:
        for signal,g in b.groupby('signal'):
            for name,cols in [('uncontrolled',[]),('size_vol',['log_size','vol20']),('full',['log_size','vol20','beta120','ret20'])]:
                q=g[['industry','turn20','forward_month']+cols].dropna()
                ranks=q.groupby('industry')[['turn20','forward_month']+cols].rank(pct=True)
                ranks-=ranks.groupby(q.industry).transform('mean')
                x=np.column_stack([np.ones(len(q)),ranks[cols]])
                residual=lambda v:v-x@np.linalg.lstsq(x,v,rcond=None)[0]
                xx=residual(-ranks.turn20.to_numpy());yy=residual(ranks.forward_month.to_numpy())
                rows.append([scope,signal,name,len(q),np.corrcoef(xx,yy)[0,1]])
    a=pd.DataFrame(rows,columns=['scope','signal','controls','n','ic']);a.to_csv(OUT/'factor_ic.csv',index=False)
    summary=[]
    for period,b in [('all',a),('2020_2022',a[a.signal.dt.year<=2022]),('2023_2026',a[a.signal.dt.year>=2023])]:
        for (scope,ctrl),g in b.groupby(['scope','controls']):summary.append([period,scope,ctrl,len(g),g.ic.mean(),hac(g.ic,lag=3)])
    pd.DataFrame(summary,columns=['period','scope','controls','months','mean_ic','hac_t']).to_csv(OUT/'factor_summary.csv',index=False)

def compare(c):
    rows=[];years=[]
    for cost,g in c.groupby('roundtrip_bps'):
        w=g.pivot(index='month_end',columns='strategy',values='return')
        pairs=[('low_turn',b) for b in ['industry_equal','large_size','low_vol','matched_controls']]
        pairs += [(a,'low_turn') for a in ['residual_size_vol','residual_full']]
        for strategy,benchmark in pairs:
            diff=w[strategy]-w[benchmark];v=diff.to_numpy();n=len(v);rng=np.random.default_rng(42)
            bs=[v[((rng.integers(0,n,int(np.ceil(n/6)))[:,None]+np.arange(6))%n).ravel()[:n]].mean() for _ in range(2000)]
            lo,hi=np.quantile(bs,[.025,.975]);rows.append([strategy,benchmark,cost,n,diff.mean(),hac(diff,lag=3),lo,hi])
            for year,q in diff.groupby(diff.index.year):years.append([strategy,benchmark,cost,year,len(q),q.mean()])
    pd.DataFrame(rows,columns=['strategy','benchmark','roundtrip_bps','months','mean_active','hac_t','ci_low','ci_high']).to_csv(OUT/'paired_comparisons.csv',index=False)
    pd.DataFrame(years,columns=['strategy','benchmark','roundtrip_bps','year','months','mean_active']).to_csv(OUT/'yearly_comparisons.csv',index=False)

def hac_regression(y,x,lag=3):
    x=np.column_stack([np.ones(len(y)),x]);y=np.asarray(y);n,k=x.shape
    inv=np.linalg.pinv(x.T@x);b=inv@x.T@y;res=y-x@b;scores=x*res[:,None];meat=scores.T@scores
    for j in range(1,lag+1):
        cross=scores[j:].T@scores[:-j];meat+=(1-j/(lag+1))*(cross+cross.T)
    cov=inv@meat@inv*n/(n-k);se=np.sqrt(np.maximum(np.diag(cov),0))
    return b,se

def attribution(c):
    w=c[c.roundtrip_bps.eq(20)].pivot(index='month_end',columns='strategy',values='return')
    b=pd.read_parquet(ROOT/'data/benchmark.parquet').set_index('date').close.sort_index()
    market=b.groupby(b.index.to_period('M')).last().pct_change(fill_method=None)
    factors=pd.DataFrame(index=w.index);factors['market']=market.reindex(w.index.to_period('M')).to_numpy()
    factors['industry']=w.industry_equal
    factors['large_style']=w.large_size-w.industry_equal;factors['lowvol_style']=w.low_vol-w.industry_equal
    assert factors.notna().all().all()
    rows=[]
    for name in ['low_turn','residual_size_vol','residual_full']:
        for model,cols in [('market',['market']),('market_industry',['market','industry']),('market_industry_styles',list(factors.columns))]:
            coef,se=hac_regression(w[name].to_numpy(),factors[cols].to_numpy())
            for term,v,s in zip(['intercept']+cols,coef,se):rows.append([name,model,term,len(w),v,s,v/s if s>0 else np.nan])
    pd.DataFrame(rows,columns=['strategy','model','term','months','coefficient','hac_se','hac_t']).to_csv(OUT/'attribution.csv',index=False)
    pd.concat([w,factors.add_prefix('factor_')],axis=1).to_csv(OUT/'attribution_inputs.csv')

def main():
    OUT.mkdir(exist_ok=True);engine_checks();d,dates,_=load();z,missing=prepare(d);h,pairs=plans(z)
    blind=z.copy();blind[['forward_month','forward_first5','forward_rest','target']]=np.nan
    hb,_=plans(blind);pd.testing.assert_frame_equal(h,hb)
    old=pd.read_parquet(PREV/'planned_holdings.parquet');cols=['signal','entry','exit','code','industry','weight']
    pd.testing.assert_frame_equal(old[old.strategy.eq('five_low_turn')][cols].sort_values(['entry','code']).reset_index(drop=True),h[h.strategy.eq('low_turn')][cols].sort_values(['entry','code']).reset_index(drop=True))
    z.to_parquet(OUT/'scored_panel.parquet',index=False);h.to_parquet(OUT/'planned_holdings.parquet',index=False);pairs.to_csv(OUT/'matched_pairs.csv',index=False)
    diagnostics(z);account.OUT=OUT;s,c=account.evaluate(d,dates,h);compare(c);attribution(c)
    old_s=pd.read_csv(PREV/'summary.csv');expected=old_s[old_s.strategy.eq('five_low_turn')&old_s.roundtrip_bps.eq(20)].cagr.iloc[0]
    np.testing.assert_allclose(expected,s[s.strategy.eq('low_turn')&s.roundtrip_bps.eq(20)].cagr.iloc[0])
    audit={'signal_months':z.signal.nunique(),'calendar_months':c.month_end.nunique(),'stock_months':len(z),'missing_beta_imputed':missing,
       'beta':'trailing120 sessions,minimum60 paired daily returns; covariance/variance on same observed pairs',
       'matching':'same industry; nonselected stocks only; minimize sum squared size/vol/beta ranks; without replacement if >=4 controls, else nearest with replacement',
       'checks':['beta prefix invariance','signal residual orthogonality','future-label-blind holdings','exact prior low-turnover holdings and CAGR reproduction','account checks and daily/monthly wealth reconciliation'],
       'limitations':['Previously explored history, no pristine holdout','Sparse-industry matching can have poor common support and concentrated controls',
        'Residual signal is orthogonal before selection, not necessarily after top-four portfolio selection','Attribution is explanatory; price-index proxy and internal styles are not investable neutral alpha',
        'Historical industry/membership, corporate actions, stale quotes, lots and impact limitations persist']}
    (OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
    print(s[s.roundtrip_bps.eq(20)].to_string(index=False),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
