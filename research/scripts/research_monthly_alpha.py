"""Monthly alpha experiment: fixed expanding-window supervised models.

All trades remain long-only, five ETFs, one complete calendar month, full liquidation.
"""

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
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from scipy.stats import spearmanr
from research_context import hac

ROOT=PROJECT_ROOT
OUT=ROOT/'research/results/research_monthly_alpha_results'
VOL=['vol20','vol20_to60','vol_expansion20','vov20','vol_surprise']
CONTEXT=['up_variance_share20','ret20','ret60','activity']


def features(px,amount):
    r=np.log(px/px.shift(1))
    v5=r.rolling(5,min_periods=5).std()
    v20=r.rolling(20,min_periods=20).std()
    v60=r.rolling(60,min_periods=60).std()
    return {'vol20':v20,'vol20_to60':v20/v60.where(lambda x:x>1e-8),
        'vol_expansion20':v20/v20.shift(20).where(lambda x:x>1e-8),
        'vov20':v5.rolling(20,min_periods=20).std()/v5.rolling(20,min_periods=20).mean().where(lambda x:x>1e-8),
        'vol_surprise':np.log(v20/v20.shift(1).rolling(120,min_periods=100).mean().where(lambda x:x>1e-8)),
        'up_variance_share20':r.where(r.gt(0),0).pow(2).rolling(20,min_periods=20).sum()/r.pow(2).rolling(20,min_periods=20).sum().where(lambda x:x>1e-12),
        'ret20':px/px.shift(20)-1,'ret60':px/px.shift(60)-1,
        'downside20':np.sqrt(r.where(r.lt(0),0).pow(2).rolling(20,min_periods=20).mean()),
        'activity':amount.rolling(5,min_periods=5).mean()/amount.shift(1).rolling(60,min_periods=50).mean().where(lambda x:x>1e-8)}


def build():
    c=pd.read_csv(ROOT/'research/results/research_monthly_results/monthly_cohorts.csv',parse_dates=['signal','entry','exit'])
    periods=c[c.strategy.eq('equal_all')&c.cost_bps.eq(5)].sort_values('entry')
    weights=pd.read_csv(ROOT/'research/results/research_monthly_results/monthly_weights.csv',parse_dates=['entry'])
    p=pd.read_parquet(ROOT/'data/sector_etfs/adjusted.parquet')
    dates=pd.DatetimeIndex(pd.read_parquet(ROOT/'data/benchmark.parquet').date.sort_values().unique())
    observed=p.pivot(index='date',columns='ts_code',values='adj_close').reindex(dates)
    px=observed.ffill(limit=5)
    amount=p.pivot(index='date',columns='ts_code',values='amount').reindex_like(px)
    f=features(px,amount)
    rows=[]
    for _,period in periods.iterrows():
        codes=weights[(weights.entry==period.entry)&weights.strategy.eq('equal_all')].etf
        g=pd.DataFrame({'signal':period.signal,'entry':period.entry,'exit':period.exit,'code':codes.to_numpy()})
        for name,frame in f.items():g[name]=frame.loc[period.signal,codes].to_numpy()
        g['fwd_return']=(px.loc[period.exit,codes]/px.loc[period.entry,codes]-1).to_numpy()
        rows.append(g)
    panel=pd.concat(rows,ignore_index=True).replace([np.inf,-np.inf],np.nan)
    # Models and baselines all use the same complete contemporaneous feature population.
    panel=panel.dropna(subset=VOL+CONTEXT+['fwd_return']).copy()
    n=panel.groupby('signal').signal.transform('size')
    panel=panel[n.ge(6)].copy()
    panel['excess_return']=panel.fwd_return-panel.groupby('signal').fwd_return.transform('mean')
    panel['raw_vol20']=panel.vol20
    panel[VOL+CONTEXT]=panel.groupby('signal')[VOL+CONTEXT].rank(pct=True)-.5
    ids=pd.get_dummies(panel.code,prefix='etf',dtype=float)
    panel=pd.concat([panel,ids],axis=1)
    j=len(px)//2
    past=features(px.iloc[:j+1],amount.iloc[:j+1])
    for name in f:np.testing.assert_allclose(f[name].iloc[j],past[name].iloc[-1],equal_nan=True)
    assert not panel.duplicated(['signal','code']).any()
    panel.to_parquet(OUT/'feature_panel.parquet',index=False)
    return panel,list(ids.columns),px,observed


def fit_model(name):
    if name=='context_tree':
        return HistGradientBoostingRegressor(max_iter=50,max_depth=2,max_leaf_nodes=4,min_samples_leaf=30,l2_regularization=10,random_state=42)
    return Ridge(alpha=10)


def predictions(panel,ids):
    sets={'industry_prior_ridge':ids,'volatility_ridge':ids+VOL,'context_ridge':ids+VOL+CONTEXT,'context_tree':ids+VOL+CONTEXT}
    predictions=[];audit=[];coefficients=[];test_checks=0
    for signal,g in panel.groupby('signal',sort=True):
        train=panel[(panel.signal<signal)&(panel.exit<signal)]
        if train.signal.nunique()<24 or len(train)<180:continue
        assert train.exit.max()<signal
        w=1/train.groupby('signal').signal.transform('size');w/=w.mean()
        z=g[['signal','entry','exit','code','fwd_return','excess_return','raw_vol20','downside20','vol20','vov20']].copy()
        for name,cols in sets.items():
            model=fit_model(name)
            model.fit(train[cols],train.excess_return,sample_weight=w)
            z[name]=model.predict(g[cols])
            if hasattr(model,'coef_'):
                for col,value in zip(cols,model.coef_):coefficients.append([signal,name,col,value])
            if test_checks==0:
                # Redact all current/future labels: the historical fit and its predictions must match.
                redacted=panel.copy()
                redacted.loc[redacted.signal.ge(signal),'excess_return']=999.
                history=redacted[(redacted.signal<signal)&(redacted.exit<signal)]
                check=fit_model(name).fit(history[cols],history.excess_return,sample_weight=w)
                np.testing.assert_allclose(check.predict(g[cols]),z[name],rtol=1e-10)
        test_checks+=1
        predictions.append(z)
        audit.append([signal,len(train),train.signal.nunique(),train.exit.max(),g.entry.iloc[0],g.exit.iloc[0]])
    pred=pd.concat(predictions,ignore_index=True)
    pred.to_parquet(OUT/'predictions.parquet',index=False)
    pd.DataFrame(audit,columns=['signal','train_rows','train_months','last_train_label_end','entry','exit']).to_csv(OUT/'training_audit.csv',index=False)
    pd.DataFrame(coefficients,columns=['signal','model','feature','coefficient']).to_csv(OUT/'coefficients.csv',index=False)
    return pred


def test(pred,px,observed):
    scores=['equal_all','low_vol5','downside_vol5','low_vol_stable5','industry_prior_ridge','volatility_ridge','context_ridge','context_tree']
    rows=[];paths=[];positions=[];ics=[]
    for signal,g in pred.groupby('signal',sort=True):
        entry,exit_date=g.entry.iloc[0],g.exit.iloc[0]
        for name in scores:
            if name=='equal_all':selected=g.code
            elif name=='low_vol5':selected=g.sort_values(['raw_vol20','code'],kind='stable').code.iloc[:5]
            elif name=='downside_vol5':selected=g.sort_values(['downside20','code'],kind='stable').code.iloc[:5]
            elif name=='low_vol_stable5':
                scored=g.assign(score=-(g.vol20+g.vov20))
                selected=scored.sort_values(['score','code'],ascending=[False,True],kind='stable').code.iloc[:5]
            else:
                selected=g.sort_values([name,'code'],ascending=[False,True],kind='stable').code.iloc[:5]
                ics.append([signal,name,spearmanr(g[name],g.excess_return).statistic])
            assert observed.loc[[entry,exit_date],selected].notna().all().all()
            weights=pd.Series(1/len(selected),index=selected)
            path=(px.loc[entry:exit_date,selected]/px.loc[entry,selected]).mul(weights,axis=1).sum(axis=1)
            gross=path.iloc[-1]-1
            for cost in [0,5,10]:rows.append([signal,entry,exit_date,name,cost,len(g),gross,(1-cost/10000)**2*(1+gross)-1])
            daily=path.pct_change().fillna(0).to_frame('gross_ret').reset_index()
            daily.columns=['date','gross_ret'];daily['strategy']=name;daily['entry']=entry;daily['exit']=exit_date
            paths.append(daily)
            for code,value in weights.items():positions.append([signal,entry,exit_date,name,code,value])
    cohorts=pd.DataFrame(rows,columns=['signal','entry','exit','strategy','cost_bps','eligible_n','gross_ret','net_ret'])
    cohorts.to_csv(OUT/'cohorts.csv',index=False)
    pd.DataFrame(positions,columns=['signal','entry','exit','strategy','etf','weight']).to_csv(OUT/'weights.csv',index=False)
    ic=pd.DataFrame(ics,columns=['signal','model','ic'])
    ic.to_csv(OUT/'rank_ic_monthly.csv',index=False)
    tab=ic.groupby('model').ic.agg(['mean','count']);tab['hac_t']=ic.groupby('model').ic.apply(lambda s:hac(s,3))
    tab.to_csv(OUT/'rank_ic_summary.csv')
    paths=pd.concat(paths,ignore_index=True)
    return cohorts,paths


def bootstrap_ci(values):
    a=np.asarray(values);rng=np.random.default_rng(42);means=[]
    for _ in range(2000):
        start=rng.integers(0,len(a),size=int(np.ceil(len(a)/6)))
        idx=np.concatenate([(s+np.arange(6))%len(a) for s in start])[:len(a)]
        means.append(a[idx].mean())
    return np.quantile(means,[.025,.975])


def evaluate(cohorts,paths):
    ledger=[];summary=[];paired=[]
    for name,g in paths.groupby('strategy'):
        gross=g.groupby('date').gross_ret.apply(lambda s:float((1+s).prod()-1))
        fees=pd.Series(0,index=gross.index,dtype=int)
        periods=cohorts[cohorts.strategy.eq(name)&cohorts.cost_bps.eq(0)]
        for _,row in periods.iterrows():fees.loc[row.entry]+=1;fees.loc[row.exit]+=1
        for cost in [0,5,10]:
            z=pd.DataFrame({'ret':(1+gross)*(1-cost/10000)**fees-1})
            z['strategy']=name;z['cost_bps']=cost;ledger.append(z.reset_index())
            wealth=(1+z.ret).cumprod();peak=wealth.cummax().clip(lower=1);vol=z.ret.std()*np.sqrt(252)
            monthly=cohorts[cohorts.strategy.eq(name)&cohorts.cost_bps.eq(cost)].set_index('entry').net_ret
            np.testing.assert_allclose(wealth.iloc[-1],(1+monthly).prod(),rtol=1e-9)
            summary.append([cost,name,len(monthly),z.index.min(),z.index.max(),wealth.iloc[-1]**(252/len(z))-1,vol,z.ret.mean()*252/vol,(wealth/peak-1).min()])
    for cost,g in cohorts.groupby('cost_bps'):
        wide=g.pivot(index='entry',columns='strategy',values='net_ret')
        for name in wide:
            if name=='equal_all':continue
            for benchmark in ['equal_all','low_vol5','industry_prior_ridge']:
                if name==benchmark:continue
                diff=wide[name]-wide[benchmark]
                lower,upper=bootstrap_ci(diff)
                paired.append([cost,name,benchmark,len(diff),diff.mean(),hac(diff,3),lower,upper])
    daily=pd.concat(ledger,ignore_index=True);daily.to_parquet(OUT/'daily.parquet',index=False)
    summary=pd.DataFrame(summary,columns=['cost_bps','strategy','months','start','end','annual_return','annual_vol','sharpe','max_drawdown'])
    summary.to_csv(OUT/'summary.csv',index=False)
    paired=pd.DataFrame(paired,columns=['cost_bps','strategy','benchmark','months','mean_monthly_active','hac_t','block_ci_lower','block_ci_upper'])
    paired.to_csv(OUT/'paired_comparisons.csv',index=False)
    cohorts.assign(year=cohorts.entry.dt.year).groupby(['year','cost_bps','strategy']).net_ret.agg(['mean','count']).to_csv(OUT/'yearly.csv')
    groups=[]
    for label,lo,hi in [('2022_2023','2022-01-01','2023-12-31'),('2024_2026','2024-01-01','2026-12-31')]:
        sub=cohorts[cohorts.entry.between(lo,hi)]
        for cost,g in sub.groupby('cost_bps'):
            wide=g.pivot(index='entry',columns='strategy',values='net_ret')
            for name in wide:
                groups.append([label,cost,name,len(wide),(wide[name]-wide.equal_all).mean(),hac(wide[name]-wide.equal_all,3)])
    pd.DataFrame(groups,columns=['period','cost_bps','strategy','months','mean_monthly_active','hac_t']).to_csv(OUT/'period_stability.csv',index=False)
    return summary,paired,daily


def plot(daily):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    z=daily[daily.cost_bps.eq(5)].pivot(index='date',columns='strategy',values='ret')
    base=(1+z.equal_all).cumprod()
    for name in ['equal_all','low_vol5','downside_vol5','low_vol_stable5','context_ridge']:
        wealth=(1+z[name]).cumprod();axes[0].plot(z.index,wealth,label=name)
        if name!='equal_all':axes[1].plot(z.index,wealth/base,label=name)
    axes[0].set_title('Monthly expanding-window models, net 5bp per leg')
    axes[1].set_title('Relative wealth / same-universe equal weight')
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(OUT/'monthly_alpha.png',dpi=160);plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    panel,ids,px,observed=build()
    with threadpool_limits(limits=4):pred=predictions(panel,ids)
    cohorts,paths=test(pred,px,observed)
    summary,paired,daily=evaluate(cohorts,paths)
    plot(daily)
    (OUT/'audit.json').write_text(json.dumps({'data_end':str(px.index.max().date()),'train_min_complete_months':24,
        'model_refit':'each_month','label_available_before_signal':True,'ridge_alpha':10,'tree_depth':2,'selected_etfs':5,
        'features_future_truncation_check':True,'future_label_redaction_check':True,'daily_monthly_wealth_check':True,
        'fresh_unseen_holdout':False,'live_orders':False},indent=2),encoding='utf-8')
    print(summary[summary.cost_bps.eq(5)].round(5).to_string(index=False))
    print(paired[paired.cost_bps.eq(5)&paired.benchmark.eq('equal_all')].round(5).to_string(index=False))


if __name__=='__main__':main()
