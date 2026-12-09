"""Two focused monthly checks: sector preference and downside dependence.

No supervised return model. Existing monthly dates, universe and liquidation costs retained.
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
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
import statsmodels.formula.api as smf
from statsmodels.stats.sandwich_covariance import cov_nw_groupsum
from research_context import hac

ROOT=PROJECT_ROOT
OUT=ROOT/'research/results/research_monthly_deep_results'
FEE=.0005


def load():
    c=pd.read_csv(ROOT/'research/results/research_monthly_results/monthly_cohorts.csv',parse_dates=['signal','entry','exit'])
    periods=c[c.strategy.eq('equal_all')&c.cost_bps.eq(5)].sort_values('entry')
    w=pd.read_csv(ROOT/'research/results/research_monthly_results/monthly_weights.csv',parse_dates=['signal','entry','exit'])
    p=pd.read_parquet(ROOT/'data/sector_etfs/adjusted.parquet')
    calendar=pd.DatetimeIndex(pd.read_parquet(ROOT/'data/benchmark.parquet').date.sort_values().unique())
    observed=p.pivot(index='date',columns='ts_code',values='adj_close').reindex(calendar)
    px=observed.ffill(limit=5)
    r=px/px.shift(1)-1
    bm=pd.read_parquet(ROOT/'data/benchmark.parquet').set_index('date').close.reindex(calendar)
    market=bm/bm.shift(1)-1
    return periods,w,observed,px,r,market


def cohort_row(period,weights,observed,px,name,group,variant='all'):
    weights=weights[weights.gt(1e-8)].copy();weights/=weights.sum()
    assert weights.ge(0).all() and np.isclose(weights.sum(),1.)
    if not observed.loc[[period.entry,period.exit],weights.index].notna().all().all():
        raise ValueError('Missing actual entry/exit quote')
    path=(px.loc[period.entry:period.exit,weights.index]/px.loc[period.entry,weights.index]).mul(weights,axis=1).sum(axis=1)
    gross=path.iloc[-1]-1;net=(1-FEE)**2*(1+gross)-1
    row=[period.signal,period.entry,period.exit,group,variant,name,len(weights),gross,net]
    daily=path.pct_change().fillna(0).to_frame('gross_ret').reset_index()
    daily.columns=['date','gross_ret'];daily['strategy']=name;daily['group']=group;daily['variant']=variant
    daily['entry']=period.entry;daily['exit']=period.exit
    return row,daily


def preference(periods,source,observed,px):
    rows=[];paths=[];ledgers=[];panel=[]
    allcodes=px.columns
    all_volatility=np.log(px/px.shift(1)).rolling(20,min_periods=20).std()
    past=[]
    low_source=source[source.strategy.eq('low_vol5')]
    excluded=[('none',[]),*[(str(code),[code]) for code in allcodes],('medicine_and_securities',['512010.SH','512880.SH'])]
    for _,period in periods.iterrows():
        sub=source[source.entry.eq(period.entry)]
        equal=sub[sub.strategy.eq('equal_all')].set_index('etf').weight
        low=sub[sub.strategy.eq('low_vol5')].set_index('etf').weight
        codes=equal.index
        outcome=px.loc[period.exit,codes]/px.loc[period.entry,codes]-1
        for code in codes:
            panel.append([period.entry,code,outcome[code],int(code in low.index)])
        # Rolling preference uses selections from strictly earlier months only.
        if len(past)>=12:
            history=pd.DataFrame(past[-12:]).reindex(columns=allcodes).fillna(0)
            smooth=history.mean().reindex(codes,fill_value=0)
            assert history.index.size==12
            freq=history.gt(0).mean().reindex(codes,fill_value=0)
            fixed_top=freq.sort_values(ascending=False,kind='stable').index[:5]
            initial_history=pd.DataFrame(past[:12]).reindex(columns=allcodes).fillna(0)
            frozen=initial_history.mean().reindex(codes,fill_value=0)
            frozen_rank=initial_history.gt(0).mean().sort_values(ascending=False,kind='stable')
            frozen_top=[code for code in frozen_rank.index[:5] if code in codes]
            for name,weights in [('equal',equal),('low_vol5',low),('past12_weight_preference',smooth),('past12_frequency_top5',pd.Series(.2,index=fixed_top)),
                                 ('initial12_frozen_preference',frozen),('initial12_frozen_top5',pd.Series(1/len(frozen_top),index=frozen_top))]:
                row,path=cohort_row(period,weights,observed,px,name,'causal_preference')
                rows.append(row);paths.append(path)
                for code,value in (weights/weights.sum()).items():ledgers.append([period.signal,period.entry,name,code,value])
        # Leave-one-sector-out is a robustness diagnostic, not candidate selection.
        volatility=all_volatility.loc[period.signal]
        for label,drop in excluded:
            allowed=codes.difference(drop,sort=False)
            if len(allowed)<5:continue
            selected=volatility.reindex(allowed).sort_values(kind='stable').index[:5]
            for name,weights in [('equal',pd.Series(1/len(allowed),index=allowed)),('low_vol5',pd.Series(.2,index=selected))]:
                row,path=cohort_row(period,weights,observed,px,name,'leave_sector_out',label)
                rows.append(row);paths.append(path)
        past.append(low.reindex(allcodes,fill_value=0).rename(period.entry))
    pd.DataFrame(ledgers,columns=['signal','entry','strategy','etf','weight']).to_csv(OUT/'preference_weights.csv',index=False)
    panel=pd.DataFrame(panel,columns=['entry','etf','fwd_return','selected_low_vol'])
    panel['month']=panel.entry.dt.strftime('%Y-%m')
    panel.to_csv(OUT/'industry_effect_panel.csv',index=False)
    fits=[]
    for name,formula in [('month_effects','fwd_return ~ selected_low_vol + C(month)'),('month_and_sector_effects','fwd_return ~ selected_low_vol + C(month) + C(etf)')]:
        # Explanatory full-sample regression, not a backtested forecast model.
        model=smf.ols(formula,data=panel).fit(cov_type='cluster',cov_kwds={'groups':panel.month})
        month_codes=pd.Categorical(panel.month,categories=sorted(panel.month.unique())).codes
        robust=cov_nw_groupsum(model,nlags=3,time=month_codes,use_correction='cluster')
        j=list(model.params.index).index('selected_low_vol')
        time_hac_t=model.params['selected_low_vol']/np.sqrt(robust[j,j])
        fits.append([name,model.params['selected_low_vol'],model.tvalues['selected_low_vol'],time_hac_t,len(panel),panel.month.nunique()])
    pd.DataFrame(fits,columns=['model','selected_coefficient','month_cluster_t','panel_time_hac_t','rows','months']).to_csv(OUT/'fixed_effect_diagnostic.csv',index=False)
    return rows,paths


def optimize(matrix,index):
    matrix=np.asarray(matrix);matrix=matrix/(np.trace(matrix)/len(matrix))
    n=len(index)
    res=minimize(lambda w:float(w@matrix@w),np.ones(n)/n,jac=lambda w:2*matrix@w,
        method='SLSQP',bounds=[(0,.3)]*n,constraints={'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones_like(w)},
        options={'ftol':1e-12,'maxiter':500})
    if not res.success:raise ValueError(res.message)
    assert res.x.min()>=-1e-8 and res.x.max()<=.3+1e-8
    return pd.Series(np.maximum(res.x,0),index=index)


def risk_matrices(history,market):
    mask=market.lt(0)
    assert mask.sum()>=35
    full=LedoitWolf().fit(history).covariance_
    # Uncentered second moments preserve the level of losses, unlike centered covariance.
    down=LedoitWolf(assume_centered=True).fit(history.loc[mask]).covariance_
    negative=np.minimum(history.to_numpy(),0)
    loss=LedoitWolf(assume_centered=True).fit(negative).covariance_
    for matrix in [full,down,loss]:
        assert np.linalg.eigvalsh(matrix).min()>-1e-10
    return full,down,loss,int(mask.sum())


def downside(periods,source,observed,px,r,market):
    rows=[];paths=[];estimates=[];ledger=[]
    for _,period in periods.iterrows():
        sub=source[source.entry.eq(period.entry)]
        codes=sub[sub.strategy.eq('equal_all')].etf.to_numpy()
        selected=sub[sub.strategy.eq('low_vol5')].etf.to_numpy()
        i=px.index.get_loc(period.signal)
        history=r.iloc[i-119:i+1][codes]
        m=market.reindex(history.index)
        assert history.notna().all().all() and m.notna().all()
        if m.lt(0).sum()<35:continue
        for universe,used in [('low5',selected),('all',codes)]:
            data=history[used]
            full,down,loss,n_down=risk_matrices(data,m)
            cov_up=data.loc[m.ge(0)].corr().to_numpy()
            cov_down=data.loc[m.lt(0)].corr().to_numpy()
            upper=np.triu(np.ones(cov_up.shape,dtype=bool),1)
            estimates.append([period.signal,universe,len(used),n_down,np.nanmean(cov_up[upper]),np.nanmean(cov_down[upper])])
            rules={'full_cov120':optimize(full,used),'market_down_moment':optimize(down,used)}
            if universe=='low5':
                rules['equal']=pd.Series(.2,index=used)
                rules['joint_loss_moment']=optimize(loss,used)
            for method,weights in rules.items():
                name=universe+'_'+method
                row,path=cohort_row(period,weights,observed,px,name,'downside')
                rows.append(row);paths.append(path)
                for code,value in (weights/weights.sum()).items():ledger.append([period.signal,period.entry,name,code,value])
    pd.DataFrame(estimates,columns=['signal','universe','n_etfs','market_down_days','up_day_average_corr','down_day_average_corr']).to_csv(OUT/'conditional_correlations.csv',index=False)
    pd.DataFrame(ledger,columns=['signal','entry','strategy','etf','weight']).to_csv(OUT/'downside_weights.csv',index=False)
    # Check a historical prefix yields exactly the same estimated matrices.
    last=periods.iloc[len(periods)//2];idx=px.index.get_loc(last.signal)
    codes=source[(source.entry==last.entry)&source.strategy.eq('equal_all')].etf
    a=r.iloc[idx-119:idx+1][codes];m=market.reindex(a.index)
    prefix=px.iloc[:idx+1];pr=prefix/prefix.shift(1)-1
    for x,y in zip(risk_matrices(a,m)[:3],risk_matrices(pr.iloc[-120:][codes],m)[:3]):np.testing.assert_allclose(x,y)
    return rows,paths


def evaluate(rows,paths,market):
    cohorts=pd.DataFrame(rows,columns=['signal','entry','exit','group','variant','strategy','n','gross_ret','net_ret'])
    cohorts.to_csv(OUT/'cohorts.csv',index=False)
    paths=pd.concat(paths,ignore_index=True)
    results=[];summary=[]
    keys=['group','variant','strategy']
    for (group,variant,name),g in paths.groupby(keys):
        gross=g.groupby('date').gross_ret.apply(lambda s:float((1+s).prod()-1))
        feelegs=pd.Series(0,index=gross.index,dtype=int)
        months=cohorts[(cohorts.group==group)&(cohorts.variant==variant)&(cohorts.strategy==name)].sort_values('entry')
        for _,row in months.iterrows():feelegs.loc[row.entry]+=1;feelegs.loc[row.exit]+=1
        z=pd.DataFrame({'ret':(1+gross)*(1-FEE)**feelegs-1})
        z['group']=group;z['variant']=variant;z['strategy']=name
        results.append(z.reset_index())
        wealth=(1+z.ret).cumprod();peak=wealth.cummax().clip(lower=1)
        np.testing.assert_allclose(wealth.iloc[-1],(1+months.net_ret).prod(),rtol=1e-9)
        vol=z.ret.std()*np.sqrt(252)
        semidev=np.sqrt(np.minimum(z.ret,0).pow(2).mean()*252)
        tail=months.net_ret.nsmallest(max(1,int(np.ceil(.1*len(months))))).mean()
        md=market.reindex(z.index).lt(0)
        summary.append([group,variant,name,len(months),z.index.min(),z.index.max(),wealth.iloc[-1]**(252/len(z))-1,vol,
                        z.ret.mean()*252/vol,(wealth/peak-1).min(),semidev,tail,z.loc[md,'ret'].mean()])
    daily=pd.concat(results,ignore_index=True)
    daily.to_parquet(OUT/'daily.parquet',index=False)
    tab=pd.DataFrame(summary,columns=['group','variant','strategy','months','start','end','annual_return','annual_vol','sharpe','max_drawdown','downside_semideviation','worst_decile_month_mean','market_down_day_mean'])
    tab.to_csv(OUT/'summary.csv',index=False)
    pairs=[]
    for (group,variant),g in cohorts.groupby(['group','variant']):
        pivot=g.pivot(index='entry',columns='strategy',values='net_ret')
        if group=='downside':
            comparisons=[(name,'low5_equal') for name in pivot if name!='low5_equal']
            comparisons += [('low5_market_down_moment','low5_full_cov120'),('all_market_down_moment','all_full_cov120'),('low5_joint_loss_moment','low5_full_cov120')]
        else:comparisons=[('low_vol5',name) for name in pivot if name!='low_vol5']
        for a,b in comparisons:
            diff=(pivot[a]-pivot[b]).dropna()
            pairs.append([group,variant,a,b,len(diff),diff.mean(),hac(diff,lag=3)])
    pd.DataFrame(pairs,columns=['group','variant','strategy','benchmark','months','mean_monthly_active','hac_t']).to_csv(OUT/'paired_comparisons.csv',index=False)
    cohorts.assign(year=cohorts.entry.dt.year).groupby(['year']+keys).net_ret.agg(['mean','count']).to_csv(OUT/'yearly.csv')
    return tab,daily


def plot(daily):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for group,ax in zip(['causal_preference','downside'],axes):
        g=daily[daily.group.eq(group)]
        wanted=['equal','low_vol5','initial12_frozen_preference','past12_weight_preference'] if group=='causal_preference' else ['low5_equal','low5_full_cov120','low5_market_down_moment','low5_joint_loss_moment']
        for name in wanted:
            z=g[g.strategy.eq(name)].sort_values('date');ax.plot(z.date,(1+z.ret).cumprod(),label=name)
        ax.set_title(group+': monthly, net 5bp per leg');ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(OUT/'deep_monthly_comparison.png',dpi=160);plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    periods,source,observed,px,r,market=load()
    a,ap=preference(periods,source,observed,px)
    b,bp=downside(periods,source,observed,px,r,market)
    summary,daily=evaluate(a+b,ap+bp,market)
    plot(daily)
    (OUT/'audit.json').write_text(json.dumps({'full_months':len(periods),'data_end':str(px.index.max().date()),
        'preference_lookback_months':12,'downside_lookback_days':120,'minimum_market_down_days':35,'weight_cap':.3,
        'fee_each_buy_sell':FEE,'supervised_return_prediction':False,'unseen_holdout':False,
        'historical_prefix_check':True,'daily_monthly_wealth_check':True},indent=2),encoding='utf-8')
    print(summary[summary.group.ne('leave_sector_out')].round(5).to_string(index=False))


if __name__=='__main__':main()
