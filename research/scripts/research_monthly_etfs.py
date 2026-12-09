"""Calendar-month ETF cohorts: individual volatility versus joint diversification."""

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
from itertools import combinations
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf
from research_context import hac

ROOT=PROJECT_ROOT
OUT=ROOT/'research/results/research_monthly_results'
NAMES=['equal_all','low_vol5','high_expansion5','low_vov5','low_correlation5','minimum_variance','expansion_diversified5']


def frames(px):
    ret=np.log(px/px.shift(1))
    vol5=ret.rolling(5,min_periods=5).std()
    vol20=ret.rolling(20,min_periods=20).std()
    expansion=vol20/vol20.shift(20).where(lambda x:x>1e-8)
    vov=vol5.rolling(20,min_periods=20).std()/vol5.rolling(20,min_periods=20).mean().where(lambda x:x>1e-8)
    return vol20,expansion,vov


def min_corr_subset(codes,corr,k=5):
    codes=list(codes)
    candidates=np.array(list(combinations(range(len(codes)),min(k,len(codes)))))
    values=corr.loc[codes,codes].to_numpy()
    block=values[candidates[:,:,None],candidates[:,None,:]]
    score=(block.sum(axis=(1,2))-len(candidates[0]))/(len(candidates[0])*(len(candidates[0])-1))
    winner=candidates[np.argmin(score)]
    return [codes[i] for i in winner]


def build():
    p=pd.read_parquet(ROOT/'data/sector_etfs/adjusted.parquet')
    calendar=pd.DatetimeIndex(pd.read_parquet(ROOT/'data/benchmark.parquet').date.sort_values().unique())
    observed=p.pivot(index='date',columns='ts_code',values='adj_close').reindex(calendar)
    px=observed.ffill(limit=5)
    amounts=p.pivot(index='date',columns='ts_code',values='amount').reindex_like(px)
    eligible=observed.notna().rolling(252,min_periods=252).sum().ge(240)&observed.notna()&amounts.rolling(20,min_periods=19).mean().ge(5000)
    vol,exp,vov=frames(px)
    ret=px/px.shift(1)-1
    month_ends=pd.Series(calendar,index=calendar).groupby(calendar.to_period('M')).last()
    # Only actual calendar-month ends before the final (incomplete) month are signals.
    month_ends=month_ends[month_ends.index<calendar[-1].to_period('M')]
    choices=[];cohorts=[];daily_gross=[];ic=[];allocation_audit=[]
    for month,signal in month_ends.items():
        if signal<pd.Timestamp('2019-12-01'):continue
        i=calendar.get_loc(signal)
        if i+1>=len(calendar):continue
        entry=calendar[i+1]
        next_month_days=calendar[calendar.to_period('M')==entry.to_period('M')+1]
        if not len(next_month_days):continue
        exit_date=next_month_days[0]
        codes=px.columns[eligible.loc[signal]&vol.loc[signal].notna()&exp.loc[signal].notna()&vov.loc[signal].notna()]
        if len(codes)<6:continue
        history=ret.iloc[i-59:i+1][codes]
        assert history.notna().all().all()
        # Shrinkage reduces noisy monthly covariance estimates; parameters fixed.
        sigma=history.std(ddof=1)
        shrunk=LedoitWolf().fit(history/sigma)
        cc=shrunk.covariance_
        cc=cc/np.sqrt(np.outer(np.diag(cc),np.diag(cc)))
        corr=pd.DataFrame(cc,index=codes,columns=codes)
        covariance=cc*np.outer(sigma,sigma)
        weights={}
        for name in NAMES:
            w=pd.Series(0.,index=codes)
            if name=='equal_all':w[:]=1/len(codes)
            elif name=='minimum_variance':
                solve=minimize(lambda x:float(x@covariance@x),np.ones(len(codes))/len(codes),
                    jac=lambda x:2*covariance@x,method='SLSQP',bounds=[(0,.3)]*len(codes),
                    constraints={'type':'eq','fun':lambda x:x.sum()-1,'jac':lambda x:np.ones_like(x)},
                    options={'ftol':1e-12,'maxiter':300})
                if not solve.success:raise ValueError('Covariance optimizer failed: '+solve.message)
                w[:]=solve.x
            else:
                if name=='low_vol5':selected=vol.loc[signal,codes].sort_values(kind='stable').index[:5]
                elif name=='high_expansion5':selected=exp.loc[signal,codes].sort_values(ascending=False,kind='stable').index[:5]
                elif name=='low_vov5':selected=vov.loc[signal,codes].sort_values(kind='stable').index[:5]
                elif name=='low_correlation5':selected=min_corr_subset(codes,corr)
                else:
                    pool=exp.loc[signal,codes].sort_values(ascending=False,kind='stable').index[:max(5,int(np.ceil(.7*len(codes))))]
                    selected=min_corr_subset(pool,corr)
                if name in ['low_correlation5','expansion_diversified5']:
                    iv=1/vol.loc[signal,selected];w.loc[selected]=iv/iv.sum()
                else:w.loc[selected]=.2
            assert w.ge(-1e-10).all() and np.isclose(w.sum(),1)
            used=w[w.gt(1e-8)]
            used=used/used.sum()
            w=used.reindex(codes,fill_value=0.)
            # If actual execution quotes are absent, do not invent a filled trade.
            if not observed.loc[[entry,exit_date],used.index].notna().all().all():
                raise ValueError(f'Unavailable cohort execution quote: {name}, {entry}, {exit_date}')
            path=(px.loc[entry:exit_date,used.index]/px.loc[entry,used.index]).mul(used,axis=1).sum(axis=1)
            gross=path.iloc[-1]-1
            sub=corr.loc[used.index,used.index].to_numpy()
            avgcorr=(sub.sum()-len(used))/(len(used)*(len(used)-1))
            predicted=np.sqrt(float(w.to_numpy()@covariance@w.to_numpy())*252)
            for cost in [0,5,10]:
                rate=cost/10000
                net=(1-rate)*(1+gross)*(1-rate)-1
                cohorts.append([signal,entry,exit_date,name,cost,len(codes),len(used),gross,net,avgcorr,predicted])
            dg=path.pct_change().fillna(0).to_frame('gross_ret').reset_index()
            dg.columns=['date','gross_ret'];dg['strategy']=name;dg['entry']=entry;dg['exit']=exit_date
            daily_gross.append(dg)
            for code,value in used.items():choices.append([signal,entry,exit_date,name,code,value])
            allocation_audit.append([signal,name,float(w.min()),float(w.max()),float(w.sum())])
            weights[name]=w
        outcome=px.loc[exit_date,codes]/px.loc[entry,codes]-1
        for name,frame in [('vol20',vol),('month_vol_expansion',exp),('month_cv_vov',vov)]:
            ic.append([signal,entry,exit_date,name,len(codes),spearmanr(frame.loc[signal,codes],outcome).statistic])
    cohorts=pd.DataFrame(cohorts,columns=['signal','entry','exit','strategy','cost_bps','eligible_n','held_n','gross_ret','net_ret','average_correlation','predicted_annual_vol'])
    cohorts.to_csv(OUT/'monthly_cohorts.csv',index=False)
    pd.DataFrame(choices,columns=['signal','entry','exit','strategy','etf','weight']).to_csv(OUT/'monthly_weights.csv',index=False)
    pd.DataFrame(allocation_audit,columns=['signal','strategy','min_weight','max_weight','weight_sum']).to_csv(OUT/'weight_checks.csv',index=False)
    ic=pd.DataFrame(ic,columns=['signal','entry','exit','factor','n','ic'])
    ic.to_csv(OUT/'factor_ic_monthly.csv',index=False)
    tab=ic.groupby('factor').ic.agg(['mean','count'])
    tab['hac_t']=ic.groupby('factor').ic.apply(lambda s:hac(s,lag=3))
    tab.to_csv(OUT/'factor_ic_summary.csv')
    return cohorts,pd.concat(daily_gross,ignore_index=True),observed


def evaluate(cohorts,paths):
    daily=[]
    for name,g in paths.groupby('strategy'):
        # Shared exit/entry dates have old cohort's final return and new cohort's zero return.
        gross=g.groupby('date').gross_ret.apply(lambda s:float((1+s).prod()-1))
        fees=pd.Series(0,index=gross.index,dtype=int)
        periods=cohorts[(cohorts.strategy==name)&cohorts.cost_bps.eq(0)]
        for _,row in periods.iterrows():
            fees.loc[row.entry]+=1;fees.loc[row.exit]+=1
        for cost in [0,5,10]:
            z=pd.DataFrame({'gross_ret':gross,'cost_legs':fees})
            z['ret']=(1+gross)*(1-cost/10000)**fees-1
            z['strategy']=name;z['cost_bps']=cost
            daily.append(z.reset_index())
    daily=pd.concat(daily,ignore_index=True)
    daily.to_parquet(OUT/'monthly_daily.parquet',index=False)
    stats=[]
    for (cost,name),g in daily.groupby(['cost_bps','strategy']):
        g=g.sort_values('date');r=g.ret
        wealth=(1+r).cumprod();peak=wealth.cummax().clip(lower=1)
        annual=wealth.iloc[-1]**(252/len(r))-1
        vol=r.std()*np.sqrt(252)
        months=cohorts[(cohorts.cost_bps==cost)&(cohorts.strategy==name)]
        base=cohorts[(cohorts.cost_bps==cost)&cohorts.strategy.eq('equal_all')].set_index('entry').net_ret
        active=months.set_index('entry').net_ret-base
        # Check compound monthly wealth matches the full daily ledger including both fee legs.
        np.testing.assert_allclose((1+months.net_ret).prod(),wealth.iloc[-1],rtol=1e-9)
        stats.append([cost,name,len(months),g.date.min(),g.date.max(),annual,vol,r.mean()*252/vol,
                      (wealth/peak-1).min(),active.mean(),hac(active,lag=3),months.average_correlation.mean(),months.predicted_annual_vol.mean()])
    summary=pd.DataFrame(stats,columns=['cost_bps','strategy','months','start','end','annual_return','annual_vol','sharpe','max_drawdown','mean_monthly_active','active_hac_t','mean_selected_correlation','mean_predicted_vol'])
    summary.to_csv(OUT/'monthly_summary.csv',index=False)
    cohorts.assign(entry_year=cohorts.entry.dt.year).groupby(['entry_year','cost_bps','strategy']).net_ret.agg(['mean','count']).to_csv(OUT/'yearly_monthly_returns.csv')
    # Stability across estimation windows is left for fresh validation, not selected here.
    return summary,daily


def plot(daily):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    z=daily[daily.cost_bps.eq(5)].pivot(index='date',columns='strategy',values='ret')
    base=(1+z.equal_all).cumprod()
    for name in ['equal_all','low_vol5','low_correlation5','minimum_variance','expansion_diversified5']:
        wealth=(1+z[name]).cumprod()
        axes[0].plot(z.index,wealth,label=name)
        if name!='equal_all':axes[1].plot(z.index,wealth/base,label=name)
    axes[0].set_title('Calendar-month cohorts, full sell/buy, 5bp per leg')
    axes[1].set_title('Relative wealth / same-month equal weight')
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(OUT/'monthly_comparison.png',dpi=160);plt.close(fig)


def attribution():
    cohorts=pd.read_csv(OUT/'monthly_cohorts.csv',parse_dates=['signal','entry','exit'])
    weights=pd.read_csv(OUT/'monthly_weights.csv',parse_dates=['signal','entry','exit'])
    p=pd.read_parquet(ROOT/'data/sector_etfs/adjusted.parquet')
    px=p.pivot(index='date',columns='ts_code',values='adj_close').sort_index().ffill(limit=5)
    rows=[]
    for _,row in cohorts[cohorts.cost_bps.eq(5)&cohorts.strategy.eq('low_vol5')].iterrows():
        sub=weights[weights.entry.eq(row.entry)]
        a=sub[sub.strategy.eq('low_vol5')].set_index('etf').weight
        b=sub[sub.strategy.eq('equal_all')].set_index('etf').weight
        codes=b.index
        returns=px.loc[row.exit,codes]/px.loc[row.entry,codes]-1
        diff=a.reindex(codes,fill_value=0)-b
        active=diff*returns*(1-.0005)**2
        for code in codes:
            rows.append([row.entry,code,float(a.get(code,0)),float(b[code]),float(active[code])])
    result=pd.DataFrame(rows,columns=['entry','etf','selected_weight','equal_weight','active_contribution'])
    result.to_csv(OUT/'low_vol_attribution_monthly.csv',index=False)
    # Fill pre-inception/unavailable ETF contributions with zero when computing per-month mean.
    wide=result.pivot(index='entry',columns='etf',values='active_contribution').fillna(0)
    selected=result[result.selected_weight.gt(0)].groupby('etf').size()
    tab=wide.mean().to_frame('mean_monthly_active_contribution')
    tab['months_selected']=selected.reindex(tab.index,fill_value=0)
    tab.to_csv(OUT/'low_vol_attribution_summary.csv')
    benchmark=cohorts[cohorts.cost_bps.eq(5)&cohorts.strategy.eq('equal_all')].set_index('entry').net_ret
    low=cohorts[cohorts.cost_bps.eq(5)&cohorts.strategy.eq('low_vol5')].set_index('entry').net_ret
    np.testing.assert_allclose(wide.sum(axis=1),low-benchmark,rtol=1e-9,atol=1e-12)


def main():
    OUT.mkdir(exist_ok=True)
    cohorts,paths,observed=build()
    summary,daily=evaluate(cohorts,paths)
    attribution()
    assert (cohorts.signal<cohorts.entry).all() and (cohorts.entry<cohorts.exit).all()
    assert not cohorts.duplicated(['entry','strategy','cost_bps']).any()
    plot(daily)
    (OUT/'audit.json').write_text(json.dumps({'data_end':str(observed.index.max().date()),
        'full_months_only':True,'formation':'prior month last market close','entry':'first market day close',
        'exit':'following month first market day close','full_liquidation_each_month':True,
        'covariance_window_days':60,'shrinkage':'LedoitWolf standardized returns','selected_etfs':5,
        'minimum_variance_weight_cap':.3,'history_is_exploratory':True,'compound_ledger_check':True},indent=2),encoding='utf-8')
    print(summary[summary.cost_bps.eq(5)].round(5).to_string(index=False))


if __name__=='__main__':main()
