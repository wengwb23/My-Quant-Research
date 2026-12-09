"""Sector ETF allocation and statistical-arbitrage falsification, no live orders."""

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
from scipy.stats import spearmanr
from statsmodels.tsa.stattools import coint
from statsmodels.stats.multitest import multipletests
from research_context import hac

ROOT=PROJECT_ROOT
OUT=ROOT/'research/results/research_sector_results'
COST=.0005  # 5bp per one-way traded notional, scenario rather than measured cost.
BORROW=.03  # Hypothetical annual fee on short notional; availability not assumed verified.


def load():
    p=pd.read_parquet(ROOT/'data/sector_etfs/adjusted.parquet')
    meta=pd.read_parquet(ROOT/'data/sector_etfs/metadata.parquet')
    assert not p.duplicated(['date','ts_code']).any()
    calendar=pd.DatetimeIndex(pd.read_parquet(ROOT/'data/benchmark.parquet').date.sort_values().unique())
    observed=p.pivot(index='date',columns='ts_code',values='adj_close').reindex(calendar)
    tradable=observed.notna()
    # A missing trading day is marked at the last observed adjusted price, at most 5 days.
    # Orders cannot execute in that ETF. Reopening captures the accumulated price change.
    px=observed.ffill(limit=5)
    amount=p.pivot(index='date',columns='ts_code',values='amount').reindex_like(px)
    r=px/px.shift(1)-1
    logret=np.log(px/px.shift(1))
    vol=logret.rolling(5,min_periods=5).std()
    vol20=logret.rolling(20,min_periods=20).std()
    exp=vol/vol.shift(1).rolling(5,min_periods=5).mean().where(lambda x:x>1e-8)
    cv=vol.rolling(5,min_periods=5).std()/vol.rolling(5,min_periods=5).mean().where(lambda x:x>1e-8)
    # No future sample screening. Require one full year of valid historical prices.
    eligible=tradable.rolling(252,min_periods=252).sum().ge(240)&tradable&amount.rolling(20,min_periods=19).mean().ge(5000)
    features={'vol5':vol,'vol20':vol20,'expansion':exp,'cv_vov':cv}
    for name,f in features.items():
        assert np.isfinite(f.where(eligible).stack()).all(), name
    p.groupby(['ts_code','sector']).agg(start=('date','min'),end=('date','max'),rows=('date','size')).to_csv(OUT/'universe_coverage.csv')
    meta.to_csv(OUT/'etf_metadata.csv',index=False,encoding='utf-8-sig')
    return px,r,eligible,features,tradable


def simulate(r,decisions,cost=COST,borrow=0.,tradable=None):
    """Decisions dated t are executed at t+1 close; returns start t+2.

    Values are portfolio weights. NaN entire row means no rebalance; weights drift.
    Cash earns zero; short collateral and interest are not modeled.
    """
    events=decisions.shift(1)
    current=np.zeros(r.shape[1]); output=[]
    for i,date in enumerate(r.index):
        returns=r.iloc[i].to_numpy()
        if ((np.abs(current)>1e-10)&~np.isfinite(returns)).any():
            raise ValueError(f'Held ETF has missing return on {date}; cannot silently impute')
        rr=np.nan_to_num(returns,nan=0.)
        borrow_fee=np.maximum(-current,0).sum()*borrow/252
        gross=float(current@rr)
        pre=gross-borrow_fee
        if pre<=-1: raise ValueError('NAV exhausted')
        drift=current*(1+rr)/(1+pre)
        target=events.iloc[i].to_numpy()
        turnover=0.; fee=0.
        if np.isfinite(target).all():
            if tradable is not None:
                locked=~tradable.iloc[i].to_numpy()
                target[locked]=drift[locked]
                free_gross=np.abs(target[~locked]).sum()
                available=max(0.,1-np.abs(target[locked]).sum())
                if free_gross>available and free_gross>0:
                    target[~locked]*=available/free_gross
            turnover=float(np.abs(target-drift).sum())
            fee=turnover*cost
            if fee>=1: raise ValueError('Invalid costs')
            current=target.copy()
        else:
            current=drift
        net=(1+pre)*(1-fee)-1
        output.append([date,net,gross,turnover,fee,borrow_fee,float(np.abs(current).sum()),float(current.sum())])
    return pd.DataFrame(output,columns=['date','ret','gross','turnover','transaction_cost','borrow_cost','gross_exposure','net_exposure']).set_index('date')


def stats(g):
    r=g.ret
    wealth=(1+r).cumprod(); years=len(r)/252
    annual=wealth.iloc[-1]**(1/years)-1 if len(r) else np.nan
    vol=r.std()*np.sqrt(252)
    peak=wealth.cummax().clip(lower=1)
    return pd.Series({'annual_return':annual,'annual_vol':vol,'sharpe':r.mean()*252/vol if vol>1e-12 else np.nan,
                      'max_drawdown':(wealth/peak-1).min(),'total_return':wealth.iloc[-1]-1,
                      'annual_traded_notional':g.turnover.mean()*252,'mean_gross_exposure':g.gross_exposure.mean(),'days':len(g)})


def allocation(px,r,eligible,f,tradable):
    names=['equal','inverse_vol','low_vol','high_vol','low_expansion','high_expansion','low_cv']
    decisions={n:pd.DataFrame(np.nan,index=px.index,columns=px.columns) for n in names}
    scaled={n:pd.DataFrame(np.nan,index=px.index,columns=px.columns) for n in names}
    ic=[]; choices=[]
    # Entry t+1, exit t+h+1.
    future={h:px.shift(-(h+1))/px.shift(-1)-1 for h in [5,20]}
    for i in range(252,len(px.index)-1,5):
        date=px.index[i]
        if date<pd.Timestamp('2020-01-01'): continue
        codes=px.columns[eligible.iloc[i]]
        if len(codes)<6: continue
        covariance=r.iloc[i-59:i+1][codes].cov().to_numpy()*252
        for name in names:
            weights=pd.Series(0.,index=px.columns)
            selected=codes
            if name not in ['equal','inverse_vol']:
                factor='vol20' if name.endswith('vol') else ('expansion' if name.endswith('expansion') else 'cv_vov')
                ascending=not name.startswith('high')
                selected=f[factor].loc[date,codes].sort_values(ascending=ascending,kind='stable').index[:max(3,int(np.ceil(len(codes)/2)))]
            if name=='inverse_vol':
                w=1/f['vol20'].loc[date,selected]; weights.loc[selected]=w/w.sum()
            else: weights.loc[selected]=1/len(selected)
            decisions[name].loc[date]=weights
            ew=weights.reindex(codes).to_numpy()
            expected=np.sqrt(max(float(ew@covariance@ew),0))
            scale=min(1.,.10/expected) if expected>1e-8 else 0.
            scaled[name].loc[date]=weights*scale
            for code in selected:
                choices.append([date,name,code,weights[code],scale,len(codes)])
        for factor in ['vol20','expansion','cv_vov']:
            for h in [5,20]:
                z=pd.DataFrame({'x':f[factor].loc[date,codes],'y':future[h].loc[date,codes]}).dropna()
                if len(z)>=6:
                    ic.append([date,factor,h,len(z),spearmanr(z.x,z.y).statistic])
    choice=pd.DataFrame(choices,columns=['signal_date','strategy','etf','target_weight','risk_scale','eligible_count'])
    choice.to_csv(OUT/'allocation_decisions.csv',index=False)
    first=choice.signal_date.min()+pd.Timedelta(days=1)
    all_results=[]
    for risk,collection in [('full',decisions),('risk10',scaled)]:
        for name,weights in collection.items():
            for cost in [0.,COST,.001]:
                g=simulate(r,weights,cost=cost,tradable=tradable)
                g=g.loc[g.index>=first].copy()
                g['strategy']=name;g['risk_rule']=risk;g['cost_bps']=cost*10000
                all_results.append(g.reset_index())
    result=pd.concat(all_results,ignore_index=True)
    result.to_parquet(OUT/'allocation_daily.parquet',index=False)
    summary=result.groupby(['risk_rule','cost_bps','strategy']).apply(stats,include_groups=False)
    summary.to_csv(OUT/'allocation_summary.csv')
    result.assign(year=result.date.dt.year).groupby(['year','risk_rule','cost_bps','strategy']).apply(stats,include_groups=False).to_csv(OUT/'allocation_yearly.csv')
    paired=[]
    # Active mean uses paired same-date strategy minus equal-weight returns.
    for risk in ['full','risk10']:
        z=result[(result.risk_rule==risk)&result.cost_bps.eq(5)].pivot(index='date',columns='strategy',values='ret')
        for name in names:
            diff=z[name]-z['equal']
            paired.append([risk,name,diff.mean()*252,hac(diff,lag=20),diff.std()*np.sqrt(252)])
    pd.DataFrame(paired,columns=['risk_rule','strategy','annual_arithmetic_active','hac_t','tracking_error']).to_csv(OUT/'allocation_paired.csv',index=False)
    periods=pd.DataFrame(ic,columns=['date','factor','horizon','n','ic'])
    periods.to_csv(OUT/'sector_factor_ic_periods.csv',index=False)
    summary_ic=periods.groupby(['factor','horizon']).ic.agg(['mean','count'])
    summary_ic['hac_t']=periods.groupby(['factor','horizon']).ic.apply(hac)
    summary_ic.to_csv(OUT/'sector_factor_ic.csv')
    return result,summary


def fit_pair(x,y):
    # Alphabetical order fixed outside, never choose the regression orientation by p-value.
    design=np.column_stack([np.ones(len(y)),x])
    alpha,beta=np.linalg.lstsq(design,y,rcond=None)[0]
    spread=y-alpha-beta*x
    sd=spread.std(ddof=1)
    phi=np.linalg.lstsq(np.column_stack([np.ones(len(spread)-1),spread[:-1]]),spread[1:],rcond=None)[0][1]
    half=-np.log(2)/np.log(phi) if 0<phi<1 else np.inf
    p=float(coint(y,x,trend='c',maxlag=1,autolag=None)[1])
    return float(alpha),float(beta),float(spread.mean()),float(sd),float(half),p


def select_disjoint(g,sort,ascending=False):
    taken=set(); rows=[]
    for _,row in g.sort_values(sort,ascending=ascending,kind='stable').iterrows():
        if row.a in taken or row.b in taken: continue
        rows.append(row);taken.update([row.a,row.b])
        if len(rows)==3: break
    return rows


def pairs(px,r,eligible,f,tradable):
    policies=['correlation_price','cointegration_fdr_price','cointegration_fdr_only','volatility_ratio']
    # Explicit decisions every close maintain the fitted dollar hedge proportions.
    weights={name:pd.DataFrame(0.,index=px.index,columns=px.columns) for name in policies}
    formations=[]; trades=[]; annual=[]
    for year in range(2020,int(px.index.year.max())+1):
        test=px.index[px.index.year==year]
        if len(test)==0: continue
        first=px.index.get_loc(test[0]); start=first-252
        if start<0: continue
        formation=px.iloc[start:first]
        codes=px.columns[eligible.iloc[first-1]]
        rows=[]
        for a,b in combinations(codes,2):
            z=formation[[a,b]].dropna()
            if len(z)<252: continue
            alpha,beta,mean,sd,half,pvalue=fit_pair(np.log(z[b].to_numpy()),np.log(z[a].to_numpy()))
            rc=r.iloc[start:first][a].corr(r.iloc[start:first][b])
            vc=f['vol20'].iloc[start:first][a].corr(f['vol20'].iloc[start:first][b])
            ratio=np.log(f['vol20'].iloc[start:first][a]/f['vol20'].iloc[start:first][b]).dropna()
            rows.append([year,a,b,alpha,beta,mean,sd,half,pvalue,rc,vc,ratio.mean(),ratio.std()])
        table=pd.DataFrame(rows,columns=['year','a','b','alpha','beta','mean','sd','half_life','pvalue','return_corr','vol_corr','ratio_mean','ratio_sd'])
        if table.empty: continue
        table['p_fdr']=multipletests(table.pvalue,alpha=.05,method='fdr_bh')[1]
        formations.append(table)
        hedge=table.beta.between(.25,4)&table.sd.gt(1e-8)
        for name in policies:
            if name=='correlation_price':
                candidates=table[hedge&table.return_corr.ge(.6)]
                chosen=select_disjoint(candidates,'return_corr')
            elif name=='cointegration_fdr_price':
                candidates=table[hedge&table.return_corr.ge(.6)&table.p_fdr.le(.05)&table.half_life.between(2,60)]
                chosen=select_disjoint(candidates,'p_fdr',ascending=True)
            elif name=='cointegration_fdr_only':
                # Sensitivity check: cointegration need not imply a high daily-return correlation.
                candidates=table[hedge&table.p_fdr.le(.05)&table.half_life.between(2,60)]
                chosen=select_disjoint(candidates,'p_fdr',ascending=True)
            else:
                candidates=table[hedge&table.vol_corr.ge(.6)&table.ratio_sd.gt(1e-8)]
                chosen=select_disjoint(candidates,'vol_corr')
            annual.append([year,name,len(table),len(candidates),len(chosen)])
            for row in chosen:
                state=0;age=0
                for date in test:
                    if pd.isna(px.loc[date,row.a]) or pd.isna(px.loc[date,row.b]):
                        if state: raise ValueError('Missing price during pair trade')
                        continue
                    if name=='volatility_ratio':
                        current=np.log(f['vol20'].loc[date,row.a]/f['vol20'].loc[date,row.b])
                        z=(current-row.ratio_mean)/row.ratio_sd
                    else:
                        spread=np.log(px.loc[date,row.a])-row.alpha-row.beta*np.log(px.loc[date,row.b])
                        z=(spread-row['mean'])/row.sd
                    if not np.isfinite(z): continue
                    if state:
                        age+=1
                        crossed=(state==1 and z>=-.5) or (state==-1 and z<=.5)
                        if crossed or abs(z)>=4 or age>=20 or date==test[-1]:
                            trades.append([date,year,name,row.a,row.b,'exit',z,age])
                            state=0;age=0
                    elif abs(z)>=2 and abs(z)<4 and date!=test[-1]:
                        state=-int(np.sign(z));age=0
                        trades.append([date,year,name,row.a,row.b,'entry',z,0])
                    if state:
                        # y - beta*x spread; gross per pair limited to 1 / selected pairs.
                        weights[name].loc[date,row.a]+=state/(1+abs(row.beta))/len(chosen)
                        weights[name].loc[date,row.b]+=-state*row.beta/(1+abs(row.beta))/len(chosen)
        print(f'Pairs formation {year}: {len(table)} tested',flush=True)
    table=pd.concat(formations,ignore_index=True)
    table.to_csv(OUT/'pair_formation_tests.csv',index=False)
    pd.DataFrame(annual,columns=['year','strategy','pairs_tested','candidates','selected']).to_csv(OUT/'pair_selection_yearly.csv',index=False)
    pd.DataFrame(trades,columns=['signal_date','year','strategy','a','b','action','z','holding_signal_days']).to_csv(OUT/'pair_signals.csv',index=False)
    all_results=[]
    for name,w in weights.items():
        assert w.abs().sum(axis=1).le(1+1e-10).all()
        w.to_parquet(OUT/f'pair_weights_{name}.parquet')
        for cost,borrow in [(0.,0.),(COST,BORROW),(.001,.06)]:
            g=simulate(r,w,cost=cost,borrow=borrow,tradable=tradable)
            g=g.loc[g.index>=pd.Timestamp('2020-01-01')].copy();g['strategy']=name;g['cost_bps']=cost*10000;g['borrow_rate']=borrow
            all_results.append(g.reset_index())
    perf=pd.concat(all_results,ignore_index=True)
    perf.to_parquet(OUT/'pairs_daily.parquet',index=False)
    summary=perf.groupby(['strategy','cost_bps','borrow_rate']).apply(stats,include_groups=False)
    summary.to_csv(OUT/'pairs_summary.csv')
    perf.assign(year=perf.date.dt.year).groupby(['year','strategy','cost_bps','borrow_rate']).apply(stats,include_groups=False).to_csv(OUT/'pairs_yearly.csv')
    return perf,summary


def convergence(px,eligible,f):
    """Does volatility-gap closure imply a profitable ETF relative-price trade?"""
    rows=[]
    for a,b in combinations(px.columns,2):
        gap=np.log(f['vol20'][a]/f['vol20'][b]).replace([np.inf,-np.inf],np.nan)
        mean=gap.shift(1).rolling(120,min_periods=100).mean()
        sd=gap.shift(1).rolling(120,min_periods=100).std()
        z=(gap-mean)/sd.where(sd.gt(1e-8))
        future_gap=gap.shift(-20)
        fwd=px.shift(-21)/px.shift(-1)-1
        for i in range(252,len(px.index)-21,5):
            date=px.index[i]
            if date<pd.Timestamp('2020-01-01') or not (eligible.loc[date,a] and eligible.loc[date,b]): continue
            if not np.isfinite(z.iloc[i]) or abs(z.iloc[i])<2: continue
            closing=abs(future_gap.iloc[i]-mean.iloc[i])-abs(gap.iloc[i]-mean.iloc[i])
            ret=-np.sign(z.iloc[i])*(fwd.loc[date,a]-fwd.loc[date,b])/2
            rows.append([date,a,b,z.iloc[i],closing,ret])
    events=pd.DataFrame(rows,columns=['date','a','b','z','change_in_abs_logvol_gap','naive_price_pair_return'])
    events.to_csv(OUT/'volatility_gap_events.csv',index=False)
    if len(events):
        per=events.groupby('date')[['change_in_abs_logvol_gap','naive_price_pair_return']].mean()
        summary=per.mean().to_frame('date_equal_mean')
        summary['hac_t']=per.apply(hac)
        summary['signal_dates']=len(per)
        summary.to_csv(OUT/'volatility_gap_summary.csv')


def checks():
    # A t-close decision cannot earn either t's or t+1's price movement.
    dates=pd.date_range('2020-01-01',periods=5)
    returns=pd.DataFrame({'x':[0.,.5,.1,-.1,0.]},index=dates)
    decision=pd.DataFrame({'x':[1.,np.nan,np.nan,np.nan,np.nan]},index=dates)
    result=simulate(returns,decision,cost=0.)
    np.testing.assert_allclose(result.ret,[0.,0.,.1,-.1,0.])
    costed=simulate(returns,decision,cost=.001)
    assert costed.ret.iloc[1]<0 and np.isclose(costed.transaction_cost.iloc[1],.001)
    flat=simulate(returns,decision*0,cost=.001)
    assert flat.ret.eq(0).all()
    # An exit cannot execute on an unobserved/suspended close.
    rr=pd.DataFrame({'x':[0.,0.,.1,.2,0.]},index=dates)
    dd=pd.DataFrame({'x':[1.,0.,0.,np.nan,np.nan]},index=dates)
    observed=pd.DataFrame({'x':[True,True,False,True,True]},index=dates)
    locked=simulate(rr,dd,cost=0.,tradable=observed)
    np.testing.assert_allclose(locked.ret,[0.,0.,.1,.2,0.])


def plot(alloc,pair):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for name in ['equal','inverse_vol','high_expansion','low_expansion','low_cv']:
        z=alloc[(alloc.strategy==name)&(alloc.risk_rule=='full')&alloc.cost_bps.eq(5)].sort_values('date')
        axes[0].plot(z.date,(1+z.ret).cumprod(),label=name)
    for name in ['correlation_price','cointegration_fdr_only','volatility_ratio']:
        z=pair[(pair.strategy==name)&pair.cost_bps.eq(5)].sort_values('date')
        axes[1].plot(z.date,(1+z.ret).cumprod(),label=name)
    axes[0].set_title('Sector ETF allocation: net, 5bp one-way')
    axes[1].set_title('Pair diagnostics: net, 5bp + 3% short fee')
    for ax in axes: ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(OUT/'sector_allocation_pairs.png',dpi=160);plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    checks()
    px,r,eligible,f,tradable=load()
    alloc,summary=allocation(px,r,eligible,f,tradable)
    pair,psummary=pairs(px,r,eligible,f,tradable)
    convergence(px,eligible,f)
    plot(alloc,pair)
    (OUT/'audit.json').write_text(json.dumps({'etfs':len(px.columns),'history_start':str(px.index.min().date()),'end':str(px.index.max().date()),
        'rotation_execution':'signal t close, rebalance t+1 close, earns returns from t+2',
        'history_window':252,'min_observed_prices_in_window':240,'minimum_etfs_rotation':6,'liquidity_min_20day_thousand_yuan':5000,
        'pair_formation_days':252,'pair_tests_fdr':.05,'entry_z':2,'exit_z':.5,'stop_z':4,'max_holding_signal_days':20,
        'cost_one_way':COST,'short_borrow_scenario':BORROW,'cash_interest':0,'causal_execution_checks':True},indent=2),encoding='utf-8')
    print('ALLOCATION\n'+summary.loc[('full',5.)].round(5).to_string())
    print('PAIRS\n'+psummary.round(5).to_string())


if __name__=='__main__':main()
