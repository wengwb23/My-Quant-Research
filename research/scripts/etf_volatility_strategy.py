"""ETF volatility selection focused on net active return, fixed research rules.

No orders. Run python etf_volatility_strategy.py. Keeps all prior experiments.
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
import statsmodels.api as sm
from research_sector_allocation import simulate,stats,checks
from research_context import hac

ROOT=PROJECT_ROOT
OUT=ROOT/'research/results/etf_volatility_results'
CONFIG=json.loads((ROOT/'etf_volatility_config.json').read_text(encoding='utf-8'))
PURE=['log_vol20','expansion','cv_vov','vol20_to_60']
SIGNED=PURE+['up_variance_share5','up_variance_share20']


def feature_frames(px):
    r=np.log(px/px.shift(1))
    vol5=r.rolling(5,min_periods=5).std()
    vol20=r.rolling(20,min_periods=20).std()
    vol60=r.rolling(60,min_periods=60).std()
    f={'log_vol20':np.log(vol20.where(vol20.gt(1e-8))),
       'expansion':vol5/vol5.shift(1).rolling(5,min_periods=5).mean().where(lambda x:x>1e-8),
       'cv_vov':vol5.rolling(5,min_periods=5).std()/vol5.rolling(5,min_periods=5).mean().where(lambda x:x>1e-8),
       'vol20_to_60':vol20/vol60.where(vol60.gt(1e-8))}
    for h in [5,20]:
        total=r.pow(2).rolling(h,min_periods=h).sum()
        positive=r.where(r.gt(0),0).pow(2).rolling(h,min_periods=h).sum()
        f[f'up_variance_share{h}']=positive/total.where(total.gt(1e-12))
    return f


def data():
    prices=pd.read_parquet(ROOT/CONFIG['universe_source'])
    assert not prices.duplicated(['date','ts_code']).any()
    cal=pd.DatetimeIndex(pd.read_parquet(ROOT/'data/benchmark.parquet').date.sort_values().unique())
    observed=prices.pivot(index='date',columns='ts_code',values='adj_close').reindex(cal)
    tradable=observed.notna()
    px=observed.ffill(limit=5)
    amount=prices.pivot(index='date',columns='ts_code',values='amount').reindex_like(px)
    eligible=tradable.rolling(252,min_periods=252).sum().ge(240)&tradable&amount.rolling(20,min_periods=19).mean().ge(5000)
    frames=feature_frames(px)
    for f in frames.values(): eligible &= f.notna() & np.isfinite(f)
    future=px.shift(-6)/px.shift(-1)-1
    # Training and decision dates have identical, fixed five-market-day anchoring.
    rows=[]
    for i in range(252,len(px.index),CONFIG['rebalance_every_market_days']):
        date=px.index[i];codes=px.columns[eligible.iloc[i]]
        if len(codes)<6: continue
        g=pd.DataFrame({'date':date,'code':codes,'fwd5':future.loc[date,codes].to_numpy()})
        for name,frame in frames.items():g[name]=frame.loc[date,codes].to_numpy()
        g['label_end']=px.index[i+6] if i+6<len(px.index) else pd.NaT
        rows.append(g)
    panel=pd.concat(rows,ignore_index=True)
    panel['fwd_excess5']=panel.fwd5-panel.groupby('date').fwd5.transform('mean')
    # Contemporaneous ranks only. Target values may be future; input ranks never are.
    panel[SIGNED]=panel.groupby('date')[SIGNED].rank(pct=True)-.5
    midpoint=len(px)//2
    short=feature_frames(px.iloc[:midpoint+1])
    for name in frames:
        np.testing.assert_allclose(short[name].iloc[-1],frames[name].iloc[midpoint],equal_nan=True)
    panel.to_parquet(OUT/'training_panel.parquet',index=False)
    return px,px/px.shift(1)-1,tradable,eligible,frames,panel


def predict(panel):
    pieces=[]; audit=[];coefs=[]
    for year in range(CONFIG['first_test_year'],int(panel.date.dt.year.max())+1):
        boundary=pd.Timestamp(year,1,1)
        train=panel[(panel.date<boundary)&(panel.label_end<boundary)].dropna(subset=['fwd_excess5'])
        test=panel[panel.date.dt.year.eq(year)]
        if len(train)<CONFIG['minimum_training_rows'] or test.empty:continue
        assert train.label_end.max()<test.date.min()
        z=test[['date','code','fwd5','fwd_excess5']].copy()
        w=1/train.groupby('date').date.transform('size'); w/=w.mean()
        for name,features in [('pure_vol',PURE),('signed_vol',SIGNED)]:
            model=Ridge(alpha=CONFIG['ridge_alpha'])
            model.fit(train[features],train.fwd_excess5,sample_weight=w)
            z[name]=model.predict(test[features])
            for feature,value in zip(features,model.coef_):coefs.append([year,name,feature,value])
        pieces.append(z)
        audit.append([year,len(train),train.date.min(),train.date.max(),train.label_end.max(),test.date.min(),test.date.max()])
    pred=pd.concat(pieces,ignore_index=True)
    assert not pred.duplicated(['date','code']).any()
    pred.to_parquet(OUT/'predictions.parquet',index=False)
    pd.DataFrame(audit,columns=['test_year','training_rows','train_first_signal','train_last_signal','last_train_label_end','test_first_signal','test_last_signal']).to_csv(OUT/'walk_forward_audit.csv',index=False)
    pd.DataFrame(coefs,columns=['year','model','feature','coefficient']).to_csv(OUT/'coefficients.csv',index=False)
    return pred


def select(score,previous,entry,market_i,k,buffered):
    ranked=score.sort_values(ascending=False,kind='stable')
    k=min(k,len(ranked))
    if not buffered:return list(ranked.index[:k])
    cutoff=max(k,int(np.ceil(len(ranked)*CONFIG['retention_rank_fraction'])))
    ranks={code:i+1 for i,code in enumerate(ranked.index)}
    retained=[]
    for code in previous:
        if code not in ranks:continue
        age=market_i-entry[code]
        if age<CONFIG['minimum_holding_market_days'] or ranks[code]<=cutoff:
            retained.append(code)
    # Eligibility loss overrides the holding period. Universe contraction is deterministic.
    if len(retained)>k: retained=sorted(retained,key=lambda c:ranks[c])[:k]
    fill=[c for c in ranked.index if c not in retained][:k-len(retained)]
    return retained+fill


def decisions(px,frames,pred):
    names=['equal','raw_expansion','buffered_expansion','buffered_pure_vol','buffered_signed_vol']
    matrices={name:pd.DataFrame(np.nan,index=px.index,columns=px.columns) for name in names}
    ledgers=[]
    for name in names:
        held=[];entry={}
        for date,g in pred.groupby('date',sort=True):
            idx=px.index.get_loc(date)
            codes=g.code
            if name=='equal':selected=list(codes)
            else:
                if name in ['raw_expansion','buffered_expansion']:
                    score=frames['expansion'].loc[date,codes]
                else:
                    score=g.set_index('code')['pure_vol' if name=='buffered_pure_vol' else 'signed_vol']
                selected=select(score,held,entry,idx,CONFIG['selection_count'],name!='raw_expansion')
            for code in selected:
                if code not in held:entry[code]=idx
            weights=pd.Series(0.,index=px.columns);weights.loc[selected]=1/len(selected)
            assert weights.ge(0).all() and np.isclose(weights.sum(),1.)
            if name!='equal':assert weights.max()<=1/CONFIG['selection_count']+1e-10
            matrices[name].loc[date]=weights
            for code in selected:
                ledgers.append([date,name,code,weights[code],code not in held,idx-entry[code],len(codes)])
            held=selected
    ledger=pd.DataFrame(ledgers,columns=['signal_date','strategy','code','target_weight','new_entry','holding_market_days_at_signal','eligible_count'])
    ledger.to_csv(OUT/'selection_ledger.csv',index=False)
    for name,matrix in matrices.items():matrix.to_parquet(OUT/f'weights_{name}.parquet')
    return matrices,ledger


def evaluate(r,tradable,matrices):
    first=min(m.dropna(how='all').index.min() for m in matrices.values())
    first_position=r.index.get_loc(first)+1
    results=[]
    for name,weights in matrices.items():
        for cost in CONFIG['one_way_cost_bps']:
            z=simulate(r,weights,cost=cost/10000,tradable=tradable).iloc[first_position:].copy()
            z['strategy']=name;z['cost_bps']=cost;results.append(z.reset_index())
    daily=pd.concat(results,ignore_index=True)
    assert not daily.duplicated(['date','strategy','cost_bps']).any()
    daily.to_parquet(OUT/'daily.parquet',index=False)
    summary=daily.groupby(['cost_bps','strategy']).apply(stats,include_groups=False)
    summary.to_csv(OUT/'summary.csv')
    daily.assign(year=daily.date.dt.year).groupby(['year','cost_bps','strategy']).apply(stats,include_groups=False).to_csv(OUT/'yearly.csv')
    paired=[]
    for cost,g in daily.groupby('cost_bps'):
        pivot=g.pivot(index='date',columns='strategy',values='ret')
        for name in matrices:
            diff=pivot[name]-pivot.equal
            tracking=diff.std()*np.sqrt(252)
            annual=diff.mean()*252
            paired.append([cost,name,annual,tracking,annual/tracking if tracking>1e-10 else np.nan,hac(diff,lag=20)])
    active=pd.DataFrame(paired,columns=['cost_bps','strategy','annual_arithmetic_active','tracking_error','information_ratio','active_hac_t'])
    active.to_csv(OUT/'active_summary.csv',index=False)
    # Calendar regimes are diagnostics, not an untouched holdout after prior research.
    cuts=[]
    for label,lo,hi in [('2021_2022','2021-01-01','2022-12-31'),('2023_2026','2023-01-01','2026-12-31')]:
        z=daily[daily.date.between(lo,hi)]
        tab=z.groupby(['cost_bps','strategy']).apply(stats,include_groups=False).reset_index()
        tab['period']=label;cuts.append(tab)
    pd.concat(cuts,ignore_index=True).to_csv(OUT/'period_summary.csv',index=False)
    alpha=[]
    for cost,g in daily.groupby('cost_bps'):
        wide=g.pivot(index='date',columns='strategy',values='ret')
        design=sm.add_constant(wide.equal)
        for name in matrices:
            if name=='equal':continue
            fit=sm.OLS(wide[name],design).fit(cov_type='HAC',cov_kwds={'maxlags':20})
            alpha.append([cost,name,float(fit.params['const'])*252,float(fit.tvalues['const']),float(fit.params['equal'])])
    pd.DataFrame(alpha,columns=['cost_bps','strategy','annual_arithmetic_alpha','alpha_hac_t','beta_vs_equal']).to_csv(OUT/'benchmark_beta_alpha.csv',index=False)
    return daily,summary,active


def plot(daily):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    z=daily[daily.cost_bps.eq(5)].pivot(index='date',columns='strategy',values='ret')
    for name in z:
        wealth=(1+z[name]).cumprod()
        axes[0].plot(z.index,wealth,label=name)
        if name!='equal':axes[1].plot(z.index,wealth/(1+z.equal).cumprod(),label=name)
    axes[0].set_title('Net wealth: 5bp per one-way traded notional')
    axes[1].set_title('Relative wealth / same-universe equal weight')
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(OUT/'volatility_selection.png',dpi=160);plt.close(fig)


def validation_checks():
    checks()
    score=pd.Series({'a':5.,'b':4.,'c':3.,'d':2.,'e':1.,'f':0.,'g':-1.})
    held=['c','d','e','f','g'];entry={c:0 for c in held}
    # Minimum holding protects a recent entry even when its score falls.
    protected=select(score,held,entry,5,5,True)
    assert protected==held
    changed=select(score,held,entry,15,5,True)
    assert set(changed)=={'a','b','c','d','e'}
    # Ineligible ETF is removed even inside its minimum holding period.
    removed=select(score.drop('g'),held,entry,5,5,True)
    assert 'g' not in removed


def main():
    OUT.mkdir(exist_ok=True)
    validation_checks()
    px,r,tradable,eligible,frames,panel=data()
    pred=predict(panel)
    matrices,ledger=decisions(px,frames,pred)
    daily,summary,active=evaluate(r,tradable,matrices)
    plot(daily)
    latest=ledger.signal_date.max()
    # A dated model snapshot, never an implicit current trading instruction.
    ledger[ledger.signal_date.eq(latest)].to_csv(OUT/'latest_research_snapshot.csv',index=False)
    primary=CONFIG['primary_candidate']
    snapshot=ledger[ledger.signal_date.eq(latest)&ledger.strategy.eq(primary)].copy()
    metadata=pd.read_parquet(ROOT/'data/sector_etfs/metadata.parquet')
    snapshot=snapshot.merge(metadata[['ts_code','name','sector_proxy']],left_on='code',right_on='ts_code',validate='one_to_one')
    snapshot.to_csv(OUT/'primary_research_snapshot.csv',index=False,encoding='utf-8-sig')
    evidence=active[(active.cost_bps.eq(5))&active.strategy.eq(primary)].iloc[0]
    (OUT/'strategy_status.json').write_text(json.dumps({'candidate':primary,'objective':CONFIG['objective'],
        'stage':'research_candidate','alpha_evidence':'insufficient','active_hac_t_5bp':float(evidence.active_hac_t),
        'data_end':str(px.index.max().date()),'snapshot_signal_date':str(latest.date()),'live_trading_enabled':False},indent=2),encoding='utf-8')
    audit={'config':CONFIG,'data_end':str(px.index.max().date()),'latest_signal_date':str(latest.date()),
           'oos_start':str(daily.date.min().date()),'oos_end':str(daily.date.max().date()),'prediction_rows':len(pred),
           'signal_dates':int(pred.date.nunique()),'history_truncated_feature_check':True,'execution_and_buffer_checks':True,
           'unseen_final_holdout':False,'live_orders':False}
    (OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print(summary.loc[5].round(5).to_string())
    print(active[active.cost_bps.eq(5)].round(5).to_string(index=False))


if __name__=='__main__':main()
