"""Monday-open / Friday-close stock pilot, causal ranks and annual walk-forward Ridge.

Historical CSI300 snapshots, no reranking after failed entries, delayed blocked sales.
Cost assumptions are scenarios, not a reconstruction of historical brokerage/tax.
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
from threadpoolctl import threadpool_limits
from research_context import hac

ROOT=PROJECT_ROOT
OUT=ROOT/'research/results/research_weekly_stock_results'
FACTORS=['vol5','vol20','expansion','vov','turn20','abnormal_turn','ret5','peer_ret5']


def feature_frames(px,turn):
    r=np.log(px/px.shift(1));v5=r.rolling(5,min_periods=5).std()
    return {'vol5':v5,'vol20':r.rolling(20,min_periods=20).std(),
        'expansion':v5/v5.shift(1).rolling(5,min_periods=5).mean().where(lambda x:x>1e-8),
        'vov':v5.rolling(5,min_periods=5).std()/v5.rolling(5,min_periods=5).mean().where(lambda x:x>1e-8),
        'turn20':turn.rolling(20,min_periods=20).mean(),
        'abnormal_turn':turn.rolling(5,min_periods=5).mean()/turn.shift(5).rolling(20,min_periods=20).mean().where(lambda x:x>1e-8),
        'ret5':px/px.shift(5)-1}


def load():
    p=pd.read_parquet(ROOT/'data/prices.parquet');b=pd.read_parquet(ROOT/'data/daily_basic.parquet')
    dates=pd.DatetimeIndex(sorted(pd.read_parquet(ROOT/'data/benchmark.parquet').date.unique()))
    codes=sorted(p.code.unique());data={}
    for api in ['daily','stk_limit']:
        z=pd.read_parquet(ROOT/f'data/weekly_stocks/{api}.parquet').rename(columns={'ts_code':'code','trade_date':'date'})
        z['date']=pd.to_datetime(z.date)
        assert not z.duplicated(['date','code']).any()
        for col in z.columns.difference(['code','date']):
            data[col]=z.pivot(index='date',columns='code',values=col).reindex(index=dates,columns=codes)
    # Verify supplemental raw close prices against the established research snapshot.
    raw=p.pivot(index='date',columns='code',values='close').reindex_like(data['close'])
    ok=raw.notna() & data['close'].notna()
    maxdiff=(raw-data['close']).where(ok).abs().max().max()
    assert maxdiff<1e-6, f'Historical close revisions: {maxdiff}'
    adj=p.pivot(index='date',columns='code',values='adj_factor').reindex_like(raw)
    data['adj_close']=data['close']*adj;data['adj_open']=data['open']*adj
    data['turn']=b.pivot(index='date',columns='code',values='turnover_rate').reindex_like(raw)
    return data,dates,codes


def build(data,dates):
    px=data['adj_close'];f=feature_frames(px,data['turn'])
    membership=pd.read_parquet(ROOT/'data/membership.parquet');snaps=pd.DatetimeIndex(sorted(membership.trade_date.unique()))
    industry=pd.read_parquet(ROOT/'research/results/research_industry_results/daily_industry_map.parquet')
    industry=industry.set_index(['date','code']).industry
    names=pd.read_parquet(ROOT/'data/weekly_stocks/namechange.parquet')
    for c in ['start_date','end_date','ann_date']:names[c]=pd.to_datetime(names[c],errors='coerce')
    bad=names[names.name.fillna('').str.contains('ST|退',case=False,regex=True)].copy()
    amount=data['amount'].rolling(20,min_periods=20).mean()
    history=px.notna().rolling(126,min_periods=126).sum()
    rows=[];cal=[]
    # Holiday-shortened weeks are skipped using the known trading calendar, not realized prices.
    for monday in dates[dates.dayofweek==0]:
        friday=monday+pd.Timedelta(days=4)
        if friday not in dates:continue
        k=dates.get_loc(monday)
        if k==0:continue
        signal=dates[k-1];j=snaps.searchsorted(signal,side='left')-1
        if j<0:continue
        members=membership[membership.trade_date.eq(snaps[j])].code
        g=pd.DataFrame({'code':members.to_numpy(),'signal':signal,'entry':monday,'exit':friday})
        for col,frame in f.items():g[col]=frame.loc[signal,members].to_numpy()
        g['industry']=industry.reindex(pd.MultiIndex.from_arrays([[signal]*len(g),g.code])).to_numpy()
        g['amount20']=amount.loc[signal,members].to_numpy()
        g['history']=history.loc[signal,members].to_numpy()
        g['current_close']=data['close'].loc[signal,members].to_numpy()
        active_bad=bad[(bad.start_date<=signal)&(bad.end_date.isna()|(bad.end_date>=signal))&
            (bad.ann_date.isna()|(bad.ann_date<=signal))].ts_code
        g=g[~g.code.isin(active_bad)&g.history.ge(100)&g.amount20.ge(20000)&g.current_close.gt(0)].copy()
        g=g.replace([np.inf,-np.inf],np.nan).dropna(subset=list(f)+['industry'])
        # Industry median controls common preceding price movement, at signal time only.
        g['peer_ret5']=g.ret5-g.groupby('industry').ret5.transform('median')
        if len(g)<100:continue
        codes=g.code
        g['fwd_return']=(data['adj_close'].loc[friday,codes]/data['adj_open'].loc[monday,codes]-1).to_numpy()
        g['weekend_gap']=(data['adj_open'].loc[monday,codes]/data['adj_close'].loc[signal,codes]-1).to_numpy()
        g['excess_return']=g.fwd_return-g.fwd_return.mean()
        rows.append(g);cal.append([signal,monday,friday,snaps[j],len(g)])
    panel=pd.concat(rows,ignore_index=True)
    # Prefix invariance checks the entirety of the numeric feature construction.
    j=len(px)//2;prefix=feature_frames(px.iloc[:j+1],data['turn'].iloc[:j+1])
    for col in f:np.testing.assert_allclose(f[col].iloc[j],prefix[col].iloc[-1],equal_nan=True)
    assert not panel.duplicated(['signal','code']).any()
    panel.to_parquet(OUT/'feature_panel.parquet',index=False)
    pd.DataFrame(cal,columns=['signal','entry','exit','membership_snapshot','eligible']).to_csv(OUT/'calendar.csv',index=False)
    return panel


def scores_and_models(panel):
    z=panel.copy();r=panel.groupby('signal')[FACTORS].rank(pct=True)-.5
    z['low_vol']=-r.vol20;z['low_turn']=-r.turn20
    # Two directional hypotheses share exactly the same activity/expansion magnitude.
    activity=(r.abnormal_turn+.5+r.expansion+.5)/2
    z['active_continuation']=r.peer_ret5*activity
    z['active_reversal']=-r.peer_ret5*activity
    z['quiet_reversal']=-r.peer_ret5-.5*r.turn20-.5*r.vol20
    interactions=pd.DataFrame({'activity_x_return':r.peer_ret5*activity,'turn_x_vol':r.turn20*r.vol20},index=r.index)
    x=pd.concat([r,interactions],axis=1)
    z['ridge']=np.nan;audit=[];coef=[]
    for year in range(2020,int(panel.entry.dt.year.max())+1):
        test=z[z.entry.dt.year.eq(year)]
        if test.empty:continue
        cutoff=test.signal.min();train=z[(z.exit<cutoff)&z.excess_return.notna()]
        if train.signal.nunique()<100:continue
        weights=1/train.groupby('signal').signal.transform('size');weights/=weights.mean()
        m=Ridge(alpha=100).fit(x.loc[train.index],train.excess_return,sample_weight=weights)
        z.loc[test.index,'ridge']=m.predict(x.loc[test.index])
        audit.append([year,cutoff,train.exit.max(),train.signal.nunique(),len(train),len(test)])
        coef.extend([[year,c,v] for c,v in zip(x.columns,m.coef_)])
        assert train.exit.max()<cutoff
    pd.DataFrame(audit,columns=['year','cutoff','last_training_exit','training_weeks','training_rows','test_rows']).to_csv(OUT/'training_audit.csv',index=False)
    pd.DataFrame(coef,columns=['year','feature','coefficient']).to_csv(OUT/'ridge_coefficients.csv',index=False)
    z=z[z.entry.dt.year.ge(2020)&z.ridge.notna()].copy()
    # Same investable population and test weeks for every method.
    rules=['equal_all','low_vol','low_turn','active_continuation','active_reversal','quiet_reversal','ridge']
    holdings=[];diagnostic=[]
    for signal,g in z.groupby('signal',sort=True):
        for factor in FACTORS:
            for target in ['fwd_return','weekend_gap']:
                valid=g[[factor,target]].dropna()
                diagnostic.append([signal,factor,target,len(valid),valid[factor].corr(valid[target],method='spearman')])
        for rule in rules:
            if rule=='equal_all':picked=g
            else:
                chosen=[];counts={}
                for idx,row in g.sort_values([rule,'code'],ascending=[False,True]).iterrows():
                    if counts.get(row.industry,0)>=4:continue
                    chosen.append(idx);counts[row.industry]=counts.get(row.industry,0)+1
                    if len(chosen)==20:break
                picked=g.loc[chosen]
                assert len(picked)==20
            for row in picked.itertuples():holdings.append([rule,signal,row.entry,row.exit,row.code,row.industry,1/len(picked)])
    h=pd.DataFrame(holdings,columns=['strategy','signal','entry','exit','code','industry','weight'])
    h.to_parquet(OUT/'planned_holdings.parquet',index=False)
    d=pd.DataFrame(diagnostic,columns=['signal','factor','target','n','ic']);d.to_csv(OUT/'factor_ic.csv',index=False)
    d.groupby(['target','factor']).agg(mean_ic=('ic','mean'),hac_t=('ic',lambda a:hac(a,lag=4)),weeks=('ic','count')).to_csv(OUT/'factor_summary.csv')
    z.to_parquet(OUT/'scored_panel.parquet',index=False)
    return h,z


def event_diagnostics(z):
    rows=[]
    for signal,g in z.groupby('signal'):
        activity=g.abnormal_turn.rank(pct=True)
        expansion=g.expansion.rank(pct=True)
        groups={'up_active_expand':g.ret5.gt(0)&activity.ge(.7)&expansion.ge(.7),
                'down_active_expand':g.ret5.lt(0)&activity.ge(.7)&expansion.ge(.7),
                'up_quiet':g.ret5.gt(0)&activity.le(.3),
                'down_quiet':g.ret5.lt(0)&activity.le(.3)}
        for event,mask in groups.items():
            a=g[mask]
            if len(a)<5:continue
            for target in ['fwd_return','weekend_gap']:
                valid=a[target].dropna()
                rows.append([signal,event,target,len(valid),valid.mean()-g[target].mean()])
    d=pd.DataFrame(rows,columns=['signal','event','target','n','excess'])
    d.to_csv(OUT/'event_periods.csv',index=False)
    d.groupby(['event','target']).agg(weeks=('excess','count'),mean_excess=('excess','mean'),hac_t=('excess',lambda a:hac(a,lag=4))).to_csv(OUT/'event_summary.csv')


def simulate(data,dates,holdings,buy,sell,entry_mode='open',stale_haircut_days=None,simulation_start=None,simulation_end=None,
             capital=None,minimum_commission=5.,sell_tax=0.):
    """Adjusted-price units with cash and deferred exits, no future-data eligibility filter."""
    codes=list(data['close'].columns);col={c:i for i,c in enumerate(codes)}
    close=data['adj_close'].ffill().to_numpy();quote=data['close'].to_numpy();volume=data['vol'].to_numpy()
    entryraw=data[entry_mode].to_numpy();entryadj=data['adj_'+entry_mode].to_numpy()
    up=data['up_limit'].to_numpy();down=data['down_limit'].to_numpy()
    if stale_haircut_days is not None:
        close=close.copy();missing=np.zeros(len(codes),dtype=int)
        for k in range(len(dates)):
            missing=np.where(np.isfinite(quote[k]),0,missing+1)
            close[k,missing>stale_haircut_days]=0.
    groups={d:g for d,g in holdings.groupby('entry')}
    positions={};cash=1.;ledger=[];trades=[];last=1.
    start=holdings.entry.min() if simulation_start is None else pd.Timestamp(simulation_start)
    end=holdings.exit.max() if simulation_end is None else pd.Timestamp(simulation_end)
    for k,date in enumerate(dates):
        if date<start or date>end:continue
        def nav():return cash+sum(v[0]*close[k,j] for j,v in positions.items())
        if date in groups:
            g=groups[date]
            # Pending stock valued at today's observable opening quote if available, else previous close.
            opening_wealth=cash+sum(v[0]*(entryadj[k,j] if np.isfinite(entryadj[k,j]) else close[k-1,j]) for j,v in positions.items())
            budget=min(cash,opening_wealth);before_cash=cash
            for row in g.itertuples():
                j=col[row.code];allocation=budget*row.weight
                reason=''
                if j in positions:reason='pending_previous_holding'
                elif not np.isfinite(entryraw[k,j]) or not np.isfinite(entryadj[k,j]) or not volume[k,j]>0:reason='no_quote'
                elif not np.isfinite(up[k,j]):reason='missing_limit'
                elif entryraw[k,j]>=up[k,j]-.005:reason='at_upper_limit'
                if reason:
                    trades.append([date,row.code,'skip_buy',reason,allocation,0.]);continue
                if capital is None:
                    units=allocation/(entryadj[k,j]*(1+buy));fee=allocation*buy/(1+buy)
                else:
                    shares=int(allocation*capital/entryraw[k,j]/100)*100
                    while shares:
                        value=shares*entryraw[k,j]/capital
                        fee=max(minimum_commission/capital,value*buy)
                        if value+fee<=allocation:
                            break
                        shares-=100
                    if not shares:
                        trades.append([date,row.code,'skip_buy','insufficient_for_lot',allocation,0.]);continue
                    units=value/entryadj[k,j];allocation=value+fee
                cash-=allocation
                positions[j]=[units,row.exit]
                trades.append([date,row.code,'buy','filled_assumption',allocation,fee])
            assert cash>=-1e-10 and cash<=before_cash+1e-10
        for j,(units,due) in list(positions.items()):
            if date<due:continue
            reason=''
            if not np.isfinite(quote[k,j]) or not volume[k,j]>0:reason='no_quote'
            elif not np.isfinite(down[k,j]):reason='missing_limit'
            elif quote[k,j]<=down[k,j]+.005:reason='at_lower_limit'
            if reason:
                trades.append([date,codes[j],'defer_sell',reason,units*close[k,j],0.]);continue
            value=units*close[k,j]
            tax_rate=sell_tax(date) if callable(sell_tax) else sell_tax
            fee=value*sell if capital is None else max(minimum_commission/capital,value*sell)+value*tax_rate
            cash+=value-fee;del positions[j]
            trades.append([date,codes[j],'sell','late' if date>due else 'on_time',value,fee])
        wealth=nav();assert np.isfinite(wealth) and wealth>0
        stale=sum(1 for j in positions if not np.isfinite(quote[k,j]))
        ledger.append([date,wealth,wealth/last-1,cash/wealth,len(positions),stale]);last=wealth
    return pd.DataFrame(ledger,columns=['date','wealth','return','cash_weight','positions','stale_positions']),pd.DataFrame(trades,columns=['date','code','side','reason','value','fee'])


def metrics(a):
    years=(a.date.iloc[-1]-a.date.iloc[0]).days/365.25
    wealth=np.r_[1.,a.wealth.to_numpy()];dd=(wealth/np.maximum.accumulate(wealth)-1).min()
    return [a.wealth.iloc[-1]**(1/years)-1,a['return'].std()*np.sqrt(252),dd,a.wealth.iloc[-1]]


def run(data,dates,h):
    summary=[];weeks=[];ledgers=[];trade_counts=[]
    # All-in scenarios deliberately avoid claiming exact historical taxes or fees.
    for bpsbuy,bpssell in [(0,0),(5,15),(10,20)]:
        for strategy,g in h.groupby('strategy',sort=False):
            ledger,trades=simulate(data,dates,g,bpsbuy/1e4,bpssell/1e4)
            summary.append([strategy,bpsbuy+bpssell,'open']+metrics(ledger))
            ledger['strategy']=strategy;ledger['roundtrip_bps']=bpsbuy+bpssell;ledgers.append(ledger)
            endpoints=g[['entry','exit']].drop_duplicates().sort_values('entry');previous=1.
            for row in endpoints.itertuples():
                value=ledger.loc[ledger.date.eq(row.exit),'wealth'].iloc[0]
                weeks.append([strategy,bpsbuy+bpssell,row.entry,row.exit,value/previous-1]);previous=value
            if bpsbuy==5:
                trades.to_parquet(OUT/f'trades_{strategy}.parquet',index=False)
                for (side,reason),t in trades.groupby(['side','reason']):trade_counts.append([strategy,side,reason,len(t),t.value.sum(),t.fee.sum()])
        # Entry timing sensitivity does not change the Friday selection.
    for strategy,g in h.groupby('strategy',sort=False):
        ledger,_=simulate(data,dates,g,.0005,.0015,entry_mode='close')
        summary.append([strategy,20,'close']+metrics(ledger))
    s=pd.DataFrame(summary,columns=['strategy','roundtrip_bps','entry_mode','cagr','annual_vol','max_drawdown','wealth'])
    s.to_csv(OUT/'summary.csv',index=False)
    pd.concat(ledgers,ignore_index=True).to_parquet(OUT/'daily_ledger.parquet',index=False)
    w=pd.DataFrame(weeks,columns=['strategy','roundtrip_bps','entry','exit','return']);w.to_csv(OUT/'weekly_returns.csv',index=False)
    pd.DataFrame(trade_counts,columns=['strategy','side','reason','events','notional_initial_wealth_units','fee_initial_wealth_units']).to_csv(OUT/'execution_audit.csv',index=False)
    comparisons=[];yearly=[]
    for cost,g in w.groupby('roundtrip_bps'):
        wide=g.pivot(index='entry',columns='strategy',values='return')
        for rule in wide:
            if rule=='equal_all':continue
            active=wide[rule]-wide.equal_all
            rng=np.random.default_rng(42);a=active.to_numpy();boot=[]
            # Circular blocks retain four-week clusters; illustrative, no multiple-test correction.
            for _ in range(2000):
                starts=rng.integers(0,len(a),size=int(np.ceil(len(a)/4)))
                idx=np.concatenate([(v+np.arange(4))%len(a) for v in starts])[:len(a)]
                boot.append(a[idx].mean())
            ci=np.quantile(boot,[.025,.975])
            comparisons.append([rule,cost,len(a),active.mean(),hac(active,lag=4),ci[0],ci[1],(active>0).mean()])
            for year,y in active.groupby(active.index.year):yearly.append([rule,cost,year,len(y),y.mean(),hac(y,lag=4)])
    pd.DataFrame(comparisons,columns=['strategy','roundtrip_bps','weeks','mean_weekly_active','hac_t','block_ci_low','block_ci_high','active_win_rate']).to_csv(OUT/'active_comparisons.csv',index=False)
    pd.DataFrame(yearly,columns=['strategy','roundtrip_bps','year','weeks','mean_weekly_active','hac_t']).to_csv(OUT/'yearly_active.csv',index=False)
    print(s[s.roundtrip_bps.eq(20)].to_string(index=False),flush=True)


def industry_matched(data,dates,h,z):
    rows=[];records=[]
    for strategy,original in h[~h.strategy.eq('equal_all')].groupby('strategy'):
        weights=[]
        for entry,a in original.groupby('entry'):
            eligible=z[z.entry.eq(entry)];iw=a.groupby('industry').weight.sum()
            for industry,total in iw.items():
                peers=eligible[eligible.industry.eq(industry)]
                for row in peers.itertuples():weights.append([entry,row.exit,row.code,total/len(peers)])
        matched=pd.DataFrame(weights,columns=['entry','exit','code','weight'])
        ledger,_=simulate(data,dates,matched,.0005,.0015)
        endpoints=original[['entry','exit']].drop_duplicates().sort_values('entry');last=1.
        for row in endpoints.itertuples():
            nav=ledger.loc[ledger.date.eq(row.exit),'wealth'].iloc[0]
            records.append([strategy,row.entry,nav/last-1]);last=nav
    records=pd.DataFrame(records,columns=['strategy','entry','matched_return'])
    original=pd.read_csv(OUT/'weekly_returns.csv',parse_dates=['entry'])
    original=original[original.roundtrip_bps.eq(20)]
    d=records.merge(original[['strategy','entry','return']],on=['strategy','entry'],validate='one_to_one')
    d['active']=d['return']-d.matched_return
    d.to_csv(OUT/'industry_matched_periods.csv',index=False)
    d.groupby('strategy').agg(weeks=('active','count'),mean_weekly_active=('active','mean'),hac_t=('active',lambda a:hac(a,lag=4))).to_csv(OUT/'industry_matched_summary.csv')


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d=pd.read_parquet(OUT/'daily_ledger.parquet');d=d[d.roundtrip_bps.eq(20)]
    fig,axes=plt.subplots(2,1,figsize=(11,8),sharex=True,gridspec_kw={'height_ratios':[2,1]})
    labels={'equal_all':'Eligible-stock equal weight','low_turn':'Low turnover','low_vol':'Low volatility','active_reversal':'Active reversal','quiet_reversal':'Quiet reversal','ridge':'Walk-forward Ridge'}
    wide=d.pivot(index='date',columns='strategy',values='wealth')
    for name,label in labels.items():
        axes[0].plot(wide.index,wide[name],label=label,lw=1.3)
        if name!='equal_all':axes[1].plot(wide.index,wide[name]/wide.equal_all,label=label,lw=1.3)
    axes[0].set_yscale('log');axes[0].set_ylabel('Portfolio wealth (log scale)')
    axes[0].set_title('Weekly A-share pilot | Monday open to Friday close | 20 bps round trip')
    axes[0].legend(loc='upper left',fontsize=9)
    axes[1].axhline(1,color='grey',lw=.7);axes[1].set_ylabel('Wealth / equal-weight benchmark')
    for ax in axes:ax.grid(alpha=.2)
    fig.text(.08,.01,'Historical CSI300 membership; 20 stocks; max 20% per industry. Illustrative execution and costs.',fontsize=9)
    fig.tight_layout(rect=(0,.035,1,1));fig.savefig(OUT/'weekly_wealth.png',dpi=160);plt.close(fig)


def stale_sensitivity(data,dates,h):
    rows=[]
    for strategy,g in h.groupby('strategy'):
        l,_=simulate(data,dates,g,.0005,.0015,stale_haircut_days=20)
        rows.append([strategy]+metrics(l))
    pd.DataFrame(rows,columns=['strategy','cagr','annual_vol','max_drawdown','wealth']).to_csv(OUT/'stale_zero_after20_sensitivity.csv',index=False)


def engine_checks():
    dates=pd.bdate_range('2024-01-01',periods=10);c=['x']
    def frame(v):return pd.DataFrame(v,index=dates,columns=c,dtype=float)
    d={k:frame(10) for k in ['close','open','adj_close','adj_open']}
    d.update(vol=frame(100),up_limit=frame(11),down_limit=frame(9))
    h=pd.DataFrame([['x',dates[0],dates[4],1.]],columns=['code','entry','exit','weight'])
    l,t=simulate(d,dates,h,.001,.002)
    assert np.isclose(l.wealth.iloc[-1],.998/1.001)
    d['open'].iloc[0]=11;l,t=simulate(d,dates,h,0,0)
    assert l.wealth.iloc[-1]==1 and t.side.eq('skip_buy').sum()==1
    d['open'].iloc[0]=10;d['close'].iloc[4]=9;d['adj_close'].iloc[4]=9
    # A later cohort extends the simulation, allowing the blocked Friday exit to clear.
    h2=pd.concat([h,pd.DataFrame([['x',dates[5],dates[9],1.]],columns=h.columns)],ignore_index=True)
    l,t=simulate(d,dates,h2,0,0)
    assert t.side.eq('defer_sell').sum()==1 and ((t.side=='sell')&(t.reason=='late')).sum()==1
    assert ((t.side=='skip_buy')&(t.reason=='pending_previous_holding')).sum()==1
    assert np.isclose(l.wealth.iloc[-1],1.)


def main():
    OUT.mkdir(exist_ok=True);engine_checks()
    data,dates,codes=load();panel=build(data,dates);h,z=scores_and_models(panel)
    event_diagnostics(z)
    run(data,dates,h)
    industry_matched(data,dates,h,z);stale_sensitivity(data,dates,h);plot()
    audit={'data_end':str(dates.max().date()),'historical_union_codes':len(codes),
        'test_weeks':z.signal.nunique(),'test_start':str(z.entry.min().date()),'test_end':str(z.exit.max().date()),
        'test_stock_weeks':len(z),'missing_endpoint_labels':int(z.fwd_return.isna().sum()),
        'eligibility':'strictly previous monthly CSI300 snapshot; historical industry mapping; known ST-name exclusion; 100/126 observations; 20d amount >=20 million CNY',
        'engine_checks':'constant price fees, limit-up buy skipped, limit-down sale deferred, no double purchase pending stock',
        'limitations':['historical names and monthly membership are not independently timestamp audited',
            'adjusted-price units approximate reinvestment; no lot rounding or dividend-tax reconstruction',
            'open/close fills assumed away from limit, no auction order-book/slippage calibration',
            'all costs are illustrative all-in scenarios; original data ends 2026-10-21',
            '2020+ annual walk-forward reuses explored history; not a pristine independent holdout',
            'final unliquidated positions remain marked at close; see daily ledger',
            'weeks require both Monday and Friday open; intervening holidays permitted; other weeks skipped',
            'no weekend return in normal weeks; no universe expansion to all-A shares',
            'merger share conversions not reconstructed; separate extreme stale-price-zero sensitivity is not a realized-loss estimate']}
    (OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
