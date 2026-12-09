"""Monthly sector-then-stock experiment, month-start open to month-end close.

No edits to previous studies. Same sector allocations isolate stock-factor increments.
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
from research_weekly_stocks import load,simulate,metrics,engine_checks
from research_context import hac

ROOT=PROJECT_ROOT
OUT=ROOT/'research/results/research_monthly_hierarchy_results'
BASE=['vol20','turn20','ret5','ret20','vol5_expansion','vov5']
ANOMALY=['ret1','anomaly1','anomaly5','day_direction','direction_x_anomaly']
RANGE=['range_relative','direction_x_anomaly_x_range']


def features(d):
    px=d['adj_close'];r=np.log(px/px.shift(1));v5=r.rolling(5,min_periods=5).std()
    t=d['turn'];intraday=np.log(d['high']/d['low']).where(d['low'].gt(0))
    positive=lambda v:v.where(v>1e-8)
    return {'vol20':r.rolling(20,min_periods=20).std(),'turn20':t.rolling(20,min_periods=20).mean(),
        'ret5':px/px.shift(5)-1,'ret20':px/px.shift(20)-1,'ret1':px/px.shift(1)-1,
        'vol5_expansion':v5/positive(v5.shift(1).rolling(5,min_periods=5).mean()),
        'vov5':v5.rolling(5,min_periods=5).std()/positive(v5.rolling(5,min_periods=5).mean()),
        'anomaly1':t/positive(t.shift(1).rolling(20,min_periods=20).mean()),
        'anomaly5':t.rolling(5,min_periods=5).mean()/positive(t.shift(5).rolling(20,min_periods=20).mean()),
        'range_relative':intraday/positive(intraday.shift(1).rolling(5,min_periods=5).mean())}


def sector_frames(d):
    history=pd.read_parquet(ROOT/'research/results/research_industry_results/daily_industry_map.parquet')
    ret=d['adj_close'].pct_change(fill_method=None)
    long=ret.rename_axis(index='date',columns='code').stack().rename('return').reset_index()
    history=history.merge(long,on=['date','code'],how='left',validate='one_to_one')
    daily=history.groupby(['date','industry'])['return'].agg(['mean','count'])
    daily.loc[daily['count']<5,'mean']=np.nan
    sector=daily['mean'].unstack('industry').reindex(d['adj_close'].index)
    vol=np.log1p(sector).rolling(20,min_periods=20).std()
    daily.to_parquet(OUT/'sector_proxy_daily.parquet')
    return vol


def build(d,dates):
    f=features(d);sector_vol=sector_frames(d)
    membership=pd.read_parquet(ROOT/'data/membership.parquet');snaps=pd.DatetimeIndex(sorted(membership.trade_date.unique()))
    industry=pd.read_parquet(ROOT/'research/results/research_industry_results/daily_industry_map.parquet').set_index(['date','code']).industry
    names=pd.read_parquet(ROOT/'data/weekly_stocks/namechange.parquet')
    for c in ['start_date','end_date','ann_date']:names[c]=pd.to_datetime(names[c],errors='coerce')
    names=names[names.name.fillna('').str.contains('ST|退',case=False)]
    history=d['adj_close'].notna().rolling(126,min_periods=126).sum()
    amount=d['amount'].rolling(20,min_periods=20).mean()
    months=pd.Series(dates,index=dates).groupby(dates.to_period('M')).agg(['first','last'])
    rows=[];calendar=[]
    for month,period in months.iterrows():
        # Presence of the following month verifies this is a complete holding month.
        if month==dates[-1].to_period('M'):continue
        entry,exit=period['first'],period['last'];i=dates.get_loc(entry)
        if i<1 or dates.get_loc(exit)-i<4:continue
        signal=dates[i-1];k=snaps.searchsorted(signal,side='left')-1
        if k<0:continue
        codes=membership[membership.trade_date.eq(snaps[k])].code
        g=pd.DataFrame({'code':codes.to_numpy(),'signal':signal,'entry':entry,'exit':exit,'day5':dates[i+4]})
        for name,frame in f.items():g[name]=frame.loc[signal,codes].to_numpy()
        g['industry']=industry.reindex(pd.MultiIndex.from_arrays([[signal]*len(g),g.code])).to_numpy()
        g['history']=history.loc[signal,codes].to_numpy();g['amount20']=amount.loc[signal,codes].to_numpy()
        bad=names[(names.start_date<=signal)&(names.end_date.isna()|(names.end_date>=signal))&
                  (names.ann_date.isna()|(names.ann_date<=signal))].ts_code
        g=g[~g.code.isin(bad)&g.history.ge(100)&g.amount20.ge(20000)].copy()
        g=g.replace([np.inf,-np.inf],np.nan).dropna(subset=list(f)+['industry'])
        g['sector_vol20']=g.industry.map(sector_vol.loc[signal])
        g=g[g.groupby('industry').code.transform('size').ge(5)].dropna(subset=['sector_vol20']).copy()
        if g.industry.nunique()<8:continue
        codes=g.code
        g['forward_month']=(d['adj_close'].loc[exit,codes]/d['adj_open'].loc[entry,codes]-1).to_numpy()
        g['forward_first5']=(d['adj_close'].loc[dates[i+4],codes]/d['adj_open'].loc[entry,codes]-1).to_numpy()
        g['forward_rest']=(d['adj_close'].loc[exit,codes]/d['adj_close'].loc[dates[i+4],codes]-1).to_numpy()
        good=g[['forward_month','forward_first5','forward_rest']].notna().all(axis=1)
        np.testing.assert_allclose((1+g.loc[good,'forward_first5'])*(1+g.loc[good,'forward_rest'])-1,g.loc[good,'forward_month'],atol=1e-12)
        g['target']=g.forward_month-g.groupby('industry').forward_month.transform('mean')
        rows.append(g);calendar.append([signal,entry,exit,snaps[k],len(g),g.industry.nunique()])
    z=pd.concat(rows,ignore_index=True)
    z.to_parquet(OUT/'feature_panel.parquet',index=False)
    pd.DataFrame(calendar,columns=['signal','entry','exit','membership_snapshot','stocks','industries']).to_csv(OUT/'calendar.csv',index=False)
    j=len(dates)//2;prefix=features({k:v.iloc[:j+1] for k,v in d.items()})
    for col in f:np.testing.assert_allclose(prefix[col].iloc[-1],f[col].iloc[j],equal_nan=True)
    return z


def predict_and_select(z):
    ranks=z.groupby(['signal','industry'])[BASE+['ret1','anomaly1','anomaly5','range_relative']].rank(pct=True)-.5
    ranks['day_direction']=np.sign(z.ret1)
    ranks['direction_x_anomaly']=ranks.day_direction*(ranks.anomaly1+.5)
    ranks['direction_x_anomaly_x_range']=ranks.day_direction*(ranks.anomaly1+.5)*(ranks.range_relative+.5)
    z=z.copy();models={'base_ridge':BASE,'anomaly_ridge':BASE+ANOMALY,'full_ridge':BASE+ANOMALY+RANGE}
    audit=[];coefficients=[]
    for name in models:z[name]=np.nan
    for year in range(2020,int(z.entry.dt.year.max())+1):
        test=z[z.entry.dt.year.eq(year)]
        if test.empty:continue
        cutoff=test.signal.min();train=z[z.exit.lt(cutoff)&z.target.notna()]
        if train.signal.nunique()<36:continue
        # Equal month / industry importance in estimation, despite uneven industry stock counts.
        weights=1/(train.groupby('signal').industry.transform('nunique')*train.groupby(['signal','industry']).code.transform('size'))
        weights/=weights.mean()
        for name,cols in models.items():
            m=Ridge(alpha=100).fit(ranks.loc[train.index,cols],train.target,sample_weight=weights)
            z.loc[test.index,name]=m.predict(ranks.loc[test.index,cols])
            coefficients.extend([[year,name,c,v] for c,v in zip(cols,m.coef_)])
            if year==2020:
                unknown=z.target.copy();unknown.loc[z.exit.ge(cutoff)]=np.nan
                check=Ridge(alpha=100).fit(ranks.loc[train.index,cols],unknown.loc[train.index],sample_weight=weights)
                np.testing.assert_allclose(m.predict(ranks.loc[test.index,cols]),check.predict(ranks.loc[test.index,cols]))
        audit.append([year,cutoff,train.exit.max(),train.signal.nunique(),len(train),len(test)])
        assert train.exit.max()<cutoff
    pd.DataFrame(audit,columns=['year','cutoff','last_training_exit','training_months','training_rows','test_rows']).to_csv(OUT/'training_audit.csv',index=False)
    pd.DataFrame(coefficients,columns=['year','model','feature','coefficient']).to_csv(OUT/'coefficients.csv',index=False)
    z['low_turn']=-ranks.turn20
    z['continuation']=ranks.day_direction*((ranks.anomaly1+.5)+(ranks.range_relative+.5))/2
    z['reversal']=-z.continuation
    z=z[z.entry.dt.year.ge(2020)&z.full_ridge.notna()].copy()
    plans=[];sectors=[]
    for signal,g in z.groupby('signal',sort=True):
        sector=g[['industry','sector_vol20']].drop_duplicates().sort_values(['sector_vol20','industry'])
        selected=sector.industry.iloc[:5].tolist()
        for row in sector.itertuples():sectors.append([signal,row.industry,row.sector_vol20,row.industry in selected])
        def add(name,stocks,weight):
            for row in stocks.itertuples():plans.append([name,signal,row.entry,row.exit,row.code,row.industry,weight])
        add('all_stock_equal',g,1/len(g))
        for ind,b in g.groupby('industry'):add('all_industry_equal',b,1/g.industry.nunique()/len(b))
        for ind in selected:
            b=g[g.industry.eq(ind)]
            add('selected_industry_all',b,.2/len(b))
            for rule in ['low_turn','continuation','reversal']+list(models):
                picked=b.sort_values([rule,'code'],ascending=[False,True]).iloc[:4]
                assert len(picked)==4
                add('selected_'+rule,picked,.05)
    h=pd.DataFrame(plans,columns=['strategy','signal','entry','exit','code','industry','weight'])
    h.to_parquet(OUT/'planned_holdings.parquet',index=False)
    z.to_parquet(OUT/'scored_panel.parquet',index=False)
    pd.DataFrame(sectors,columns=['signal','industry','sector_vol20','selected']).to_csv(OUT/'sector_choices.csv',index=False)
    for name,g in h.groupby('strategy'):
        assert np.allclose(g.groupby('entry').weight.sum(),1.)
        if name.startswith('selected_'):
            assert np.allclose(g.groupby(['entry','industry']).weight.sum(),.2)
            if name!='selected_industry_all':assert g.groupby('entry').size().eq(20).all()
    return z,h


def diagnostics(z):
    rows=[]
    for signal,g in z.groupby('signal'):
        for target in ['forward_first5','forward_rest','forward_month']:
            for factor in ['anomaly1','anomaly5','ret1','range_relative','vol5_expansion','vov5']:
                good=g[[factor,target,'industry']].dropna()
                x=good.groupby('industry')[factor].rank(pct=True)
                y=good.groupby('industry')[target].rank(pct=True)
                x=x-x.groupby(good.industry).transform('mean')
                y=y-y.groupby(good.industry).transform('mean')
                rows.append([signal,factor,target,len(good),x.corr(y)])
    a=pd.DataFrame(rows,columns=['signal','factor','target','n','industry_rank_ic'])
    a.to_csv(OUT/'factor_ic.csv',index=False)
    a.groupby(['factor','target']).agg(months=('industry_rank_ic','size'),mean_ic=('industry_rank_ic','mean'),hac_t=('industry_rank_ic',lambda x:hac(x,lag=3))).to_csv(OUT/'factor_summary.csv')


def evaluate(d,dates,h):
    rows=[];cohorts=[];ledgers=[];execution=[]
    for buy,sell in [(0,0),(5,15),(10,20)]:
        for strategy,g in h.groupby('strategy',sort=False):
            l,t=simulate(d,dates,g,buy/1e4,sell/1e4)
            rows.append([strategy,buy+sell]+metrics(l))
            l['strategy']=strategy;l['roundtrip_bps']=buy+sell;ledgers.append(l)
            previous=1.
            for period in g[['entry','exit']].drop_duplicates().sort_values('entry').itertuples():
                nav=l.loc[l.date.eq(period.exit),'wealth'].iloc[0]
                cohorts.append([strategy,buy+sell,period.entry,period.exit,nav/previous-1]);previous=nav
            if buy==5:
                t.to_parquet(OUT/f'trades_{strategy}.parquet',index=False)
                for (side,reason),v in t.groupby(['side','reason']):execution.append([strategy,side,reason,len(v)])
    s=pd.DataFrame(rows,columns=['strategy','roundtrip_bps','cagr','annual_vol','max_drawdown','wealth']);s.to_csv(OUT/'summary.csv',index=False)
    c=pd.DataFrame(cohorts,columns=['strategy','roundtrip_bps','entry','exit','return']);c.to_csv(OUT/'monthly_returns.csv',index=False)
    daily=pd.concat(ledgers,ignore_index=True);daily.to_parquet(OUT/'daily_ledger.parquet',index=False)
    pd.DataFrame(execution,columns=['strategy','side','reason','events']).to_csv(OUT/'execution_audit.csv',index=False)
    pairs=[('selected_industry_all','all_industry_equal')]
    pairs += [(name,'selected_industry_all') for name in h.strategy.unique() if name.startswith('selected_') and name!='selected_industry_all']
    pairs += [('selected_anomaly_ridge','selected_base_ridge'),('selected_full_ridge','selected_anomaly_ridge'),('selected_full_ridge','selected_base_ridge')]
    comparisons=[];yearly=[]
    for cost,g in c.groupby('roundtrip_bps'):
        wide=g.pivot(index='entry',columns='strategy',values='return')
        for strategy,benchmark in pairs:
            diff=wide[strategy]-wide[benchmark];v=diff.to_numpy();rng=np.random.default_rng(42);boot=[]
            for _ in range(2000):
                starts=rng.integers(0,len(v),int(np.ceil(len(v)/6)))
                idx=((starts[:,None]+np.arange(6))%len(v)).ravel()[:len(v)];boot.append(v[idx].mean())
            lo,hi=np.quantile(boot,[.025,.975])
            comparisons.append([strategy,benchmark,cost,len(v),diff.mean(),hac(diff,lag=3),lo,hi])
            for year,a in diff.groupby(diff.index.year):yearly.append([strategy,benchmark,cost,year,len(a),a.mean()])
    pd.DataFrame(comparisons,columns=['strategy','benchmark','roundtrip_bps','months','mean_monthly_active','hac_t','ci_low','ci_high']).to_csv(OUT/'paired_comparisons.csv',index=False)
    pd.DataFrame(yearly,columns=['strategy','benchmark','roundtrip_bps','year','months','mean_monthly_active']).to_csv(OUT/'yearly_comparisons.csv',index=False)
    for key,g in daily.groupby(['strategy','roundtrip_bps']):
        a=c[c.strategy.eq(key[0])&c.roundtrip_bps.eq(key[1])]
        assert np.isclose((1+a['return']).prod(),g.wealth.iloc[-1])
        np.testing.assert_allclose((1+g['return']).cumprod(),g.wealth)
    daily[daily.roundtrip_bps.eq(20)].groupby('strategy').tail(1).to_csv(OUT/'terminal_position_audit.csv',index=False)
    stress=[]
    for strategy,g in h.groupby('strategy'):
        l,_=simulate(d,dates,g,.0005,.0015,stale_haircut_days=20)
        stress.append([strategy]+metrics(l))
    pd.DataFrame(stress,columns=['strategy','cagr','annual_vol','max_drawdown','wealth']).to_csv(OUT/'stale_zero_after20.csv',index=False)
    print(s[s.roundtrip_bps.eq(20)].to_string(index=False),flush=True)


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    if 'Microsoft YaHei' in {f.name for f in font_manager.fontManager.ttflist}:plt.rcParams['font.family']='Microsoft YaHei'
    plt.rcParams['axes.unicode_minus']=False
    a=pd.read_parquet(OUT/'daily_ledger.parquet');a=a[a.roundtrip_bps.eq(20)]
    labels={'all_industry_equal':'所有行业等权','selected_industry_all':'先选低波行业，行业内全持有',
            'selected_low_turn':'同样行业＋低换手选股','selected_base_ridge':'同样行业＋基础模型',
            'selected_full_ridge':'同样行业＋异常换手与相对波动模型'}
    fig,ax=plt.subplots(figsize=(11,5.5))
    for name,label in labels.items():
        g=a[a.strategy.eq(name)];ax.plot(g.date,g.wealth,label=label,lw=1.3)
    ax.axhline(1,color='grey',lw=.6);ax.set_ylabel('组合净值');ax.set_title('月频：先选行业，再选个股｜每轮20基点费用情景')
    ax.legend(loc='upper left',fontsize=9);ax.grid(alpha=.2)
    fig.text(.08,.02,'历史沪深300；月末信号、下月首日开盘买、月末收盘卖。行业代理及成交、企业行为存在研究限制。',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,1));fig.savefig(OUT/'monthly_hierarchy.png',dpi=160);plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True);engine_checks();d,dates,codes=load();z=build(d,dates)
    z,h=predict_and_select(z);diagnostics(z);evaluate(d,dates,h);plot()
    audit={'data_end':str(dates.max().date()),'test_start':str(z.entry.min().date()),'test_end':str(z.exit.max().date()),
           'months':z.entry.nunique(),'stock_months':len(z),'missing_future_labels_retained':int(z.forward_month.isna().sum()),
           'sector_rule':'Five lowest trailing20 daily-return volatility sectors, using point-in-time CSI300 members; at least5 current stocks and20 daily proxy observations',
           'stock_rule':'Four stocks per selected sector; within-sector ranks, three annual expanding Ridge models and fixed directional rules',
           'execution':'Previous month last trading-day signal; next month first trading-day open buy; last trading-day close sell, pending exits carried',
           'checks':['Future-prefix feature invariance','Erasing unknown future labels leaves first-year predictions unchanged','All training exits strictly before signal',
                     'Industry target20%, 20 selected stocks, unit total weights','First5/rest-of-month return decomposition','Daily and monthly compounded wealth reconciliation','Inherited execution unit checks'],
           'limitations':['Sector series are research proxies from historical CSI300 stocks, not full sector indices or tradable ETFs',
                          'Industry low-volatility is a research starting rule, not a proven optimal sector forecaster',
                          'Reused explored history, not a pristine holdout; multiple testing not corrected',
                          'Monthly constituent snapshots and historical industry/ST publication timing not independently audited',
                          'Stock execution, stale quotes, merger conversions, dividend tax and lot-size limitations remain',
                          'Costs are illustrative all-in scenarios, not historical taxes and brokerage reconstruction',
                          'Current-day log(high/low) is a daily volatility proxy; ratio to previous5 days is not volatility-of-volatility']}
    (OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
