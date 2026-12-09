"""Abnormal turnover and Monday / Tuesday-Friday decomposition.

Monday observations enter Tuesday strategies only. Original weekly study stays intact.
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
OUT=ROOT/'research/results/research_monday_turnover_results'
BASE=['vol20','turn20','ret5','peer_ret5']
FRIDAY=['fri_anomaly1','abnormal_turn','fri_industry_anomaly']
MONDAY=['mon_anomaly','mon_peer_return','weekend_gap','mon_close_position','mon_scaled_range']


def anomaly_frames(d):
    t=d['turn'];prior=t.shift(1).rolling(20,min_periods=20).mean()
    return t/prior.where(prior.gt(1e-8))


def build(d,dates):
    p=pd.read_parquet(ROOT/'research/results/research_weekly_stock_results/feature_panel.parquet')
    ratio=anomaly_frames(d);allrows=[]
    for monday,g0 in p.groupby('entry',sort=True):
        tuesday=monday+pd.Timedelta(days=1)
        if tuesday not in dates:continue
        g=g0.copy();g['monday']=monday;g['tuesday']=tuesday
        codes=g.code;friday=g.exit.iloc[0];signal=g.signal.iloc[0]
        def values(field,date):return d[field].loc[date,codes].to_numpy()
        g['fri_anomaly1']=ratio.loc[signal,codes].to_numpy()
        g['fri_industry_anomaly']=g.fri_anomaly1/g.groupby('industry').fri_anomaly1.transform('median').where(lambda s:s>1e-8)
        # Monday baseline ends on the preceding market day, never includes Monday's turnover.
        g['mon_anomaly']=ratio.loc[monday,codes].to_numpy()
        g['mon_return']=values('adj_close',monday)/values('adj_open',monday)-1
        g['mon_peer_return']=g.mon_return-g.groupby('industry').mon_return.transform('median')
        spread=values('high',monday)-values('low',monday)
        g['mon_close_position']=np.where(spread>.005,(values('close',monday)-values('low',monday))/np.maximum(spread,.005),.5)
        g['mon_scaled_range']=spread/values('open',monday)/g.vol20
        g['mon_tue_gap']=values('adj_open',tuesday)/values('adj_close',monday)-1
        g['tue_fri_return']=values('adj_close',friday)/values('adj_open',tuesday)-1
        g['monclose_fri_return']=values('adj_close',friday)/values('adj_close',monday)-1
        complete=g[['fwd_return','mon_return','mon_tue_gap','tue_fri_return']].notna().all(axis=1)
        np.testing.assert_allclose((1+g.loc[complete,'mon_return'])*(1+g.loc[complete,'mon_tue_gap'])*(1+g.loc[complete,'tue_fri_return'])-1,g.loc[complete,'fwd_return'],atol=1e-12)
        allrows.append(g)
    a=pd.concat(allrows,ignore_index=True).replace([np.inf,-np.inf],np.nan)
    a.to_parquet(OUT/'decomposition_panel.parquet',index=False)
    # Known Monday ST changes are also excluded before the Tuesday trade.
    names=pd.read_parquet(ROOT/'data/weekly_stocks/namechange.parquet')
    for c in ['start_date','end_date','ann_date']:names[c]=pd.to_datetime(names[c],errors='coerce')
    names=names[names.name.fillna('').str.contains('ST|退',case=False)]
    keep=pd.Series(True,index=a.index)
    for monday,g in a.groupby('monday'):
        bad=names[(names.start_date<=monday)&(names.end_date.isna()|(names.end_date>=monday))&
                  (names.ann_date.isna()|(names.ann_date<=monday))].ts_code
        keep.loc[g.index]=~g.code.isin(bad)
    z=a[keep].dropna(subset=BASE+FRIDAY+MONDAY+['mon_return']).copy()
    # Future endpoints are NOT eligibility requirements; labels may remain missing.
    z=z[z.groupby('monday').code.transform('size').ge(100)].copy()
    z['target']=z.tue_fri_return-z.groupby('monday').tue_fri_return.transform('mean')
    z['decision']=z.monday;z['entry']=z.tuesday
    z.to_parquet(OUT/'tuesday_panel.parquet',index=False)
    j=len(dates)//2;prefix=anomaly_frames({k:v.iloc[:j+1] for k,v in d.items()})
    np.testing.assert_allclose(prefix.iloc[-1],ratio.iloc[j],equal_nan=True)
    return a,z


def diagnostics(a):
    a=a[a.monday.dt.year.ge(2020)].copy();ics=[];events=[]
    targets=['mon_return','mon_tue_gap','tue_fri_return']
    for monday,g in a.groupby('monday'):
        for feature in ['fri_anomaly1','abnormal_turn','mon_anomaly','mon_return','mon_peer_return']:
            for target in targets:
                if feature in ['mon_return','mon_peer_return'] and target=='mon_return':continue
                v=g[[feature,target]].dropna()
                ics.append([monday,feature,target,len(v),v[feature].corr(v[target],method='spearman')])
        # Fixed economically interpretable bins; no threshold search.
        state=np.where(g.mon_anomaly>=1.5,'high',np.where(g.mon_anomaly<=.8,'low','normal'))
        direction=np.where(g.mon_return>0,'up',np.where(g.mon_return<0,'down','flat'))
        g=g.assign(event=pd.Series(direction,index=g.index)+'_'+pd.Series(state,index=g.index))
        for event,b in g.groupby('event'):
            if len(b)<10:continue
            for target in ['mon_tue_gap','tue_fri_return']:
                y=b[target].dropna()
                if len(y)<10:continue
                # Sector demeaned within the same observed Monday cohort.
                ind=g.groupby('industry')[target].mean()
                residual=b[target]-b.industry.map(ind)
                events.append([monday,event,target,len(y),y.mean()-g[target].mean(),residual.mean()])
    ic=pd.DataFrame(ics,columns=['monday','feature','target','n','ic'])
    ic.to_csv(OUT/'factor_ic.csv',index=False)
    ic.groupby(['feature','target']).agg(weeks=('ic','count'),mean_ic=('ic','mean'),hac_t=('ic',lambda x:hac(x,lag=4))).to_csv(OUT/'factor_summary.csv')
    ev=pd.DataFrame(events,columns=['monday','event','target','n','excess','industry_demeaned'])
    ev.to_csv(OUT/'event_periods.csv',index=False)
    ev.groupby(['event','target']).agg(weeks=('excess','count'),mean_excess=('excess','mean'),hac_t=('excess',lambda x:hac(x,lag=4)),industry_demeaned=('industry_demeaned','mean'),industry_hac_t=('industry_demeaned',lambda x:hac(x,lag=4))).to_csv(OUT/'event_summary.csv')


def models_and_holdings(z):
    ranks=z.groupby('monday')[BASE+FRIDAY+MONDAY].rank(pct=True)-.5
    ranks['mon_return_x_anomaly']=ranks.mon_peer_return*(ranks.mon_anomaly+.5)
    ranks['mon_position_x_anomaly']=ranks.mon_close_position*(ranks.mon_anomaly+.5)
    x=ranks
    sets={'base_ridge':BASE,'friday_anomaly_ridge':BASE+FRIDAY,
          'monday_context_ridge':BASE+FRIDAY+MONDAY+['mon_return_x_anomaly','mon_position_x_anomaly']}
    z=z.copy();audits=[];coefs=[]
    for name in sets:z[name]=np.nan
    for year in range(2020,int(z.entry.dt.year.max())+1):
        test=z[z.entry.dt.year.eq(year)]
        if test.empty:continue
        cutoff=test.decision.min();train=z[z.exit.lt(cutoff)&z.target.notna()]
        if train.monday.nunique()<100:continue
        weights=1/train.groupby('monday').code.transform('size');weights/=weights.mean()
        for name,cols in sets.items():
            model=Ridge(alpha=100).fit(x.loc[train.index,cols],train.target,sample_weight=weights)
            prediction=model.predict(x.loc[test.index,cols]);z.loc[test.index,name]=prediction
            coefs.extend([[year,name,c,v] for c,v in zip(cols,model.coef_)])
            if year==2020:
                # Erasing every label not known at training cutoff leaves predictions unchanged.
                redacted=z.target.copy();redacted.loc[z.exit.ge(cutoff)]=np.nan
                check=Ridge(alpha=100).fit(x.loc[train.index,cols],redacted.loc[train.index],sample_weight=weights)
                np.testing.assert_allclose(prediction,check.predict(x.loc[test.index,cols]))
        audits.append([year,cutoff,train.exit.max(),train.monday.nunique(),len(train),len(test)])
        assert train.exit.max()<cutoff
    pd.DataFrame(audits,columns=['year','cutoff','last_training_exit','training_weeks','training_rows','test_rows']).to_csv(OUT/'training_audit.csv',index=False)
    pd.DataFrame(coefs,columns=['year','model','feature','coefficient']).to_csv(OUT/'coefficients.csv',index=False)
    z['low_turn']=-ranks.turn20;z['high_mon_anomaly']=ranks.mon_anomaly
    z['mon_anomaly_reversal']=-ranks.mon_return_x_anomaly
    z=z[z.entry.dt.year.ge(2020)&z.monday_context_ridge.notna()].copy()
    rows=[]
    for monday,g in z.groupby('monday'):
        for rule in ['equal_all','low_turn','high_mon_anomaly','mon_anomaly_reversal']+list(sets):
            if rule=='equal_all':picked=g
            else:
                selected=[];counts={}
                for idx,row in g.sort_values([rule,'code'],ascending=[False,True]).iterrows():
                    if counts.get(row.industry,0)>=4:continue
                    selected.append(idx);counts[row.industry]=counts.get(row.industry,0)+1
                    if len(selected)==20:break
                picked=g.loc[selected];assert len(picked)==20
            for row in picked.itertuples():rows.append([rule,monday,row.entry,row.exit,row.code,row.industry,1/len(picked)])
    h=pd.DataFrame(rows,columns=['strategy','decision','entry','exit','code','industry','weight'])
    z.to_parquet(OUT/'scored_panel.parquet',index=False);h.to_parquet(OUT/'holdings.parquet',index=False)
    return z,h


def evaluate(d,dates,h):
    rows=[];weeks=[];ledgers=[];execution=[]
    for buy,sell in [(0,0),(5,15),(10,20)]:
        for strategy,g in h.groupby('strategy',sort=False):
            l,t=simulate(d,dates,g,buy/1e4,sell/1e4)
            rows.append([strategy,buy+sell]+metrics(l))
            l['strategy']=strategy;l['roundtrip_bps']=buy+sell;ledgers.append(l)
            previous=1.
            for period in g[['entry','exit']].drop_duplicates().sort_values('entry').itertuples():
                nav=l.loc[l.date.eq(period.exit),'wealth'].iloc[0]
                weeks.append([strategy,buy+sell,period.entry,period.exit,nav/previous-1]);previous=nav
            if buy==5:
                t.to_parquet(OUT/f'trades_{strategy}.parquet',index=False)
                for (side,reason),v in t.groupby(['side','reason']):execution.append([strategy,side,reason,len(v)])
    s=pd.DataFrame(rows,columns=['strategy','roundtrip_bps','cagr','annual_vol','max_drawdown','wealth']);s.to_csv(OUT/'summary.csv',index=False)
    w=pd.DataFrame(weeks,columns=['strategy','roundtrip_bps','entry','exit','return']);w.to_csv(OUT/'weekly_returns.csv',index=False)
    daily=pd.concat(ledgers,ignore_index=True);daily.to_parquet(OUT/'daily_ledger.parquet',index=False)
    pd.DataFrame(execution,columns=['strategy','side','reason','events']).to_csv(OUT/'execution_audit.csv',index=False)
    paired=[];yearly=[]
    for cost,g in w.groupby('roundtrip_bps'):
        wide=g.pivot(index='entry',columns='strategy',values='return')
        pairs=[(rule,'equal_all') for rule in wide if rule!='equal_all']
        pairs += [('friday_anomaly_ridge','base_ridge'),('monday_context_ridge','friday_anomaly_ridge'),('monday_context_ridge','base_ridge')]
        for rule,base in pairs:
            diff=wide[rule]-wide[base];rng=np.random.default_rng(42);v=diff.to_numpy();boot=[]
            for _ in range(2000):
                starts=rng.integers(0,len(v),int(np.ceil(len(v)/4)))
                idx=((starts[:,None]+np.arange(4))%len(v)).ravel()[:len(v)];boot.append(v[idx].mean())
            low,high=np.quantile(boot,[.025,.975])
            paired.append([rule,base,cost,len(v),diff.mean(),hac(diff,lag=4),low,high])
            for year,a in diff.groupby(diff.index.year):yearly.append([rule,base,cost,year,len(a),a.mean(),hac(a,lag=4)])
    pd.DataFrame(paired,columns=['strategy','benchmark','roundtrip_bps','weeks','mean_weekly_active','hac_t','ci_low','ci_high']).to_csv(OUT/'paired_comparisons.csv',index=False)
    pd.DataFrame(yearly,columns=['strategy','benchmark','roundtrip_bps','year','weeks','mean_weekly_active','hac_t']).to_csv(OUT/'yearly_comparisons.csv',index=False)
    for key,g in daily.groupby(['strategy','roundtrip_bps']):
        v=w[w.strategy.eq(key[0])&w.roundtrip_bps.eq(key[1])]
        assert np.isclose((1+v['return']).prod(),g.wealth.iloc[-1])
        np.testing.assert_allclose((1+g['return']).cumprod(),g.wealth)
    last=daily[daily.roundtrip_bps.eq(20)].groupby('strategy').tail(1)
    last.to_csv(OUT/'terminal_position_audit.csv',index=False)
    print(s[s.roundtrip_bps.eq(20)].to_string(index=False),flush=True)


def matched(d,dates,z,h):
    observed=pd.read_csv(OUT/'weekly_returns.csv',parse_dates=['entry']);observed=observed[observed.roundtrip_bps.eq(20)]
    results=[]
    for strategy,g in h[~h.strategy.eq('equal_all')].groupby('strategy'):
        rows=[]
        for entry,chosen in g.groupby('entry'):
            eligible=z[z.entry.eq(entry)]
            for ind,weight in chosen.groupby('industry').weight.sum().items():
                peers=eligible[eligible.industry.eq(ind)]
                for r in peers.itertuples():rows.append([entry,r.exit,r.code,weight/len(peers)])
        plans=pd.DataFrame(rows,columns=['entry','exit','code','weight']);l,_=simulate(d,dates,plans,.0005,.0015)
        last=1.
        for r in plans[['entry','exit']].drop_duplicates().sort_values('entry').itertuples():
            nav=l.loc[l.date.eq(r.exit),'wealth'].iloc[0];ret=nav/last-1;last=nav
            own=observed[observed.strategy.eq(strategy)&observed.entry.eq(r.entry)]['return'].iloc[0]
            results.append([strategy,r.entry,own-ret])
    a=pd.DataFrame(results,columns=['strategy','entry','active']);a.to_csv(OUT/'industry_matched_periods.csv',index=False)
    a.groupby('strategy').agg(weeks=('active','size'),mean_weekly_active=('active','mean'),hac_t=('active',lambda a:hac(a,lag=4))).to_csv(OUT/'industry_matched_summary.csv')


def main():
    OUT.mkdir(exist_ok=True);engine_checks();d,dates,codes=load()
    a,z=build(d,dates);diagnostics(a);z,h=models_and_holdings(z)
    evaluate(d,dates,h);matched(d,dates,z,h)
    audit={'test_start':str(z.entry.min().date()),'test_end':str(z.exit.max().date()),'weeks':z.entry.nunique(),
        'stock_weeks':len(z),'missing_future_labels_retained':int(z.tue_fri_return.isna().sum()),
        'decision':'Monday close, after daily turnover publication; orders Tuesday open',
        'features':'same pool for all three annual Ridge variants; missing future prices do not filter holdings',
        'checks':['return decomposition multiplies correctly','anomaly prefix invariance','training exit strictly before Monday decision',
                  'redacting unknown future labels preserves first-year predictions','daily and cohort wealth reconciliation','inherited execution checks'],
        'limitations':['Historical CSI300, not all-A or a direct observation of main-player intent',
                       'Shared previously explored history, multiple tests not corrected; no pristine holdout',
                       'Historical industry/monthly membership and ST dates not independently publication-audited',
                       'Same execution, stale-value, corporate-action, costs, dividend and lot-size limitations as weekly pilot',
                       'Monday context is only usable from Tuesday; Monday-close entry would be look-ahead at exact close']}
    (OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
