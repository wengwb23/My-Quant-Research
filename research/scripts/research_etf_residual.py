"""Monthly market/size-adjusted ETF diagnostics. Synthetic residuals are not cash profits."""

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
import json,re
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from research_context import hac

ROOT=PROJECT_ROOT
DATA=ROOT/'data/etf_expanded_20261103'
OUT=ROOT/'research/results/research_etf_residual_results'
BASE=['vol20','turn20','resid_ret5','resid_ret20','beta_market','beta_size']
ACT=['anomaly','price_x_activity']
VOV=['vov','activity_x_vov']


def frames(px,turn):
    r=np.log(px/px.shift(1));v5=r.rolling(5,min_periods=5).std()
    return {'vol20':r.rolling(20,min_periods=20).std(),
            'vov':v5.rolling(20,min_periods=20).std()/v5.rolling(20,min_periods=20).mean().where(lambda x:x>1e-8),
            'turn20':turn.rolling(20,min_periods=20).mean(),
            'anomaly':turn.rolling(5,min_periods=5).mean()/turn.shift(5).rolling(20,min_periods=20).mean().where(lambda x:x>1e-8)}


def build():
    p=pd.read_parquet(DATA/'research_ready.parquet');m=pd.read_parquet(DATA/'selected_metadata.parquet')
    foreign=r'港|海外|纳斯达克|纳指|标普|日经|美国|日本|法国|德国|印度|越南|全球|欧洲|新加坡|亚太|原油|豆粕|商品|期货|上海金'
    text=m.name.fillna('')+' '+m.benchmark.fillna('')
    mask=m.fund_type.eq('股票型')&~text.str.contains(foreign,regex=True)
    m=m.assign(domestic_equity_eligible=mask)
    m.to_csv(OUT/'universe_screen.csv',index=False,encoding='utf-8-sig')
    meta=m[mask].set_index('ts_code')
    dates=pd.DatetimeIndex(sorted(p.date.unique()))
    px=p.pivot(index='date',columns='ts_code',values='adj_close').reindex(dates)
    ret=px.pct_change(fill_method=None)
    assert {'510300.SH','510500.SH'}.issubset(px.columns)
    factors=pd.DataFrame({'market':ret['510300.SH'],'size':ret['510500.SH']-ret['510300.SH']})
    turn=p.pivot(index='date',columns='ts_code',values='turnover_quality_proxy_pct').reindex_like(px)
    amount=p.pivot(index='date',columns='ts_code',values='amount').reindex_like(px).rolling(20,min_periods=20).mean()
    history=px.notna().rolling(252,min_periods=252).sum();f=frames(px,turn)
    monthdays=pd.Series(dates,index=dates).groupby(dates.to_period('M')).agg(['first','last'])
    rows=[];audit=[]
    for month,period in monthdays.iterrows():
        if month<pd.Period('2014-01') or month+1 not in monthdays.index:continue
        signal=period['last'];entry=monthdays.loc[month+1,'first']
        if month+2 not in monthdays.index:continue
        exit=monthdays.loc[month+2,'first'];i=dates.get_loc(signal)
        current=[]
        for code in meta.index:
            if not px.loc[signal,code]>0 or not history.loc[signal,code]>=240 or not amount.loc[signal,code]>=5000:continue
            values={name:frame.at[signal,code] for name,frame in f.items()}
            if not all(np.isfinite(v) for v in values.values()):continue
            sample=factors.iloc[max(0,i-251):i+1].copy();sample['y']=ret[code].reindex(sample.index)
            sample=sample.dropna()
            short=sample[sample.index>=dates[max(0,i-59)]]
            if len(sample)<200 or len(short)<50:continue
            fit=lambda a:np.linalg.lstsq(np.column_stack([np.ones(len(a)),a[['market','size']]]),a.y,rcond=None)[0][1:]
            beta=.5*fit(sample)+.5*fit(short)
            b={**values,'signal':signal,'entry':entry,'exit':exit,'code':code,'category':meta.at[code,'category_proxy'],
               'benchmark':str(meta.at[code,'benchmark']),
               'amount20':amount.at[signal,code],'beta_market':beta[0],'beta_size':beta[1]}
            # Keep index numbers in deduplication key: CSI300 is not CSI500.
            b['benchmark']=re.sub(r'[\s×*%]|收益率|收益','',str(meta.at[code,'benchmark']))
            for n in [5,20]:
                start=dates[i-n];r_i=px.at[signal,code]/px.at[start,code]-1
                r_m=px.at[signal,'510300.SH']/px.at[start,'510300.SH']-1
                r_s=px.at[signal,'510500.SH']/px.at[start,'510500.SH']-1-r_m
                b[f'resid_ret{n}']=r_i-beta[0]*r_m-beta[1]*r_s
            raw=px.at[exit,code]/px.at[entry,code]-1
            market=px.at[exit,'510300.SH']/px.at[entry,'510300.SH']-1
            size=px.at[exit,'510500.SH']/px.at[entry,'510500.SH']-1-market
            b['forward_return']=raw;b['forward_residual']=raw-beta[0]*market-beta[1]*size
            future=factors.loc[entry:exit].iloc[1:].copy();future['y']=ret[code].reindex(future.index)
            # Risk labels require complete daily quotes and both observed endpoints.
            if future.notna().all().all() and np.isfinite(future.to_numpy()).all() and np.isfinite(raw) and len(future)>=10:
                error=future.y-future[['market','size']].to_numpy()@beta
                b['forward_residual_vol']=error.std()*np.sqrt(252)
                b['forward_beta_change']=abs(fit(future)[0]-beta[0])
            else:b['forward_residual_vol']=np.nan;b['forward_beta_change']=np.nan
            current.append(b)
        if not current:continue
        g=pd.DataFrame(current).replace([np.inf,-np.inf],np.nan).dropna(subset=BASE+['anomaly','vov'])
        # Deduplicate only known benchmark strings using trailing liquidity; never future AUM or performance.
        before=len(g);g=g.sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('benchmark')
        if len(g)<10:continue
        rows.append(g);audit.append([signal,len(g),before,int(g.forward_residual.isna().sum())])
    z=pd.concat(rows,ignore_index=True)
    z.to_parquet(OUT/'feature_panel.parquet',index=False)
    pd.DataFrame(audit,columns=['signal','eligible_after_dedup','before_dedup','missing_return_labels']).to_csv(OUT/'monthly_coverage.csv',index=False)
    j=len(px)//2;prefix=frames(px.iloc[:j+1],turn.iloc[:j+1])
    for name in f:np.testing.assert_allclose(prefix[name].iloc[-1],f[name].iloc[j],equal_nan=True)
    return z,len(meta)


def study(z):
    x=z.groupby('signal')[BASE+['anomaly','vov']].rank(pct=True)-.5
    x['price_x_activity']=x.resid_ret5*(x.anomaly+.5)
    x['activity_x_vov']=x.anomaly*x.vov
    # Control the coarse industry/style labels without using future constituent maps.
    categories=pd.get_dummies(z.category,prefix='category',dtype=float);x=pd.concat([x,categories],axis=1)
    ids=list(categories.columns)
    sets={'base':BASE+ids,'activity':BASE+ACT+ids,'vov':BASE+ACT+VOV+ids}
    targets={'return':'forward_residual','risk':'forward_residual_vol','beta_drift':'forward_beta_change'}
    pred=[];training=[]
    for year in range(2020,2027):
        test=z[z.entry.dt.year.eq(year)]
        if test.empty:continue
        cutoff=test.signal.min()
        for kind,target in targets.items():
            train=z[z.exit.lt(cutoff)&z[target].notna()].copy()
            if train.signal.nunique()<36:continue
            w=1/train.groupby('signal').code.transform('size');w/=w.mean()
            y=train[target] if kind=='return' else np.log(train[target].clip(lower=1e-6))
            out=test[['signal','entry','exit','code','forward_residual','forward_return','forward_residual_vol','forward_beta_change']].copy()
            out['target_kind']=kind
            for name,cols in sets.items():
                model=Ridge(alpha=100).fit(x.loc[train.index,cols],y,sample_weight=w)
                value=model.predict(x.loc[test.index,cols]);out[name]=value if kind=='return' else np.exp(value)
                if year==2020:
                    altered=z[target].copy();altered.loc[z.exit.ge(cutoff)]=np.nan
                    check_y=altered.loc[train.index] if kind=='return' else np.log(altered.loc[train.index].clip(lower=1e-6))
                    check=Ridge(alpha=100).fit(x.loc[train.index,cols],check_y,sample_weight=w)
                    np.testing.assert_allclose(model.predict(x.loc[test.index,cols]),check.predict(x.loc[test.index,cols]))
            training.append([year,kind,cutoff,train.exit.max(),train.signal.nunique(),len(train)])
            assert train.exit.max()<cutoff;pred.append(out)
    predictions=pd.concat(pred,ignore_index=True);predictions.to_parquet(OUT/'predictions.parquet',index=False)
    pd.DataFrame(training,columns=['year','target','cutoff','last_training_exit','train_months','train_rows']).to_csv(OUT/'training_audit.csv',index=False)
    records=[]
    for (kind,signal),g in predictions.groupby(['target_kind','signal']):
        target=targets[kind]
        for name in sets:
            valid=g[[name,target]].dropna()
            record={'kind':kind,'signal':signal,'model':name,'n':len(g),'label_n':len(valid),
                    'rank_ic':valid[name].corr(valid[target],method='spearman')}
            if kind=='return':
                chosen=g.sort_values([name,'code'],ascending=[False,True]).head(5)
                record.update(top_missing=int(chosen[target].isna().sum()),top_residual=chosen[target].mean() if chosen[target].notna().all() else np.nan,
                              top_raw=chosen.forward_return.mean() if chosen.forward_return.notna().all() else np.nan,
                              observed_pool_residual=g[target].mean())
            else:record['mae']=(valid[name]-valid[target]).abs().mean()
            records.append(record)
    a=pd.DataFrame(records);a.to_csv(OUT/'model_monthly.csv',index=False)
    summary=a.groupby(['kind','model']).agg(months=('rank_ic','count'),mean_rank_ic=('rank_ic','mean'),ic_hac_t=('rank_ic',lambda v:hac(v,lag=3)),mean_mae=('mae','mean'),mean_top_residual=('top_residual','mean'),missing_top_positions=('top_missing','sum'))
    summary.to_csv(OUT/'model_summary.csv')
    paired=[]
    for kind,g in a.groupby('kind'):
        for metric in (['rank_ic','top_residual'] if kind=='return' else ['rank_ic','mae']):
            wide=g.pivot(index='signal',columns='model',values=metric)
            for one,two in [('activity','base'),('vov','activity')]:
                diff=(wide[one]-wide[two]).dropna();rng=np.random.default_rng(42);v=diff.to_numpy();boot=[]
                for _ in range(2000):
                    starts=rng.integers(0,len(v),int(np.ceil(len(v)/6)))
                    idx=((starts[:,None]+np.arange(6))%len(v)).ravel()[:len(v)];boot.append(v[idx].mean())
                lo,hi=np.quantile(boot,[.025,.975]);paired.append([kind,metric,one,two,len(v),diff.mean(),hac(diff,lag=3),lo,hi])
    pd.DataFrame(paired,columns=['kind','metric','model','reference','months','mean_difference','hac_t','ci_low','ci_high']).to_csv(OUT/'incremental_comparisons.csv',index=False)
    # Direct vov correlations and incremental associations, entirely explanatory.
    rows=[]
    for signal,g in z[z.entry.dt.year.ge(2020)].groupby('signal'):
        for target in targets.values():
            b=g.dropna(subset=[target]);rank=b[BASE+['anomaly','vov',target]].rank(pct=True)-.5
            controls=np.column_stack([np.ones(len(b)),rank[BASE+['anomaly']]])
            residual=lambda v:v-controls@np.linalg.lstsq(controls,v,rcond=None)[0]
            rows.append([signal,target,len(b),rank.vov.corr(rank[target]),np.corrcoef(residual(rank.vov.to_numpy()),residual(rank[target].to_numpy()))[0,1]])
    f=pd.DataFrame(rows,columns=['signal','target','n','ic','partial_ic']);f.to_csv(OUT/'vov_diagnostics_monthly.csv',index=False)
    f.groupby('target').agg(months=('ic','count'),mean_ic=('ic','mean'),hac_t=('ic',lambda v:hac(v,lag=3)),partial_ic=('partial_ic','mean'),partial_hac_t=('partial_ic',lambda v:hac(v,lag=3))).to_csv(OUT/'vov_diagnostics_summary.csv')
    print(summary.to_string(),flush=True)
    return predictions


def main():
    OUT.mkdir(exist_ok=True);z,screened=build();p=study(z);simple_diagnostics(z)
    t=z[z.entry.dt.year.ge(2020)]
    audit={'screened_domestic_equity_etfs':screened,'test_etfs':t.code.nunique(),'test_months':t.signal.nunique(),
           'test_rows':len(t),'start':str(t.entry.min().date()),'end':str(t.exit.max().date()),
           'missing_return_labels':int(t.forward_residual.isna().sum()),'missing_risk_labels':int(t.forward_residual_vol.isna().sum()),
           'dedup':'Normalized benchmark text, trailing20 amount highest; index numbers retained',
           'beta':'Market=510300 return; size=510500 minus510300; half60-session OLS plus half252-session OLS, fit through signal close',
           'features':'vov normalized; lagged-share turnover proxy; three fixed annual Ridge models, controls include coarse category labels',
           'interpretation':'Top5 residual averages and risk diagnostics only, not funded shadow P&L or executable spot portfolio',
           'limitations':['No actual shorting, futures, borrow fees or account backtest; no CAGR reported',
                          'Monthly ETF liquidation values unresolved; missing future labels retained in selection and explicitly counted',
                          'Beta estimates and future beta labels noisy; no guarantee of neutrality',
                          'Metadata screening and benchmark-string dedup not a fully timestamped index membership audit',
                          'Previously explored history, multiple tests not corrected; share publication times not independently audited']}
    (OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')


def simple_diagnostics(z):
    records=[]
    for signal,g in z[z.entry.dt.year.ge(2020)].groupby('signal'):
        for name,col in [('low_vol','vol20'),('low_turn','turn20'),('low_vov','vov')]:
            selected=g.sort_values([col,'code']).head(5)
            valid=g[[col,'forward_residual','forward_residual_vol','forward_beta_change']]
            records.append([signal,name,int(selected.forward_residual.isna().sum()),
                selected.forward_residual.mean() if selected.forward_residual.notna().all() else np.nan,
                selected.forward_return.mean() if selected.forward_return.notna().all() else np.nan,
                -valid[col].corr(valid.forward_residual,method='spearman'),
                valid[col].corr(valid.forward_residual_vol,method='spearman'),
                valid[col].corr(valid.forward_beta_change,method='spearman')])
    a=pd.DataFrame(records,columns=['signal','rule','top_missing','top_residual','top_raw','return_rank_ic','risk_rank_ic','beta_drift_rank_ic'])
    a.to_csv(OUT/'simple_diagnostics_monthly.csv',index=False)
    a.groupby('rule').agg(months=('signal','size'),return_ic=('return_rank_ic','mean'),return_ic_hac_t=('return_rank_ic',lambda x:hac(x,lag=3)),
        risk_ic=('risk_rank_ic','mean'),drift_ic=('beta_drift_rank_ic','mean'),
        mean_top_residual=('top_residual','mean'),mean_top_raw=('top_raw','mean'),missing_top=('top_missing','sum')).to_csv(OUT/'simple_diagnostics_summary.csv')

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
