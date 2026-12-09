"""Industry-aware round three. Local historical membership + adjusted ETF data.

Run after download_industry.py and download_industry.py --etf.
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
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from research_context import hac

ROOT = PROJECT_ROOT
OUT = ROOT / 'research/results/research_industry_results'
BASE = ['vol5', 'vol_expansion', 'turnover_rate', 'abnormal_turnover', 'earnings_yield', 'ret5']
PEER = ['peer_vol', 'peer_expansion', 'peer_return_dispersion', 'relative_expansion', 'industry_turnover_rank', 'industry_value_rank']
RESID = ['resid_vol', 'resid_expansion', 'resid_vov']


def historical_maps(dates, codes):
    records = pd.read_parquet(ROOT / 'data/industry/membership_history.parquet')
    records = records[records.ts_code.isin(codes)].copy()
    records['start'] = pd.to_datetime(records.in_date, errors='coerce')
    records['end'] = pd.to_datetime(records.out_date, errors='coerce')
    industry = pd.DataFrame(None, index=dates, columns=codes, dtype=object)
    ambiguous = pd.DataFrame(False, index=dates, columns=codes)
    for code, g in records.groupby('ts_code'):
        for _, row in g.iterrows():
            # Exclude both transition boundary dates: endpoint convention not guaranteed.
            mask = (dates > row.start) & ((dates < row.end) if pd.notna(row.end) else True)
            old = industry.loc[mask, code]
            ambiguous.loc[mask, code] |= old.notna() & old.ne(row.l1_code)
            industry.loc[mask, code] = row.l1_code
    industry = industry.mask(ambiguous)
    membership = pd.read_parquet(ROOT / 'data/membership.parquet')
    snaps = pd.DatetimeIndex(sorted(membership.trade_date.unique()))
    active = pd.DataFrame(False, index=dates, columns=codes)
    for date in dates:
        k = snaps.searchsorted(date, side='left') - 1
        if k >= 0:
            active.loc[date, membership.loc[membership.trade_date.eq(snaps[k]), 'code']] = True
    industry = industry.where(active)
    return industry, active, int(ambiguous.to_numpy().sum())


def metrics(r):
    vol = r.rolling(5, min_periods=5).std()
    exp = vol / vol.shift(1).rolling(5, min_periods=5).mean().where(lambda x: x > 1e-8)
    vov = vol.rolling(5, min_periods=5).std()
    return vol, exp, vov


def rolling_residual(y, sector, market):
    """One-step residuals, two-factor OLS fitted to t-120..t-1 only."""
    x = pd.DataFrame(np.broadcast_to(market.to_numpy()[:, None], y.shape), index=y.index, columns=y.columns)
    valid = y.notna() & sector.notna() & x.notna()
    a, b, c = y.where(valid), sector.where(valid), x.where(valid)
    avg = lambda v: v.rolling(120, min_periods=100).mean().shift(1)
    ma, mb, mc = avg(a), avg(b), avg(c)
    vb, vc = avg(b*b) - mb*mb, avg(c*c) - mc*mc
    bc = avg(b*c) - mb*mc
    ab, ac = avg(a*b) - ma*mb, avg(a*c) - ma*mc
    det = (vb*vc - bc*bc).where(lambda z: z > 1e-14)
    beta_b = (ab*vc - ac*bc) / det
    beta_c = (ac*vb - ab*bc) / det
    alpha = ma - beta_b*mb - beta_c*mc
    return (a - alpha - beta_b*b - beta_c*c).where(valid)


def build():
    prices = pd.read_parquet(ROOT / 'data/prices.parquet')
    px = prices.pivot(index='date', columns='code', values='adj_close').sort_index()
    assert not prices.duplicated(['date', 'code']).any()
    r = np.log(px / px.shift(1))
    simple = px / px.shift(1) - 1
    industry, active, ambiguous = historical_maps(px.index, px.columns)
    valid_ret = r.where(active & industry.notna())
    peer = pd.DataFrame(np.nan, index=px.index, columns=px.columns)
    peer_disp = peer.copy()
    for date in px.index:
        z = pd.DataFrame({'industry': industry.loc[date], 'ret': simple.loc[date]})
        z = z.dropna()
        for _, g in z.groupby('industry'):
            if len(g) >= 5:
                v = g.ret.to_numpy()
                peer.loc[date, g.index] = np.log1p((v.sum() - v) / (len(v) - 1))
                # Cross-sectional dispersion differs from time-series portfolio volatility.
                leave_mean = (v.sum() - v) / (len(v) - 1)
                variance = ((v*v).sum() - v*v) / (len(v) - 1) - leave_mean**2
                peer_disp.loc[date, g.index] = np.sqrt(np.maximum(variance, 0))
    benchmark = pd.read_parquet(ROOT / 'data/benchmark.parquet').set_index('date').close.reindex(px.index)
    market = np.log(benchmark / benchmark.shift(1))
    residual = rolling_residual(r, peer, market)
    vol, exp, _ = metrics(r)
    peer_vol, peer_exp, _ = metrics(peer)
    resid_vol, resid_exp, resid_vov = metrics(residual)
    relative_exp = exp.where(exp.gt(0)).apply(np.log)
    # LOO median of the individual expansion metrics, not expansion of peer portfolio.
    peer_median_exp = pd.DataFrame(np.nan, index=px.index, columns=px.columns)
    for date in px.index:
        z = pd.DataFrame({'industry': industry.loc[date], 'exp': relative_exp.loc[date]}).dropna()
        for _, g in z.groupby('industry'):
            if len(g) >= 5:
                vals = g.exp.to_numpy()
                peer_median_exp.loc[date, g.index] = [np.median(np.delete(vals, i)) for i in range(len(vals))]
    f = {'vol5': vol, 'vol_expansion': exp, 'ret5': px / px.shift(5) - 1,
         'peer_vol': peer_vol, 'peer_expansion': peer_exp,
         'relative_expansion': relative_exp - peer_median_exp,
         'peer_return_dispersion': peer_disp.rolling(5, min_periods=5).mean(),
         'resid_vol': resid_vol, 'resid_expansion': resid_exp, 'resid_vov': resid_vov}
    basic = pd.read_parquet(ROOT / 'data/daily_basic.parquet')
    turn = basic.pivot(index='date', columns='code', values='turnover_rate').reindex_like(px)
    f['abnormal_turnover'] = turn / turn.shift(1).rolling(20, min_periods=20).mean().where(lambda x: x > 1e-8)
    for h in [1, 5, 20]:
        f[f'fwd_ret{h}'] = px.shift(-(h+1)) / px.shift(-1) - 1
        f[f'fwd_risk{h}'] = sum(r.shift(-k).pow(2) for k in range(2, h+2)).pow(.5)
    rows = []
    for i in range(15, len(px.index)-2, 5):
        date = px.index[i]
        codes = active.columns[active.loc[date]]
        g = pd.DataFrame({'date': date, 'code': codes})
        g['industry'] = industry.loc[date, codes].to_numpy()
        for name, frame in f.items():
            g[name] = frame.loc[date, codes].to_numpy()
        g['label_end5'] = px.index[i+6] if i+6 < len(px.index) else pd.NaT
        for h in [1, 5, 20]:
            col = f'fwd_ret{h}'
            grouped = g.groupby('industry')[col]
            n = grouped.transform('count')
            # Future returns of the fixed signal-date peer set; self excluded.
            g[f'ind_excess{h}'] = g[col] - (grouped.transform('sum')-g[col])/(n-1).where(n.ge(5))
        rows.append(g)
    panel = pd.concat(rows, ignore_index=True).merge(basic[['date','code','turnover_rate','pe_ttm']], on=['date','code'], how='left', validate='one_to_one')
    panel['earnings_yield'] = 1 / panel.pe_ttm.where(panel.pe_ttm.gt(0))
    for col, source in [('industry_turnover_rank','abnormal_turnover'),('industry_value_rank','earnings_yield')]:
        panel[col] = panel.groupby(['date','industry'])[source].rank(pct=True) - .5
    panel = panel.replace([np.inf,-np.inf],np.nan)
    coverage = panel.groupby(panel.date.dt.year).agg(rows=('code','size'), industry_mapped=('industry','count'), peer_feature=('relative_expansion','count'), residual_feature=('resid_expansion','count'))
    coverage.to_csv(OUT/'coverage_yearly.csv')
    # Verify past-only rolling regressions and leave-one-out construction.
    j = len(px.index)//2
    check = rolling_residual(r.iloc[:j+1],peer.iloc[:j+1],market.iloc[:j+1])
    np.testing.assert_allclose(check.iloc[-1],residual.iloc[j],equal_nan=True)
    z = pd.DataFrame({'industry':industry.iloc[j], 'ret':simple.iloc[j]}).dropna()
    g = next(g for _,g in z.groupby('industry') if len(g)>=5)
    c = g.index[0]
    assert np.isclose(peer.loc[px.index[j],c],np.log1p(g.drop(index=c).ret.mean()))
    mapped = industry.stack().rename('industry').reset_index()
    mapped.columns=['date','code','industry']
    mapped.to_parquet(OUT/'daily_industry_map.parquet',index=False)
    peer.to_parquet(OUT/'daily_peer_log_returns.parquet')
    residual.to_parquet(OUT/'daily_residual_returns.parquet')
    audit = {'panel_rows':len(panel),'dates':int(panel.date.nunique()),'mapped_fraction':float(panel.industry.notna().mean()),
             'ambiguous_stock_dates_excluded':ambiguous,'min_industry_size_including_self':5,'residual_window':120,'residual_min_observations':100,
             'regression_fitted_through':'t-1','causality_and_loo_checks_passed':True}
    return panel, valid_ret, industry, market, audit


def commonality(r,industry,market):
    """Monthly, non-overlapping windows; pairwise temporal correlations within each window."""
    records=[]
    vol= r.rolling(5,min_periods=5).std()
    expansion_ratio = vol / vol.shift(1).rolling(5,min_periods=5).mean().where(lambda x:x>1e-8)
    expansion = np.log(expansion_ratio.where(expansion_ratio.gt(0)))
    # Volatility residual after contemporaneous cross-sectional market mean removal.
    centered=vol.sub(vol.mean(axis=1),axis=0)
    for month, dates in pd.Series(r.index,index=r.index).groupby(r.index.to_period('M')):
        if len(dates)<15:
            continue
        date=dates.iloc[0]
        groups=industry.loc[date]
        # Exclude members whose industry or eligible membership changed during this month.
        stable=industry.loc[dates].eq(groups,axis=1).all()
        codes=groups.index[groups.notna() & stable]
        if len(codes)<100:
            continue
        for name, frame in [('returns',r.sub(market,axis=0)),('volatility',vol),('market_centered_volatility',centered),
                            ('vol_expansion',expansion),('market_centered_expansion',expansion.sub(expansion.mean(axis=1),axis=0))]:
            corr=frame.loc[dates,codes].corr(min_periods=12).to_numpy()
            gi=groups.loc[codes].to_numpy()
            upper=np.triu(np.ones(corr.shape,dtype=bool),k=1)
            same=(gi[:,None]==gi[None,:]) & upper
            cross=(gi[:,None]!=gi[None,:]) & upper
            if not np.isfinite(corr[same]).any() or not np.isfinite(corr[cross]).any():
                continue
            within=np.nanmean(corr[same]); outside=np.nanmean(corr[cross])
            sector_differences=[]
            for sector in np.unique(gi):
                own=gi==sector
                if own.sum()<3: continue
                sector_same=(own[:,None]&own[None,:])&upper
                sector_cross=own[:,None]&~own[None,:]
                if not np.isfinite(corr[sector_same]).any() or not np.isfinite(corr[sector_cross]).any(): continue
                sector_differences.append(np.nanmean(corr[sector_same])-np.nanmean(corr[sector_cross]))
            records.append([str(month),name,within,outside,within-outside,int(np.isfinite(corr[same]).sum()),np.nanmean(sector_differences)])
    result=pd.DataFrame(records,columns=['month','metric','within','cross','difference','within_pairs','sector_equal_difference'])
    result.to_csv(OUT/'commonality_monthly.csv',index=False)
    summary=result.groupby('metric')[['within','cross','difference','sector_equal_difference']].mean()
    summary['difference_hac_t']=result.groupby('metric').difference.apply(lambda s:hac(s,lag=3))
    summary['months']=result.groupby('metric').size()
    summary.to_csv(OUT/'commonality_summary.csv')
    return summary


def diagnostics(panel):
    rows=[]
    names=['vol_expansion','relative_expansion','resid_expansion','resid_vov','peer_expansion','peer_return_dispersion']
    for date,g in panel.groupby('date'):
        for h in [1,5,20]:
            z=g.dropna(subset=BASE+PEER+RESID+[f'ind_excess{h}',f'fwd_risk{h}'])
            if len(z)<100:
                continue
            for name in names:
                for target in [f'ind_excess{h}',f'fwd_risk{h}']:
                    rows.append([date,h,name,target,len(z),spearmanr(z[name],z[target]).statistic])
    periods=pd.DataFrame(rows,columns=['date','horizon','factor','target','n','ic'])
    periods.to_csv(OUT/'factor_ic_periods.csv',index=False)
    groups=['horizon','factor','target']
    tab=periods.groupby(groups).ic.agg(['mean','count'])
    tab['hac_t']=periods.groupby(groups).ic.apply(hac)
    tab.to_csv(OUT/'factor_ic_summary.csv')
    periods.assign(year=periods.date.dt.year).groupby(['year']+groups).ic.mean().to_csv(OUT/'factor_ic_yearly.csv')
    return tab


def models(panel):
    cols=BASE+PEER+RESID
    d=panel.dropna(subset=cols+['ind_excess5','fwd_risk5','label_end5']).copy()
    assert (d.label_end5>d.date).all()
    # Rank all models on the identical common cross section.
    d[cols]=d.groupby('date')[cols].rank(pct=True)-.5
    sets={'baseline':BASE,'relative_only':BASE+['relative_expansion'],
          'industry':BASE+PEER,'residual':BASE+RESID,'combined':BASE+PEER+RESID,
          'resid_vol_only':BASE+['resid_vol'],'resid_vov_only':BASE+['resid_vov'],
          'resid_vol_vov':BASE+['resid_vol','resid_vov']}
    preds=[]
    for year in range(2020,int(d.date.dt.year.max())+1):
        boundary=pd.Timestamp(year,1,1)
        train=d[(d.date<boundary)&(d.label_end5<boundary)]
        test=d[d.date.dt.year.eq(year)]
        if len(train)<1000 or test.empty:
            continue
        weights=1/train.groupby('date').date.transform('size'); weights/=weights.mean()
        for target in ['industry_return','risk']:
            y=train.ind_excess5 if target=='industry_return' else train.groupby('date').fwd_risk5.rank(pct=True)-.5
            for name,features in sets.items():
                for algo, model in [('ridge',Ridge(alpha=100)),('tree',HistGradientBoostingRegressor(max_iter=60,max_leaf_nodes=7,min_samples_leaf=200,l2_regularization=10,random_state=42))]:
                    model.fit(train[features],y,sample_weight=weights)
                    z=test[['date','code','industry','ind_excess5','fwd_ret5','fwd_risk5']].copy()
                    z['prediction']=model.predict(test[features]); z['target']=target; z['model']=name+'_'+algo
                    preds.append(z)
        print(f'Walk-forward year {year} complete',flush=True)
    pred=pd.concat(preds,ignore_index=True)
    assert not pred.duplicated(['target','model','date','code']).any()
    # Verify exact identifiers, not only counts, on all model comparisons.
    reference=None
    for _,g in pred.groupby(['target','model']):
        ids=pd.MultiIndex.from_frame(g[['date','code']]).sort_values()
        if reference is None: reference=ids
        else: assert reference.equals(ids)
    pred.to_parquet(OUT/'predictions.parquet',index=False)
    rows=[]
    for (target,name,date),g in pred.groupby(['target','model','date']):
        y='ind_excess5' if target=='industry_return' else 'fwd_risk5'
        q=pd.qcut(g.prediction.rank(method='first'),5,labels=False)
        top=g[q.eq(4)]; low=g[q.eq(0)]
        # Within-industry top-minus-bottom spread, equal weight across represented industries.
        size=g.groupby('industry').prediction.transform('size')
        rank=g.groupby('industry').prediction.rank(method='first')
        within_low=g[(size>=5)&rank.le(1+(size-1)/3)].groupby('industry').fwd_ret5.mean()
        within_high=g[(size>=5)&rank.gt(1+2*(size-1)/3)].groupby('industry').fwd_ret5.mean()
        spread=(within_high-within_low).mean()
        rows.append([date,target,name,len(g),spearmanr(g.prediction,g[y]).statistic,
                     top.ind_excess5.mean(),spread,low.fwd_risk5.mean()/g.fwd_risk5.mean()])
    perf=pd.DataFrame(rows,columns=['date','target','model','n','ic','top_industry_excess','industry_neutral_spread','low_risk_ratio'])
    perf.to_csv(OUT/'oos_periods.csv',index=False)
    summary=perf.groupby(['target','model'])[['ic','top_industry_excess','industry_neutral_spread','low_risk_ratio']].mean()
    summary['periods']=perf.groupby(['target','model']).size()
    summary['top_excess_hac_t']=perf.groupby(['target','model']).top_industry_excess.apply(hac)
    summary.to_csv(OUT/'oos_summary.csv')
    perf.assign(year=perf.date.dt.year).groupby(['year','target','model'])[['ic','top_industry_excess','industry_neutral_spread','low_risk_ratio']].mean().to_csv(OUT/'oos_yearly.csv')
    perf[perf.date.ge('2022-01-01')].groupby(['target','model'])[['ic','top_industry_excess','industry_neutral_spread','low_risk_ratio']].mean().to_csv(OUT/'oos_2022plus.csv')
    deltas=[]
    for target,algo in [('industry_return','ridge'),('industry_return','tree'),('risk','ridge'),('risk','tree')]:
        z=perf[perf.target.eq(target)]
        base=z[z.model.eq('baseline_'+algo)].set_index('date')
        for name in ['relative_only','industry','residual','combined','resid_vol_only','resid_vov_only','resid_vol_vov']:
            other=z[z.model.eq(name+'_'+algo)].set_index('date')
            for metric in ['ic','top_industry_excess','industry_neutral_spread','low_risk_ratio']:
                diff=other[metric]-base[metric]
                deltas.append([target,name+'_'+algo,metric,diff.mean(),hac(diff),len(diff)])
        base=z[z.model.eq('resid_vol_only_'+algo)].set_index('date')
        added=z[z.model.eq('resid_vol_vov_'+algo)].set_index('date')
        diff=added.ic-base.ic
        deltas.append([target,'vov_beyond_resid_vol_'+algo,'ic',diff.mean(),hac(diff),len(diff)])
    pd.DataFrame(deltas,columns=['target','model','metric','delta','hac_t','periods']).to_csv(OUT/'paired_deltas.csv',index=False)
    return summary


def etf_check(panel):
    file=ROOT/'data/industry/etf_adjusted.parquet'
    if not file.exists(): return
    etf=pd.read_parquet(file)
    px=etf.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
    er=np.log(px/px.shift(1))
    ev,ee,_=metrics(er)
    mapping={'512800.SH':'801780.SI','512880.SH':'801790.SI','512010.SH':'801150.SI'}
    rows=[]
    for code,sector in mapping.items():
        z=panel[panel.industry.eq(sector)].groupby('date')[['peer_vol','peer_expansion']].median()
        z['etf_vol']=ev[code].reindex(z.index)
        z['etf_expansion']=ee[code].reindex(z.index)
        z=z.dropna()
        rows.append([code,sector,len(z),str(z.index.min().date()),str(z.index.max().date()),
                     spearmanr(z.peer_vol,z.etf_vol).statistic,spearmanr(z.peer_expansion,z.etf_expansion).statistic])
    pd.DataFrame(rows,columns=['etf','industry','dates','start','end','vol_corr','expansion_corr']).to_csv(OUT/'etf_validation.csv',index=False)


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    perf=pd.read_csv(OUT/'oos_periods.csv',parse_dates=['date'])
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for target,ax in zip(['industry_return','risk'],axes):
        names = ['baseline_ridge','resid_vol_only_ridge','resid_vov_only_ridge'] if target=='industry_return' else ['baseline_tree','industry_tree','combined_tree']
        for model in names:
            g=perf[(perf.target==target)&(perf.model==model)].sort_values('date')
            ax.plot(g.date,g.ic.rolling(26,min_periods=13).mean(),label=model)
        ax.axhline(0,color='grey',lw=.7); ax.grid(alpha=.2)
        ax.set_title(target+': 26-period mean rank IC'); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT/'industry_oos_ic.png',dpi=160); plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    panel,r,ind,market,audit=build()
    panel.to_parquet(OUT/'panel.parquet',index=False)
    print('Industry maps, features and causality checks complete',flush=True)
    common=commonality(r,ind,market)
    diag=diagnostics(panel)
    etf_check(panel)
    with threadpool_limits(limits=4): summary=models(panel)
    plot()
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print('COMMONALITY\n'+common.round(5).to_string())
    print('OOS\n'+summary.round(5).to_string())


if __name__=='__main__': main()
