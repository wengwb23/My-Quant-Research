"""Self-built sector-neutral stock style proxies and ETF residual momentum diagnostics."""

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
import numpy as np
import pandas as pd
from research_weekly_stocks import load,ROOT
from research_etf_extended_history import DATA,OUT as HISTORY,CATEGORIES
from research_context import hac
import argparse

OUT=ROOT/'research/results/research_etf_stock_style_proxy_results'
STYLE=['Size','Momentum','Liquidity','EarningsYield']
COVERAGE=1.


def build_factors():
    d,dates,_=load()
    caps=pd.read_parquet(ROOT/'data/monthly_stock_size/monthly_size.parquet')
    industry=pd.read_parquet(ROOT/'research/results/research_industry_results/daily_industry_map.parquet').set_index(['date','code']).industry
    basic=pd.read_parquet(ROOT/'data/daily_basic.parquet')
    pe=basic.pivot(index='date',columns='code',values='pe_ttm')
    ret=d['adj_close'].pct_change(fill_method=None)
    mom=d['adj_close'].shift(20)/d['adj_close'].shift(252)-1
    turnover=d['turn'].rolling(20,min_periods=20).mean()
    signals=sorted(caps.signal.unique())
    factors=[];audit=[]
    for signal in signals:
        t=pd.Timestamp(signal)
        if t not in dates:continue
        g=caps[caps.signal.eq(t)].set_index('code')
        if t not in mom.index:continue
        g['industry']=industry.reindex(pd.MultiIndex.from_arrays([[t]*len(g),g.index])).to_numpy()
        g['Size']=np.log(g.total_mv.where(g.total_mv.gt(0)))
        g['Momentum']=mom.loc[t].reindex(g.index)
        g['Liquidity']=np.log(turnover.loc[t].reindex(g.index).where(lambda x:x>0))
        g['EarningsYield']=(1/pe.loc[t].where(pe.loc[t].ne(0))).reindex(g.index)
        g=g.replace([np.inf,-np.inf],np.nan).dropna(subset=STYLE+['industry'])
        g=g[g.groupby('industry').Size.transform('size').ge(8)]
        if g.empty:continue
        month=t.to_period('M')+1
        days=dates[dates.to_period('M')==month]
        if not len(days):continue
        rr=ret.loc[days,g.index]
        result=pd.DataFrame(index=days)
        for name in STYLE:
            pieces=[]
            for _,group in g.groupby('industry'):
                n=max(1,len(group)//3)
                order=group.sort_values([name,'code'])
                high,low=order.index[-n:],order.index[:n]
                rhi=rr[high].mean(axis=1).where(rr[high].notna().mean(axis=1).ge(COVERAGE))
                rlo=rr[low].mean(axis=1).where(rr[low].notna().mean(axis=1).ge(COVERAGE))
                pieces.append(rhi-rlo)
            result[name]=pd.concat(pieces,axis=1).mean(axis=1).where(
                pd.concat(pieces,axis=1).notna().mean(axis=1).ge(COVERAGE))
        factors.append(result)
        audit.append(dict(signal=t,first=days[0],last=days[-1],stocks=len(g),industries=g.industry.nunique()))
    f=pd.concat(factors).sort_index()
    assert f.index.is_unique
    OUT.mkdir(exist_ok=True)
    f.to_parquet(OUT/'factor_returns.parquet')
    pd.DataFrame(audit).to_csv(OUT/'factor_universe_audit.csv',index=False)
    print('STYLE',f.index.min(),f.index.max(),len(f),f.notna().sum().to_dict(),flush=True)
    return f


def main():
    f=build_factors()
    z=pd.read_parquet(ROOT/'research/results/research_etf_broad_validation_results/feature_panel.parquet')
    meta=pd.read_parquet(DATA/'selected_metadata.parquet').set_index('ts_code')
    foreign=(meta.name.fillna('')+' '+meta.benchmark.fillna('')).str.contains(
        'QDII|中韩|韩国|韩交所|沪港深|恒生|香港|港股|跨境',case=False)
    z=z[z.category.isin(CATEGORIES)&~z.code.isin(meta.index[foreign])]
    raw=pd.read_parquet(DATA/'research_ready.parquet',columns=['date','ts_code','adj_close'])
    px=raw.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
    ret=px.pct_change(fill_method=None)
    factors=pd.DataFrame({'market':ret['510300.SH'],'spread':ret['510500.SH']-ret['510300.SH']}).join(f)
    history=pd.read_parquet(HISTORY/'monthly.parquet').query("status=='ok' and entry>='2020-01-01'")
    rows=[]; correlations=[]; stockrows=[]
    models={'base':['market','spread'],'plus_momentum':['market','spread','Momentum'],
            'all_style':['market','spread',*STYLE]}
    for period in history.itertuples():
        b=z[z.signal.eq(period.signal)].sort_values(['amount20','code'],ascending=[False,True]).drop_duplicates('category').set_index('code')
        i=px.index.get_loc(period.signal)
        past=factors.iloc[i-251:i+1]
        cum=px.iloc[i]/px.iloc[i-20]-1
        block=factors.iloc[i-19:i+1].sum(min_count=20)
        block['market']=cum['510300.SH'];block['spread']=cum['510500.SH']-cum['510300.SH']
        estimates=[]
        for code in b.index:
            sample=past.assign(y=ret[code].reindex(past.index)).dropna()
            short=sample.loc[sample.index>=px.index[i-59]]
            if len(sample)<200 or len(short)<50 or not block.notna().all():continue
            entry=dict(code=code,entry=period.entry,original=b.at[code,'resid_ret20'],
                       forward=b.at[code,'forward_return'])
            for name,cols in models.items():
                fit=lambda a:np.linalg.lstsq(np.column_stack([np.ones(len(a)),a[cols]]),a.y,rcond=None)[0][1:]
                beta=(fit(sample)+fit(short))/2
                entry[name]=cum[code]-np.dot(beta,block[cols])
                future=factors.loc[(factors.index>period.entry)&(factors.index<=period.exit),cols]
                entry[name+'_future_residual']=(
                    entry['forward']-np.dot(beta,future.sum()) if len(future)>=10 and future.notna().all().all()
                    else np.nan)
                if name=='all_style':
                    entry.update({f'beta_{key}':value for key,value in zip(cols,beta)})
            estimates.append(entry)
        e=pd.DataFrame(estimates).set_index('code') if estimates else pd.DataFrame()
        if len(e)<8:continue
        stockrows.append(e.assign(signal=period.signal,breadth=period.breadth).reset_index())
        for name in STYLE:
            correlations.append(dict(entry=period.entry,style=name,n=len(e),
                  correlation=e.original.corr(e['beta_'+name],method='spearman')))
        # All score variants rank the exact same valid ETF universe.
        for name in ['original',*models]:
            chosen=e.sort_values([name,'code'],ascending=[False,True]).head(5)
            low=b.loc[e.index].sort_values(['vol20','code']).head(5)
            rows.append(dict(entry=period.entry,model=name,n=len(e),breadth=period.breadth,
                     gross=chosen.forward.mean(skipna=False),lowvol=low.forward_return.mean(skipna=False),
                     ic=e[name].corr(e.forward,method='spearman'),
                     future_residual_ic=e[name].corr(e[('base' if name=='original' else name)+'_future_residual'],method='spearman')))
    scores=pd.DataFrame(rows)
    scores.to_parquet(OUT/'score_comparison.parquet',index=False)
    pd.concat(stockrows,ignore_index=True).to_parquet(OUT/'etf_style_exposures.parquet',index=False)
    c=pd.DataFrame(correlations);c.to_csv(OUT/'exposure_correlations.csv',index=False)
    print('CORRELATIONS',c.groupby('style').correlation.agg(['size','mean','median']).round(4).to_string())
    for label,q in [('all',scores),('wide',scores[scores.breadth.ge(.7)]),('other',scores[scores.breadth.lt(.7)])]:
        w=q.pivot(index='entry',columns='model',values='gross')
        print('SAMPLE',label,len(w))
        print(q.groupby('model')[['gross','ic']].mean().round(4).to_string())
        for name in ['original','plus_momentum','all_style']:
            d=(w[name]-w.base).dropna()
            print(name,'vs base pp',100*d.mean(),'HAC t',hac(d,3))
    print('ETF endpoints',scores.entry.min(),scores.entry.max())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--coverage',type=float,default=1.)
    args=parser.parse_args()
    if not 0<args.coverage<=1:
        parser.error('coverage must be in (0,1]')
    COVERAGE=args.coverage
    if COVERAGE<1:
        OUT=OUT.with_name(OUT.name+f'_coverage_{COVERAGE:g}')
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
