"""Compare stock-level residual and price momentum inside frozen industry pools."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from diagnose_etf_stock_transfer import ROOT, R, build


OUT=R/'research_stock_residual_strength'


def series():
    px=pd.read_parquet(ROOT/'data/prices.parquet',columns=['date','code','adj_close'])
    index=pd.read_parquet(ROOT/'data/benchmark.parquet',columns=['date','ts_code','close'])
    bench=index[index.ts_code.eq('000300.SH')].set_index('date').close.sort_index()
    quotes=px.pivot(index='date',columns='code',values='adj_close').reindex(bench.index)
    log=np.log(quotes.where(quotes.gt(0))).diff()
    long=log.rename_axis(index='date',columns='code').stack().rename('stock').reset_index()
    industry=pd.read_parquet(R/'research_industry_results/daily_industry_map.parquet')
    peers=industry.merge(long,on=['date','code'],how='left',validate='one_to_one')
    group=peers.groupby(['date','industry']).stock
    count=group.transform('count')-peers.stock.notna().astype(int)
    peer=((group.transform('sum')-peers.stock.fillna(0))/count).where(count.ge(4))
    peers['relative_industry']=peer-peers.date.map(np.log(bench).diff())
    return log, peers.pivot(index='date',columns='code',values='relative_industry'), np.log(bench).diff()


def fit(history):
    betas=[]
    for width,minimum in ((60,50),(252,200)):
        q=history.iloc[-width:].dropna()
        if len(q)<minimum:
            return None
        x=np.column_stack([np.ones(len(q)),q[['market','industry']]])
        beta, _, rank, _=np.linalg.lstsq(x,q.stock,rcond=None)
        if rank<3:
            return None
        betas.append(beta[1:])
    return np.mean(betas,axis=0)


def scores(s):
    log, peers,m=series()
    dates=log.index
    results=[]
    for code,g in s.groupby('code'):
        if code not in log.columns or code not in peers.columns:
            continue
        source=pd.concat([log[code].rename('stock'),m.rename('market'),
                          peers[code].rename('industry')],axis=1).reindex(dates)
        for row in g.itertuples():
            i=dates.get_indexer([row.signal])[0]
            if i<291:
                continue
            current=source.iloc[i-39:i+1]
            if len(current.dropna())!=40:
                continue
            live=fit(source.iloc[i-251:i+1])
            fixed=fit(source.iloc[i-291:i-39])
            if live is None or fixed is None:
                continue
            a=current.stock-current[['market','industry']]@live
            b=current.stock-current[['market','industry']]@fixed
            results.append(dict(code=code,signal=row.signal,beta_market=live[0],beta_industry=live[1],
                                residual=a.iloc[20:].sum(),prior=a.iloc[:20].sum(),
                                prefit_residual=b.iloc[20:].sum(),
                                simple_relative=(current.stock-current.market-current.industry).iloc[20:].sum()))
    return s.merge(pd.DataFrame(results),on=['code','signal'],how='left',validate='one_to_one')


def compare(d):
    columns=['residual','prior','prefit_residual','simple_relative','ret20','turn20','relative_event_balance','circ_mv']
    q=d.dropna(subset=columns)
    rows=[]
    for (month,industry),g in q.groupby(['month','industry']):
        if len(g)<8 or g.forward_month.isna().any():
            continue
        a=g.residual.rank(pct=True)
        p=g.prior.rank(pct=True)
        turn=g.relative_event_balance.rank(pct=True)
        val=g.circ_mv.rank(pct=True)
        fit=np.column_stack([np.ones(len(g)),val,g.turn20.rank(pct=True)])
        spec={'raw':g.ret20,'peer_relative':g.simple_relative,'A20':g.residual,
              'A20_prefit':g.prefit_residual,'A_size_turn_neutral':a-fit@np.linalg.lstsq(fit,a,rcond=None)[0],
              'A_persistent':a+((a>.5)&(p>.5)).astype(int),
              'A_plus_turnover':(a+turn)/2,'low_turn':-g.turn20}
        y=g.forward_month
        for key,value in spec.items():
            sort=g.assign(factor=value).sort_values(['factor','code'],ascending=[False,True])
            pick=sort.head(2)
            rows.append(dict(month=str(month),industry=industry,state=g.state.iloc[0],factor=key,
                             n=len(g),high=pick.forward_month.mean(),baseline=y.mean(),
                             excess=pick.forward_month.mean()-y.mean(),
                             rank_ic=value.corr(y,method='spearman') if value.nunique()>1 else np.nan))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    d=scores(build())
    s=compare(d)
    assert s.groupby(['month','industry']).factor.nunique().eq(8).all()
    d.to_parquet(OUT/'个股A因子与覆盖.parquet',index=False)
    s.to_csv(OUT/'个股A同行业配对.csv',index=False,encoding='utf-8-sig')
    monthly=s.groupby(['month','state','factor'])[['high','baseline','excess','rank_ic']].mean().reset_index()
    monthly.to_csv(OUT/'个股A逐月对照.csv',index=False,encoding='utf-8-sig')
    print('valid',d.residual.notna().sum(),'total',len(d),'industry/months',s.industry.nunique(),s.month.nunique())
    print(monthly.groupby('factor')[['high','baseline','excess','rank_ic']].mean().round(4).to_string())


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
