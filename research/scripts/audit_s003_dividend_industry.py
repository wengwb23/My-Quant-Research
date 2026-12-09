"""Decompose the two dividend index exposures using dated weight snapshots."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research_current_gold_defense import ROOT,plt
from research_s003_dividend_diversification import load_data
from research_s003_product_attribution import OUT as ATTR, pool_files
from tools.download_s003_dividend_index_weights import OUT as SOURCE


OUT=ROOT/'research/results/research_s003_dividend_industry_results'
INDEX={'SH':'000015.SH','LV':'H30269.CSI'}
ETF={'SH':'510880.SH','LV':'512890.SH'}


def dated_weights(weights, day):
    cutoff=day.to_period('M').start_time
    selected={}
    for label,code in INDEX.items():
        w=weights[weights.index_code.eq(code)&weights.date.lt(cutoff)]
        snapshot=w.date.max()
        q=w[w.date.eq(snapshot)].set_index('con_code').weight
        if len(q)!=50 or not 98<=q.sum()<=102 or (day-snapshot).days>70:
            return None
        selected[label]=(snapshot,q/q.sum())
    return selected


def stocks_and_industry(codes):
    path=ROOT/'data/a_share_store/latest.json'
    bars=ROOT/json.loads(path.read_text(encoding='utf8'))['tables']['bars']
    fields=['date','ts_code','close','adj_factor']
    frames=[pd.read_parquet(file,columns=fields,filters=[('ts_code','in',sorted(codes))])
            for file in sorted(bars.rglob('part.parquet'))]
    frames.extend(pd.read_parquet(file,columns=fields) for file in sorted((SOURCE/'stock_marks').glob('*.parquet')))
    p=pd.concat(frames,ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
    p['price']=(p.close*p.adj_factor).where(p.close.gt(0)&p.adj_factor.gt(0))
    close=p.pivot(index='date',columns='ts_code',values='price').sort_index()
    industry=pd.read_parquet(ROOT/'data/industry/membership_history.parquet')
    for col in ('in_date','out_date'):
        industry[col]=pd.to_datetime(industry[col].astype('string'),errors='coerce')
    return close,industry


def industry_at(industry, day, codes):
    h=industry[industry.ts_code.isin(codes)&industry.in_date.le(day)&
               (industry.out_date.isna()|industry.out_date.gt(day))]
    return h.sort_values('in_date').drop_duplicates('ts_code',keep='last').set_index('ts_code').l1_name


def split_return(held, prices, start, end):
    if end>prices.index.max() or start<prices.index.min():
        return None
    p=prices.reindex(index=[start,end],columns=held.index)
    returns=p.iloc[-1]/p.iloc[0]-1
    coverage={name:held.loc[returns.notna(),name].sum() for name in INDEX}
    if min(coverage.values())<.95:
        return None
    weight=held.loc[returns.notna(),list(INDEX)].copy()
    weight=weight/weight.sum()
    weight['industry']=held.industry
    contribution=weight[list(INDEX)].mul(returns,axis=0)
    contribution['industry']=weight.industry
    sectors=weight.groupby('industry')[list(INDEX)].sum()
    u=contribution.groupby('industry')[list(INDEX)].sum().div(sectors.where(sectors.gt(0)))
    for name,other in (('SH','LV'),('LV','SH')):
        u[name]=u[name].fillna(u[other])
    industry_effect=(sectors.LV-sectors.SH)*(u.LV+u.SH)/2
    stock_effect=(sectors.LV+sectors.SH)*(u.LV-u.SH)/2
    total=contribution.LV.sum()-contribution.SH.sum()
    assert np.isclose(total,industry_effect.sum()+stock_effect.sum())
    return dict(coverage_sh=coverage['SH'],coverage_lv=coverage['LV'],
                explained_gap=total,industry_effect=industry_effect.sum(),stock_effect=stock_effect.sum()),industry_effect,stock_effect


def main():
    OUT.mkdir(exist_ok=True)
    files=[f for f in sorted(SOURCE.glob('*.parquet')) if f.name.startswith(tuple(INDEX.values()))]
    weights=pd.concat([pd.read_parquet(f) for f in files],ignore_index=True)
    weights['date']=pd.to_datetime(weights.trade_date.astype(str),format='%Y%m%d')
    samples=pd.read_csv(ATTR/'同日配对收益.csv',parse_dates=['signal','entry','end']).query("kind=='cross'")
    _,base,_,_,latest=load_data()
    signal_dates=sorted(set(samples.signal)|{pd.Timestamp('2026-11-30')})
    dates=pd.DatetimeIndex(sorted(base.date.unique()))
    stocks,industry=stocks_and_industry(set(weights.con_code))
    marks=stocks.reindex(dates[dates<=stocks.index.max()]).ffill(limit=5)
    fund=pd.concat([*pool_files(set(ETF.values())),base],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last')
    fund=fund[fund.ts_code.isin(ETF.values())].pivot(index='date',columns='ts_code',values='adj_close')
    exposure,sectors,results,contributions=[],[],[],[]
    for day in signal_dates:
        snaps=dated_weights(weights,day)
        if snaps is None:
            exposure.append(dict(signal=day,status='权重缺口'))
            continue
        h=pd.concat({k:v[1] for k,v in snaps.items()},axis=1).fillna(0)
        h['industry']=industry_at(industry,day,h.index).reindex(h.index).fillna('行业未知')
        inc=h.groupby('industry')[list(INDEX)].sum()
        exposure.append(dict(signal=day,status='可用',sh_snapshot=snaps['SH'][0],lv_snapshot=snaps['LV'][0],
                             common=int((h.SH.gt(0)&h.LV.gt(0)).sum()),overlap=h[['SH','LV']].min(axis=1).sum(),
                             unknown_sh=inc.at['行业未知','SH'] if '行业未知' in inc.index else 0.,
                             unknown_lv=inc.at['行业未知','LV'] if '行业未知' in inc.index else 0.))
        sectors.extend(dict(signal=day,industry=k,sh=v.SH,lv=v.LV,diff=v.LV-v.SH) for k,v in inc.iterrows())
        record=samples[samples.signal.eq(day)]
        if record.empty:
            continue
        entry,end=record.iloc[0][['entry','end']]
        prev=dates[dates.get_loc(day)-20]
        realized=split_return(h,marks,entry,end)
        prior=split_return(h,marks,prev,day)
        if realized is None or prior is None:
            results.append(dict(signal=day,status='价格覆盖不足',entry=entry,end=end))
            continue
        pair=fund.loc[end]/fund.loc[entry]-1
        outcome=pair[ETF['LV']]-pair[ETF['SH']]
        stats,a,b=realized
        results.append(dict(signal=day,status='可用',entry=entry,end=end,observed_etf_gap=outcome,
                            previous_industry_effect=prior[0]['industry_effect'],**stats))
        contributions.extend(dict(signal=day,industry=k,industry_effect=a[k],stock_effect=b[k]) for k in a.index)
    pd.DataFrame(exposure).to_csv(OUT/'成分重合及覆盖.csv',index=False,encoding='utf-8-sig')
    weight=pd.DataFrame(sectors)
    weight.to_csv(OUT/'指数逐期行业权重.csv',index=False,encoding='utf-8-sig')
    gap=pd.DataFrame(results)
    gap.to_csv(OUT/'持有期收益差分解.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(contributions).to_csv(OUT/'持有期逐行业贡献.csv',index=False,encoding='utf-8-sig')
    g=gap[gap.status.eq('可用')].copy()
    print('cutoff',latest.date(),'stock bars',stocks.index.max(),'weights',weights.index_code.value_counts().to_dict(),flush=True)
    print(g[['signal','observed_etf_gap','industry_effect','stock_effect','previous_industry_effect']].to_string(index=False),flush=True)
    print('correlations',g[['observed_etf_gap','industry_effect','explained_gap','previous_industry_effect']].corr().iloc[0].to_dict(),flush=True)
    print('prior sign',int((g.observed_etf_gap*g.previous_industry_effect>0).sum()),len(g),flush=True)
    print(weight[weight.signal.eq(weight.signal.max())].sort_values('diff',key=abs,ascending=False).head(8).to_string(index=False),flush=True)
    fig,ax=plt.subplots(figsize=(11,4.8),layout='constrained')
    g=g.set_index('signal')
    ax.plot(g.observed_etf_gap*100,marker='o',label='ETF spread')
    ax.plot(g.industry_effect*100,marker='o',label='Industry allocation')
    ax.plot(g.explained_gap*100,label='Frozen constituent proxy',alpha=.75)
    ax.axhline(0,color='grey',lw=.7)
    ax.set_ylabel('Low volatility minus SSE dividend (pp)')
    ax.legend(frameon=False)
    fig.savefig(OUT/'持有期差异分解.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
