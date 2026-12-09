"""Summarize paired cash-month theme tests in calendar-month blocks."""
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from research_cash_theme_confirmation import OUT, save


def block_range(monthly):
    if monthly.empty:
        return np.nan,np.nan,0
    dates=pd.PeriodIndex(monthly.index,freq='M')
    block=pd.Series(monthly.to_numpy()).groupby(dates.year*2+(dates.month>6)).agg(['sum','size'])
    if len(block)<3:
        return np.nan,np.nan,len(block)
    rng=np.random.default_rng(6967)
    sample=rng.integers(0,len(block),size=(10000,len(block)))
    s=block['sum'].to_numpy()[sample].sum(axis=1)/block['size'].to_numpy()[sample].sum(axis=1)
    lo,hi=np.quantile(s,[.025,.975])
    return lo,hi,len(block)


def main():
    x=pd.read_csv(OUT/'双本金逐信号独立账本.csv')
    # Each date must contain all paired rule, capital and fill scenarios.
    assert x.groupby(['scope','signal','h']).size().eq(12).all()
    results,monthly=[],[]
    for (scope,h,cap,bps),g in x.groupby(['scope','h','capital','bps']):
        values=g.groupby(['month','arm']).net.mean().unstack().sort_index()
        assert not values.isna().any().any()
        for mo,row in values.iterrows():
            monthly.append(dict(scope=scope,h=h,capital=cap,bps=bps,month=mo,**row.to_dict()))
        for label,mask in [('all',values.index.notna()),('pre2026',values.index<'2026-01'),
                           ('june',values.index>='2026-06'),
                           ('june_ex_jul_aug',(values.index>='2026-06')&
                            ~values.index.isin(['2026-07','2026-08']))]:
            a=values.loc[mask]
            delta=a.a_peer-a.a
            lo,hi,blocks=block_range(delta)
            results.append(dict(scope=scope,h=h,capital=cap,bps=bps,sample=label,months=len(a),
                                raw=a.raw.mean(),a=a.a.mean(),a_peer=a.a_peer.mean(),
                                peer_minus_a=delta.mean(),lo=lo,hi=hi,blocks=blocks,
                                peer_minus_raw=(a.a_peer-a.raw).mean(),
                                good_cash_months=int(a.a_peer.gt(0).sum()),
                                months_better_a=int(delta.gt(0).sum())))
    z=pd.DataFrame(results)
    save(z,'分层配对汇总.csv')
    save(monthly,'各月净收益对照.csv')
    fig,axes=plt.subplots(1,2,figsize=(10.8,4),layout='constrained',sharey=True)
    labels={'same':'Same-category breadth','same_change':'Same-category breadth change',
            'family':'Cross-category family breadth'}
    for ax,cap in zip(axes,(10000,100000),strict=True):
        arr=z.query("sample=='all' and bps==0 and capital==@cap")
        for row in arr.itertuples():
            if pd.notna(row.lo):
                ax.errorbar(row.h+{'same':-.35,'same_change':0,'family':.35}[row.scope],100*row.peer_minus_a,
                            yerr=[[100*(row.peer_minus_a-row.lo)],[100*(row.hi-row.peer_minus_a)]],
                            fmt='o',capsize=3,color={'same':'#277b89','same_change':'#bc7434','family':'#5c638e'}[row.scope],
                            label=labels[row.scope] if row.h==5 else None)
        ax.axhline(0,color='grey',lw=.8)
        ax.grid(axis='y',alpha=.2)
        ax.set(title=f'CNY {cap:,}',xticks=[5,10,20],xlabel='Holding sessions')
    axes[0].set_ylabel('Peer ranking minus A (percentage points)')
    axes[1].legend(frameon=False,fontsize=8)
    fig.savefig(OUT/'参与面增量对比.png',dpi=145)


if __name__=='__main__':
    main()
