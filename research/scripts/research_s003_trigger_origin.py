"""Trace which dividend benchmark drives the gate and separate ranking from the volume shock."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research_current_gold_defense import ROOT, plt
from research_s003_long_timer import ARCHIVE, EXPANDED, OUT as LONG, PROXY
from research_s003_product_attribution import market_inputs


OUT=ROOT/'research/results/research_s003_trigger_origin_results'
FULL,TOP,LEADER,LAG='全池','同期前两名','仅龙头','剔除最近5日后前两名'


def identify(pool, amounts):
    sessions=amounts.index
    rows=[]
    for (scope,signal),q in pool.groupby(['scope','signal'],sort=True):
        ranked=q.sort_values(['amount20','code'],ascending=[False,True]).copy()
        ranked['hit']=ranked.vol_ratio.between(1.2,2.)
        leader=ranked.iloc[0]
        runner=ranked.iloc[1] if len(ranked)>1 else None
        top_hit=bool(leader.hit)
        second_hit=bool(runner is not None and runner.hit)
        case=('前两名均触发' if top_hit and second_hit else '仅第一名触发' if top_hit else
              '仅第二名触发' if second_hit else '仅后排触发' if ranked.hit.any() else '全池未触发')
        loc=sessions.get_loc(signal)
        window=amounts.loc[sessions[loc-24:loc-4],ranked.code]
        # Current ranking includes the latest five sessions. Lagged ranking uses t-24 .. t-5.
        assert len(window)==20 and window.index[-1]==sessions[loc-5]
        lag_amount=window.mean().where(window.notna().all())
        ranked['lag_amount']=ranked.code.map(lag_amount)
        ready=ranked.lag_amount.notna().all()
        lag=ranked.sort_values(['lag_amount','code'],ascending=[False,True]).head(2)
        shortlist=ranked.head(2).code.tolist()
        lag_codes=lag.code.tolist() if ready else []
        rows.append(dict(scope=scope,signal=signal,n=len(q),code=leader.code,
                         second=None if runner is None else runner.code,source=case,
                         first_ratio=leader.vol_ratio,second_ratio=None if runner is None else runner.vol_ratio,
                         history_ready=ready,missing_history='|'.join(ranked.loc[ranked.lag_amount.isna(),'code']),
                         ranks_changed=ready and set(shortlist)!=set(lag_codes),
                         current_shortlist='|'.join(shortlist),lagged_shortlist='|'.join(lag_codes),
                         **{FULL:bool(ranked.hit.any()),TOP:top_hit or second_hit,LEADER:top_hit,
                            LAG:bool(lag.hit.any()) if ready else np.nan}))
    return pd.DataFrame(rows)


def summarize(ledger,latest):
    summary,by_origin=[],[]
    for (scope,cap),g in ledger.groupby(['scope','capital']):
        for label,start,end in [('全部',pd.Timestamp('2010-01-01'),latest),
                                ('2020以前',pd.Timestamp('2010-01-01'),pd.Timestamp('2019-12-31')),
                                ('2020起',pd.Timestamp('2020-01-01'),latest),
                                *((f'近{y}年',latest-pd.DateOffset(years=y),latest) for y in (5,3,1)),
                                ('2026六月起',pd.Timestamp('2026-06-01'),latest)]:
            z=g[g.entry.between(start,end)]
            if z.empty:
                continue
            cases=z.groupby('source').reference_net
            for state,s in cases:
                by_origin.append(dict(scope=scope,capital=cap,window=label,source=state,months=len(s),
                                      winners=s.gt(0).sum(),losers=s.lt(0).sum(),mean=s.mean(),net_sum=s.sum()))
            same=z[z.history_ready]
            for rule in (FULL,TOP,LEADER,LAG):
                take=same[rule].astype(bool)
                r=same.reference_net[take]
                delta=same.reference_net*(take.astype(int)-same[TOP].astype(int))
                hardest=delta.abs().idxmax() if not delta.empty else None
                summary.append(dict(scope=scope,capital=cap,window=label,rule=rule,months=len(same),
                                    entered=int(take.sum()),wins=int(r.gt(0).sum()),net_sum=r.sum(),
                                    vs_always=r.sum()-same.reference_net.sum(),vs_top2=delta.sum(),
                                    vs_top2_omit_largest=delta.sum()-delta.loc[hardest] if hardest is not None else np.nan))
    return pd.DataFrame(summary),pd.DataFrame(by_origin)


def main():
    OUT.mkdir(exist_ok=True)
    panel,_,calendar,latest,_,_=market_inputs()
    pool=pd.read_csv(LONG/'逐月红利指数代表.csv',parse_dates=['signal'])
    existing=pd.read_csv(LONG/'逐月同标的账本.csv',parse_dates=['signal','entry'])
    data=panel[panel.ts_code.isin(pool.code)][['date','ts_code','amount']]
    amounts=data.pivot(index='date',columns='ts_code',values='amount').reindex(calendar[calendar<=latest])
    origins=identify(pool,amounts)
    ledger=existing.merge(origins,on=['scope','signal','code'],validate='many_to_one')
    assert len(ledger)==len(existing) and ledger[FULL].eq(ledger.trigger).all()
    table,grouped=summarize(ledger,latest)
    origins.to_csv(OUT/'信号来源及流动性名单.csv',index=False,encoding='utf-8-sig')
    ledger.to_csv(OUT/'逐月信号及收益.csv',index=False,encoding='utf-8-sig')
    table.to_csv(OUT/'排名与窗口对照.csv',index=False,encoding='utf-8-sig')
    grouped.to_csv(OUT/'信号来源分组.csv',index=False,encoding='utf-8-sig')
    print(origins[~origins.history_ready].to_string(index=False),flush=True)
    print(table[(table.scope.eq(ARCHIVE)&table.window.isin(['全部','2026六月起']))|
                (table.scope.ne(ARCHIVE)&table.window.eq('全部'))].round(5).to_string(index=False),flush=True)
    print(grouped[grouped.window.eq('全部')].round(5).to_string(index=False),flush=True)
    hist=ledger[ledger.scope.eq(ARCHIVE)&ledger.capital.eq(10000)]
    figure,ax=plt.subplots(figsize=(11,4),layout='constrained')
    methods={'前两名均触发':'#32634d','仅第一名触发':'#558473','仅第二名触发':'#7a8a47',
             '仅后排触发':'#b86a55','全池未触发':'#a7adb4'}
    for state,color in methods.items():
        q=hist[hist.source.eq(state)]
        ax.bar(q.entry,100*q.reference_net,width=18,color=color,label=state)
    # English legends avoid relying on availability of CJK fonts in plotting runtimes.
    handles,_=ax.get_legend_handles_labels()
    ax.legend(handles,['Both top two','Leader only','Second only','Lower ranks only','No trigger'],
              frameon=False,ncol=3)
    ax.axhline(0,color='#555555',lw=.8)
    ax.set_ylabel('Leader monthly net return (%)')
    ax.grid(alpha=.18,axis='y')
    figure.savefig(OUT/'信号来源与龙头收益.png',dpi=140)
    plt.close(figure)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
