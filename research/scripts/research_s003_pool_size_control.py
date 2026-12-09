"""Separate the red timing gate from growth in available dividend benchmarks."""
import numpy as np
import pandas as pd

from research_current_gold_defense import ROOT, plt
from research_s003_long_timer import ARCHIVE, EXPANDED, OUT as LONG, PROXY


OUT=ROOT/'research/results/research_s003_pool_size_control_results'


def outcome(ledger,pool):
    pool=pool.sort_values(['scope','signal','amount20','code'],ascending=[True,True,False,True]).copy()
    pool['in_band']=pool.vol_ratio.between(1.2,2.0)
    pool['rank']=pool.groupby(['scope','signal']).cumcount()+1
    quality=pool.groupby(['scope','signal']).agg(n=('code','size'),k=('in_band','sum'))
    top=pool[pool['rank'].le(2)].groupby(['scope','signal']).in_band.any()
    quality['top2']=top
    remaining=quality.n-quality.k
    quality['random2']=1-(remaining*(remaining-1))/(quality.n*(quality.n-1)).where(quality.n.ge(2))
    result=ledger.merge(quality.reset_index(),on=['scope','signal'],validate='many_to_one')
    assert len(result)==len(ledger) and (result.n==result.indexes).all() and (result.k.gt(0)==result.trigger).all()
    result['era']=np.where(result.entry.dt.year<2020,'2020以前','2020起')
    result['size_band']=np.ceil(np.log2(result.n)).astype(int)
    result['top2_net']=np.where(result.n.ge(2),result.reference_net*result.top2,np.nan)
    result['random2_net']=result.reference_net*result.random2
    return result


def summarize(ledger):
    rows,placebo=[],[]
    latest=pd.read_parquet(LONG/'20261202_ETF核验行情.parquet',columns=['date']).date.max()
    windows={f'近{n}年':latest-pd.DateOffset(years=n) for n in (5,3,1)}
    windows['2026六月起']=pd.Timestamp('2026-06-01')
    trials=12000
    for (scope,cap),z in ledger.groupby(['scope','capital']):
        segments=[('全部',z),*z.groupby('era'),*((name,z[z.entry.ge(start)]) for name,start in windows.items())]
        for label,r in segments:
            common=r[r.n.ge(2)]
            for gate,column in [('全池','gate_net'),('前两名','top2_net'),('随机两只期望','random2_net')]:
                sample=common
                values=sample[column]
                diff=values-sample.reference_net
                rows.append(dict(scope=scope,capital=cap,era=label,rule=gate,months=len(sample),
                                 trigger_rate=(sample.trigger.mean() if gate=='全池' else sample.top2.mean()
                                               if gate=='前两名' else sample.random2.mean()),
                                 gate_sum=values.sum(),always_sum=sample.reference_net.sum(),
                                 difference=diff.sum(),
                                 omit_largest=diff.sum()-diff.loc[diff.abs().idxmax()] if len(diff) else np.nan))

            for gate, sample, selector in [('全池',r,'trigger'),('前两名在原触发内',common[common.trigger],'top2')]:
                for method, keys in [('同年代与池规模带',['era','size_band']),('同年代与精确池规模',['era','n'])]:
                    rng=np.random.default_rng(20261202)
                    draws=np.zeros(trials)
                    movable=0
                    for _,group in sample.groupby(keys):
                        arr=group.reference_net.to_numpy()
                        count=int(group[selector].sum())
                        if 0<count<len(group):
                            movable+=len(group)
                            index=rng.random((trials,len(group))).argpartition(count-1,axis=1)[:,:count]
                            draws+=arr[index].sum(axis=1)
                        elif count:
                            draws+=arr.sum()
                    observed=sample.loc[sample[selector],'reference_net'].sum()
                    placebo.append(dict(scope=scope,capital=cap,era=label,gate=gate,method=method,
                                        months=len(sample),movable=movable,selected=int(sample[selector].sum()),
                                        observed=observed,placebo_median=np.median(draws),
                                        p_upper=(1+(draws>=observed-1e-12).sum())/(trials+1),
                                        q05=np.quantile(draws,.05),q95=np.quantile(draws,.95)))
    return pd.DataFrame(rows),pd.DataFrame(placebo)


def main():
    OUT.mkdir(exist_ok=True)
    ledger=pd.read_csv(LONG/'逐月同标的账本.csv',parse_dates=['signal','entry']).dropna(subset=['capital'])
    pool=pd.read_csv(LONG/'逐月红利指数代表.csv',parse_dates=['signal'])
    evidence=outcome(ledger,pool)
    table,placebo=summarize(evidence)
    evidence.to_csv(OUT/'逐月触发与同标的收益.csv',index=False,encoding='utf-8-sig')
    evidence[evidence.trigger&evidence.n.ge(2)&~evidence.top2].to_csv(
        OUT/'只后排触发的月份.csv',index=False,encoding='utf-8-sig')
    table.to_csv(OUT/'固定两个基准对照.csv',index=False,encoding='utf-8-sig')
    placebo.to_csv(OUT/'匹配次数置换.csv',index=False,encoding='utf-8-sig')
    figure,axes=plt.subplots(1,2,figsize=(11,3.8),layout='constrained',sharey=True)
    groups=(ARCHIVE,EXPANDED,PROXY)
    for ax,(cap,r) in zip(axes,table[table.era.eq('全部')].groupby('capital'),strict=True):
        x=np.arange(len(groups))
        for n,(gate,label) in enumerate([('全池','All benchmarks'),('前两名','Top 2 by turnover'),
                                        ('随机两只期望','Random 2 expectation')]):
            q=r[r.rule.eq(gate)].set_index('scope').reindex(groups)
            ax.bar(x+(n-1)*.25,q.difference*100,width=.24,label=label)
        ax.set_xticks(x,['Archived','Extended ETF','Fixed indexes'])
        ax.axhline(0,color='#666666',linewidth=.8)
        ax.set_title(f'CNY {int(cap):,}')
    axes[0].set_ylabel('Monthly return gap vs. every cash month (pp)')
    axes[0].legend(frameon=False,fontsize=8)
    figure.savefig(OUT/'固定池宽度对照.png',dpi=140)
    plt.close(figure)
    print(table.round(4).to_string(index=False))
    print(placebo.round(4).to_string(index=False))


if __name__=='__main__':
    main()
