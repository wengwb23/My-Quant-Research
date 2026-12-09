"""Paired comparison and factorial attribution from frozen cash accounts."""
import numpy as np
import pandas as pd
from research_exit_defense_combinations import OUT, DUAL, LIVE, FULL, BASE, DEFENSES

DEST=OUT/'gold_exit_vs_s001'
ORIGINAL=DEFENSES[0]


def main():
    DEST.mkdir(exist_ok=True)
    keys=['pool','capital','account','fee_case']
    m=pd.read_csv(OUT/'account_metrics.csv')
    m=m[m.defense.isin([ORIGINAL,BASE])&m.exit_fraction.isin([0,1])]
    metrics=['net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','recovery',
             'recovery_trading_days','turnover','rebalance_days','fees']
    tables=[]
    for (pool,capital,account,fee),g in m.groupby(keys):
        if len(g)!=4 or g.coverage.nunique()!=1:
            continue
        row=dict(pool=pool,capital=capital,account=account,fee_case=fee,coverage=g.coverage.iloc[0])
        for (defense,exit_fraction),name in zip([(ORIGINAL,0),(ORIGINAL,1),(BASE,0),(BASE,1)],
                                                ['s001','s001_exit','gold','gold_exit']):
            v=g[g.defense.eq(defense)&g.exit_fraction.eq(exit_fraction)].iloc[0]
            for metric in metrics:row[f'{name}_{metric}']=v[metric]
        tables.append(row)
    account=pd.DataFrame(tables)
    account['net_increment']=account.gold_exit_net_return-account.s001_net_return
    account.to_csv(DEST/'paired_accounts.csv',index=False)
    n=pd.read_parquet(OUT/'nav.parquet')
    b=pd.read_parquet(DUAL/'nav.parquet')
    b=b[b.execution.eq('严格调仓')&b.pool.isin([LIVE,FULL])&
        b.account.eq('共同2020起连续')&b.fee_case.eq('标准费用')]
    b=b.rename(columns={'rule':'defense'}).assign(exit_fraction=0)
    rebuilt=n[n.exit_fraction.eq(0)][['pool','defense']].drop_duplicates()
    b=b.merge(rebuilt.assign(rebuilt=True),on=['pool','defense'],how='left')
    n=pd.concat([n,b[b.rebuilt.isna()]],ignore_index=True)
    n=n[n.defense.isin([ORIGINAL,BASE])&n.exit_fraction.isin([0,1])]
    rng=np.random.default_rng(20261128)
    attr=[]; estimates=[]
    for (pool,capital),g in n.groupby(['pool','capital']):
        v=g.pivot(index='date',columns=['defense','exit_fraction'],values='value').sort_index()
        assert v.notna().all().all()
        log=np.log(v/capital)
        daily=log.diff()
        daily.iloc[0]=log.iloc[0]
        monthly=daily.resample('ME').sum()
        s0,s1,g0,g1=[monthly[k] for k in [(ORIGINAL,0),(ORIGINAL,1),(BASE,0),(BASE,1)]]
        effects=pd.DataFrame({'total':g1-s0,'defense':((g0-s0)+(g1-s1))/2,
                              'exit':((s1-s0)+(g1-g0))/2,
                              'interaction':(g1-g0)-(s1-s0)})
        assert np.allclose(effects.total,effects.defense+effects.exit)
        for label,h in [('2020–2025',effects.loc[:'2025']),('2021–2025',effects.loc['2021':'2025']),
                        ('2026',effects.loc['2026':])]:
            attr.append(dict(pool=pool,capital=capital,period=label,**h.sum().to_dict()))
            if label=='2026':continue
            for block in (3,6,12):
                values=h.total.to_numpy()
                starts=rng.integers(len(values),size=(4999,int(np.ceil(len(values)/block))))
                idx=((starts[...,None]+np.arange(block))%len(values)).reshape(4999,-1)[:,:len(values)]
                lo,hi=np.quantile(np.expm1(12*values[idx].mean(axis=1)),[.025,.975])
                estimates.append(dict(pool=pool,capital=capital,period=label,block=block,
                                      annual_relative=np.expm1(12*values.mean()),lower=lo,upper=hi))
    pd.DataFrame(attr).to_csv(DEST/'factorial_log_attribution.csv',index=False)
    pd.DataFrame(estimates).to_csv(DEST/'conditional_block_intervals.csv',index=False)


if __name__=='__main__':
    main()
