"""Attribute exclusions from the archived, funded exit rule."""
import numpy as np
import pandas as pd
from research_exit_defense_combinations import ROOT, LIVE, FAST

OUT=ROOT/'research/results/research_exit_shape_gate_results'


def main():
    gates=pd.read_csv(OUT/'gate_audit.csv')
    keys=['pool','monthly_entry','signal','entry','code']
    sales=pd.read_csv(FAST/'matched_exit_events.csv')
    sales=sales[sales.pool.eq(LIVE)&sales.status.eq('complete')]
    e=sales.merge(gates[keys+['gate','market_median','loss_concentration']],on=keys,
                  validate='many_to_one',how='left')
    assert e.gate.notna().all()
    e['reason']=np.select([
        e.gate,
        e.market_median.lt(0)&e.loss_concentration.le(.5),
        e.market_median.lt(0),
        e.loss_concentration.le(.5)],
        ['通过','市场转弱且跌幅分散','仅市场转弱','仅跌幅分散'],default='特征缺失')
    e.to_csv(OUT/'funded_exit_attribution.csv',index=False)
    for group,name in [
        (['capital','reason'],'exclusions_by_reason'),
        (['capital','year','gate'],'exclusions_by_year')
    ]:
        e.groupby(group).early_exit_advantage_cny.agg(
            exits='size',helpful=lambda x:x.gt(0).sum(),net='sum',
            avoided_losses=lambda x:x.clip(lower=0).sum(),
            missed_rallies=lambda x:-x.clip(upper=0).sum()
        ).to_csv(OUT/(name+'.csv'))
    excluded=e[~e.gate].sort_values(['capital','early_exit_advantage_cny'],ascending=[True,False])
    excluded['rank']=excluded.groupby('capital').cumcount()+1
    excluded.to_csv(OUT/'excluded_exit_ranking.csv',index=False)


if __name__=='__main__':
    main()
