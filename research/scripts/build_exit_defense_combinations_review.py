"""Report the full grid, marginal effects and fixed-path sensitivity to 2020."""
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_exit_defense_combinations import OUT, DUAL, LIVE, FULL, BASE


def main():
    m=pd.read_csv(OUT/'account_metrics.csv')
    good=m[m.coverage.eq('complete')].copy()
    keys=['pool','defense','capital','account','fee_case']
    assert not m.duplicated(keys+['exit_fraction']).any()
    cols=['net_return','cagr','sharpe','max_drawdown','fees','turnover','rebalance_days']
    peers=good[good.exit_fraction.eq(0)][keys+cols]
    comparison=good.merge(peers,on=keys,suffixes=('','_no_exit'),validate='many_to_one')
    assert len(comparison)==len(good)
    for c in cols:
        comparison['delta_'+c]=comparison[c]-comparison[c+'_no_exit']
    comparison.to_csv(OUT/'matched_comparisons.csv',index=False)
    n=pd.read_parquet(OUT/'nav.parquet')
    b=pd.read_parquet(DUAL/'nav.parquet')
    b=b[b.execution.eq('严格调仓')&b.pool.isin([LIVE,FULL])&b.account.eq('共同2020起连续')&b.fee_case.eq('标准费用')]
    b=b.rename(columns={'rule':'defense'}).assign(exit_fraction=0.)
    rebuilt=n[n.exit_fraction.eq(0)][['pool','defense']].drop_duplicates()
    b=b.merge(rebuilt.assign(rebuilt=True),on=['pool','defense'],how='left')
    b=b[b.rebuilt.isna()].drop(columns='rebuilt')
    n=pd.concat([n,b],ignore_index=True)
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans']
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for col,capital in enumerate([10000,100000]):
        z=n[n.pool.eq(LIVE)&n.capital.eq(capital)&n.defense.eq(BASE)]
        for fraction,g in z.groupby('exit_fraction'):
            v=g.sort_values('date').set_index('date').value
            axes[0,col].plot(v.index,v/capital-1,label=f'退出 {fraction:.0%}')
            axes[1,col].plot(v.index,v/v.cummax().clip(lower=capital)-1,label=f'退出 {fraction:.0%}')
        for row,title in enumerate(['累计净收益','逐日回撤']):
            ax=axes[row,col];ax.set_title(f'{capital:,}元 · {title}');ax.legend();ax.grid(alpha=.2)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    fig.suptitle('实盘归档池 · 黄金现金的三种退出比例')
    fig.savefig(OUT/'gold_cash_exit_paths.png',dpi=150)
    plt.close(fig)
    yearly=[]
    for (pool,defense,capital),g in n.groupby(['pool','defense','capital']):
        v=g.pivot(index='date',columns='exit_fraction',values='value').sort_index()
        assert v.notna().all().all()
        for part in [.5,1.]:
            relative=np.log(v[part]/v[0.])
            delta=relative.diff()
            delta.iloc[0]=relative.iloc[0]
            years=delta.groupby(delta.index.year).sum()
            for year,value in years.items():
                yearly.append(dict(pool=pool,defense=defense,capital=capital,exit_fraction=part,year=year,relative_growth=np.expm1(value)))
            yearly.append(dict(pool=pool,defense=defense,capital=capital,exit_fraction=part,year='2021–2025路径',relative_growth=np.expm1(years.loc[2021:2025].sum())))
    y=pd.DataFrame(yearly)
    y.to_csv(OUT/'relative_wealth_by_year.csv',index=False)
    core=comparison[comparison.pool.eq(LIVE)&comparison.fee_case.eq('标准费用')&
                    comparison.account.isin(['2020至2025','2026年内','共同2022至2025'])]
    columns=['capital','defense','exit_fraction','account','net_return','sharpe','max_drawdown','delta_net_return']
    def display(frame):
        out=frame.copy()
        for name in ['net_return','max_drawdown','delta_net_return','relative_growth']:
            if name in out:out[name]=out[name].map(lambda v:f'{v:.2%}')
        return out.to_markdown(index=False,floatfmt='.2f')
    text=[
        '# 广度择势九组合检验','',
        '锁定原月度信号和行业权重，组合三种低广度防守与三种高广度月内退出比例。分档是事前指定的对照。周末确认双弱，下一交易日收盘成交。减半卖出触发时实际持仓的一半，向下按100份取整，计算式为100×⌊持仓份额/200⌋。卖出后现金计零利息，同月不回补。若达到下月计划日，以新月配置为准。','',
        '截至2026-11-13，实盘归档池和全目录动态池。后者沿用102个月的73只行业ETF代表、67个指数键、28类。归档池沿用83个月的68只行业ETF代表、62个原指数标识、28类。逐月规模、目录排除和历史可见资格见[原覆盖](../compare_live_rule_gold_defense_results/monthly_coverage.csv)及[目录审计](../research_extended_price_history_results/catalog_audit.csv)。2010区间保留数据不足。','',
        '本金1万元和10万元各自执行。标准费用为买卖万五、最低5元、研究口径ETF印花税0。附带双倍佣金、延迟一个交易日及买卖各15基点的不利成交组合。无退出对照复用已独立执行的同池账户。全卖黄金现金版逐账户核对已有终值。','',
        '全目录池的原低波档案与黄金现金版存在部分高广度目标差异，因此将这些高广度月份统一到黄金现金版的行业目标，并重算整组三档。该池原低波行表示对齐后的对照。实盘归档池以账户表 high_targets_harmonized 字段为准。','',
        '## 实盘归档池','',display(core[columns]),'',
        '## 成交压力及全目录对照','',
        display(comparison[comparison.account.eq('2020至2025')&((comparison.pool.eq(FULL)&comparison.fee_case.eq('标准费用'))|comparison.fee_case.str.startswith('双费_'))][['pool','fee_case']+columns]),'',
        '## 剔除2020的收益归因','',
        '以下保留原持仓与资金路径，截取2021—2025相对财富变化。独立新账户参考上表共同2022至2025及账户文件中的各年。','',
        display(y[y.year.eq('2021–2025路径')]),'',
        '![黄金现金三种退出比例](gold_cash_exit_paths.png)','',
        '全部区间及逐年双本金结果见 account_metrics.csv，包含年化、波动率、夏普、Alpha/Beta、回撤修复、换手和调仓。逐组同防守对照见 matched_comparisons.csv。行情在多轮研究中复用，组合结果属于历史检验。'
    ]
    (OUT/'广度择势九组合检验.md').write_text('\n'.join(text),encoding='utf-8')
    print(core[core.account.eq('2020至2025')][columns].to_string(index=False))


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
