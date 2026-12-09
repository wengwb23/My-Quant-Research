"""Compare gold sizing rules with the same sector exit overlay."""
import sys
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_exit_defense_combinations import ROOT, OUT as GRID, LIVE, FULL, BASE, DEFENSES
from validate_gold_budget_information import AVG, HALF

OUT=ROOT/'research/results/research_gold_budget_exit_controls_results'
RESTORE='动态限仓但三月满仓'


def main():
    global OUT
    downside='--downside' in sys.argv
    if downside:OUT=ROOT/'research/results/research_gold_downside_budget_results'
    m=pd.read_csv(OUT/'account_metrics.csv')
    original=pd.read_csv(GRID/'account_metrics.csv')
    original=original[original.exit_fraction.eq(1)&original.defense.isin([BASE,DEFENSES[2]])]
    all_m=pd.concat([m,original],ignore_index=True)
    keys=['pool','capital','account','fee_case']
    assert not all_m.duplicated(keys+['defense']).any()
    assert all_m.groupby(['pool','account','fee_case','defense']).capital.nunique().eq(2).all()
    peer=original[original.defense.eq(BASE)][keys+['net_return']].rename(columns={'net_return':'base_return'})
    p=all_m.merge(peer,on=keys,how='left',validate='many_to_one')
    p['increment']=p.net_return-p.base_return
    p.to_csv(OUT/'comparisons.csv',index=False)
    b=p[p.defense.eq(DEFENSES[2])][keys+['net_return']].rename(columns={'net_return':'dynamic_return'})
    c=p[p.defense.eq(RESTORE)].merge(b,on=keys,validate='one_to_one')
    c['march_cap_effect']=c.dynamic_return-c.net_return
    if not downside:c.to_csv(OUT/'march_counterfactual.csv',index=False)
    old=pd.read_parquet(GRID/'nav.parquet')
    nav=pd.concat([pd.read_parquet(OUT/'nav.parquet'),old[old.defense.isin([BASE,DEFENSES[2]])&old.exit_fraction.eq(1)]])
    nav=nav[nav.pool.eq(LIVE)&nav.account.eq('共同2020起连续')&nav.fee_case.eq('标准费用')]
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for col,capital in enumerate([10000,100000]):
        for name,g in nav[nav.capital.eq(capital)].groupby('defense'):
            v=g.sort_values('date').set_index('date').value
            axes[0,col].plot(v.index,v/capital-1,label=name)
            axes[1,col].plot(v.index,v/v.cummax().clip(lower=capital)-1,label=name)
        for row,label in enumerate(['累计净收益','逐日回撤']):
            ax=axes[row,col]
            ax.set_title(f'{capital:,}元 · {label}')
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
            ax.grid(alpha=.2)
        axes[0,col].legend(fontsize=8)
    fig.savefig(OUT/'nav_drawdown.png',dpi=150)
    plt.close(fig)
    z=p[p.account.isin(['2020至2025','共同2022至2025','近5年','近3年','近1年','2026年内','2026六月起'])].copy()
    cols=['pool','capital','account','fee_case','defense','net_return','increment','max_drawdown','sharpe']
    for name in ['net_return','increment','max_drawdown']:
        z[name]=z[name].map(lambda x:f'{x:.2%}')
    title='黄金下跌波动主导限仓检验' if downside else '黄金仓位与行业双弱退出联合检验'
    method=(
        '在原动态黄金限仓上，只对下跌主导的月份执行限仓。下跌占比为截至信号日20个有效日中，负收益平方和除以全部收益平方和。大于一半保留动态仓位，否则恢复满仓。缺失保留原动态仓位。20日沿用已有短期窗口，一半是正负贡献的机械分界。'
        if downside else
        f'仓位包括合格即满仓、原动态黄金限仓、{AVG}、{HALF}和动态限仓但2026年3月满仓。历史均仓只取每次信号前已知的原动态名义仓位均值，并仅对合格月份应用。恢复3月满仓用于检验单事件依赖，属于事后反事实。动态限仓以两窗口联合协方差估计得到的黄金和市场方差之比限制仓位。')
    report=[
        '# '+title,'',
        '所有版本沿用黄金合格月份及ETF代表，黄金参加条件为月末20日和60日复权收益均正，随后月初收盘配置。高广度A和周度双弱退出固定。仓位不同会改变现金、整手、佣金及后续本金，分别独立执行1万元和10万元。','',
        method,'',
        '主样本为实盘归档池，扩展为全目录动态池，行情冻结至2026-11-13。历史ETF及逐月覆盖见[归档覆盖](../compare_live_rule_gold_defense_results/monthly_coverage.csv)和[目录审计](../research_extended_price_history_results/catalog_audit.csv)。2010标记数据不足。现金不计息，单边佣金万五、最低5元，100份整手，期末市值计价。压力测试含双倍佣金和叠加延迟一日、双边15基点的买卖价格压力。','',
        z[cols].to_markdown(index=False,floatfmt='.3f'),'',
        '![净值和回撤](nav_drawdown.png)','',
        '完整逐年账户、年化、波动、夏普、Alpha/Beta、回撤修复和换手见 account_metrics.csv 与 comparisons.csv。'
    ]
    (OUT/(title+'.md')).write_text('\n'.join(report),encoding='utf-8')


if __name__=='__main__':
    main()
