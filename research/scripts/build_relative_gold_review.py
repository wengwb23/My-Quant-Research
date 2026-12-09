"""Compare relative-gold candidates against their frozen controls."""
import sys
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_exit_defense_combinations import ROOT, OUT as GRID, PREV, DUAL, LIVE, FULL, BASE

OUT=ROOT/'research/results/research_relative_gold_results'


def main():
    keys=['pool','capital','account','fee_case']
    m=pd.read_csv(OUT/'account_metrics.csv')
    blend=ROOT/'research/results/research_gold_low_blend_results'
    m=pd.concat([m,pd.read_csv(blend/'account_metrics.csv')],ignore_index=True)
    b=pd.read_csv(GRID/'account_metrics.csv')
    b=b[b.exit_fraction.eq(1)&b.defense.isin([BASE,'原广度择势','仅黄金风险限仓'])]
    p=pd.concat([m,b],ignore_index=True)
    assert not p.duplicated(keys+['defense']).any()
    baseline=b[b.defense.eq(BASE)][keys+['net_return','max_drawdown']].rename(
        columns={'net_return':'base_return','max_drawdown':'base_drawdown'})
    p=p.merge(baseline,on=keys,how='left',validate='many_to_one')
    p['increment_vs_gold']=p.net_return-p.base_return
    p.to_csv(OUT/'comparisons.csv',index=False)
    nav=pd.concat([pd.read_parquet(path/'nav.parquet') for path in [GRID,OUT,blend]],ignore_index=True)
    nav=nav[nav.pool.eq(LIVE)&nav.exit_fraction.eq(1)&nav.account.eq('共同2020起连续')&nav.fee_case.eq('标准费用')]
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans']
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for col,capital in enumerate([10000,100000]):
        for defense,g in nav[nav.capital.eq(capital)].groupby('defense'):
            v=g.sort_values('date').set_index('date').value
            axes[0,col].plot(v.index,v/capital-1,label=defense)
            axes[1,col].plot(v.index,v/v.cummax().clip(lower=capital)-1,label=defense)
        for row,label in enumerate(['累计净收益','最大回撤路径']):
            axes[row,col].set_title(f'{capital:,}元 · {label}')
            axes[row,col].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
            axes[row,col].grid(alpha=.2)
        axes[0,col].legend(fontsize=7)
    fig.savefig(OUT/'nav_and_drawdown.png',dpi=150)
    plt.close(fig)
    audit=pd.read_csv(OUT/'signal_audit.csv',parse_dates=['entry'])
    coverage=audit.groupby('pool').agg(low_months=('entry','size'),original_gold=('original_gold','sum'),
                                     relative_gold=('switch','sum'),rebuilt_low=('reconstructed_low','sum'))
    coverage.to_csv(OUT/'low_state_coverage.csv')
    periods=['2020至2025','共同2022至2025','近5年','近3年','近1年','2026年内','2026六月起']
    z=p[p.pool.eq(LIVE)&p.account.isin(periods)&p.fee_case.eq('标准费用')].copy()
    def table(frame,columns):
        frame=frame[columns].copy()
        for c in ['net_return','max_drawdown','increment_vs_gold']:
            if c in frame:frame[c]=frame[c].map(lambda x:f'{x:.2%}')
        return frame.to_markdown(index=False,floatfmt='.3f')
    cols=['capital','defense','account','net_return','max_drawdown','sharpe','increment_vs_gold']
    report=[
        '# 低广度黄金与低波相对强弱回测','',
        '固定高广度A选仓、配权及周度双弱退出。低广度月先沿用黄金代表及原20/60日双正门槛，再检查黄金过去20日复权收益是否严格高于同一信号日五只拟持低波ETF的等权区间收益。低波参照为用当时可见名单回看过去20日表现。两种未通过处理分别为持低波与持现金。未为2026反转寻优门槛。','',
        '另加集中度对照：原黄金双正时持50%黄金及50%原低波行业篮子，黄金不合格时持现金。黄金限仓为既有动态风险规则。原广度择势行在本报告表示保留原低波并叠加双弱退出，各行的周退出一致。50/50是研究对照比例。','',
        '两池采用共同的2026-11-13行情截止。实盘归档使用原历史低波名单，全目录档案缺少低波目标或原分支不同的月份按当期代表20日波动率重建。实际低广度计数见下表。行业代表覆盖与排除沿用[历史覆盖](../compare_live_rule_gold_defense_results/monthly_coverage.csv)和[目录审计](../research_extended_price_history_results/catalog_audit.csv)。2010请求保留不足状态。','',
        coverage.to_markdown(),'',
        '按1万元和10万元独立复算整手、费用、现金和分红。标准费用双边万五、最低5元，ETF印花税0。次月首个交易日收盘配置，期末市值计价。压力为双倍佣金，或叠加推迟一交易日及双边15基点不利成交。','',
        '## 实盘归档池标准费用','',table(z,cols),'',
        '## 同池压力与全目录共同对照','',
        table(p[p.account.isin(['2020至2025','2026年内'])&(
            p.fee_case.str.startswith('双费_')|(p.pool.eq(FULL)&p.fee_case.eq('标准费用')))],
              ['pool','fee_case']+cols),'',
        '![净值与回撤](nav_and_drawdown.png)','',
        '完整账户文件保留所有区间、逐年、双本金、费用情景以及年化、波动、夏普、Alpha/Beta、回撤修复和换手。行情沿用已探索历史。'
    ]
    (OUT/'黄金相对低波强弱回测.md').write_text('\n'.join(report),encoding='utf-8')
    print(z[z.account.isin(['2020至2025','2026年内','2026六月起'])][cols].to_string(index=False))


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
