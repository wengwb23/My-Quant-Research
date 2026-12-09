"""Summarize paired partial-allocation accounts and their equity paths."""
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_leader_sleeves import OUT, PRIOR, LIVE, FULL, BASE

def main():
    m=pd.read_csv(OUT/'account_metrics.csv')
    n=pd.read_parquet(OUT/'nav.parquet')
    tr=pd.read_parquet(OUT/'trades.parquet')
    trades=tr.groupby('pool').code.nunique().rename('图示账户实际成交ETF数').reset_index()
    audit=pd.read_csv(OUT/'entry_audit.csv')
    matched=audit[audit.pool.eq(FULL)].runner_up.notna().sum()
    base=pd.read_parquet(PRIOR/'nav.parquet')
    n=pd.concat([n,base[base.rule.eq(BASE)&base.pool.isin([LIVE,FULL])&base.fee_case.eq('标准费用')]])
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    fig_dd,axes_dd=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for i,pool in enumerate([LIVE,FULL]):
        for j,capital in enumerate([10000,100000]):
            z=n[n.pool.eq(pool)&n.capital.eq(capital)&n.account.eq('共同2020起连续')]
            for rule,g in z.groupby('rule'):
                if rule not in [BASE,'行业10%','行业20%']:continue
                v=g.sort_values('date').set_index('date').value
                axes[i,j].plot(v.index,v/capital-1,label=rule)
                axes_dd[i,j].plot(v.index,v/v.cummax().clip(lower=capital)-1,label=rule)
            for ax in [axes[i,j],axes_dd[i,j]]:
                ax.set_title(f'{pool} · {capital:,}元')
                ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
                ax.grid(alpha=.2);ax.legend()
    fig.savefig(OUT/'nav.png',dpi=150)
    fig_dd.savefig(OUT/'drawdown.png',dpi=150)
    z=m[m.account.isin(['2020至2025','2026六月起','近5年','近3年','近1年']) & m.fee_case.eq('标准费用')].copy()
    for c in ['net_return','baseline_return','increment','max_drawdown']:
        z[c]=z[c].map(lambda v:f'{v:.2%}')
    report=[
        '# 低广度行业小仓位检验','',
        '全目录池2020—2025年，10%和20%仓位均降低了累计净收益。2026年6月起，两者有小幅正收益，去掉6月入场后20%方案转负。55次可配对事件构成的比较中，第一名方案在2020—2025年分别落后第二名17.39和18.53个百分点。排名、权益敞口与交易摩擦均需纳入判断。','',
        '行情冻结至2026-11-13。沿用历史月度行业代表和连续两周快慢同强信号。高广度的原五只行业仓位按月执行。低广度行业入场使用10%或20%，剩余目标按原月初黄金或现金配置，退出时恢复原防守比例。相邻交易日收盘执行。','',
        '全目录配对使用同次合格的下一名行业，统一20%名义仓位与原第一名退出日期。没有替代行业的事件在两个配对账户中共同略过。该比较衡量排名差异，并允许实际整手、波动和行业风险有差别。跳过六月的账户删除2026年6月整段月内操作，后续信号照常。','',
        f'全目录共{matched}次可配对入场。图示账户实际成交覆盖如下。','',trades.to_markdown(index=False),'',
        '原目录1870只，1848只有报价文件，673属行业研究候选。全目录档案覆盖73只历史行业代表、67个指数键、28类及102个月，实盘归档池覆盖68只代表、62个原指数标识、28类及83个月。逐月池规模及排除原因承接[历史覆盖](../research_extended_price_history_results/monthly_coverage.csv)和[资格审计](../research_extended_price_history_results/catalog_audit.csv)。本轮集中检验这两个主池，2010请求保留不足状态。','',
        '本金1万元和10万元分别计算整手、实际现金和佣金。标准每笔万五、最低5元，ETF研究口径印花税0。压力包括双倍佣金及叠加延迟一日、双边15基点。账户明细包含年化、波动、夏普、Alpha、Beta、回撤修复、换手、实际调仓、起止日期和首笔成交。现金计零利息，历史国债利率用于风险指标。','',
        z[['pool','rule','capital','account','net_return','baseline_return','increment','max_drawdown']].to_markdown(index=False),'',
        '![累计扣费收益](nav.png)','',
        '![账户回撤](drawdown.png)','',
        '账户明细见 account_metrics.csv，信号和配对行业见 entry_audit.csv。样本沿用旧历史。'
    ]
    (OUT/'低广度行业小仓位检验.md').write_text('\n'.join(report),encoding='utf-8')

if __name__=='__main__':
    main()
