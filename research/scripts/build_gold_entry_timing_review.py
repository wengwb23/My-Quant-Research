"""Report delayed gold entry against the original monthly account."""
import sys
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_exit_defense_combinations import ROOT, OUT as GRID, PREV, LIVE, FULL, BASE
from validate_gold_budget_information import STORE

OUT=ROOT/'research/results/research_gold_entry_timing_results'


def main():
    global OUT
    exit_test='--exit' in sys.argv
    if exit_test:OUT=ROOT/'research/results/research_gold_exit_timing_results'
    keys=['pool','capital','account','fee_case']
    m=pd.read_csv(OUT/'account_metrics.csv')
    b=pd.read_csv(GRID/'account_metrics.csv')
    b=b[b.defense.eq(BASE)&b.exit_fraction.eq(1)]
    assert not m.duplicated(keys+['defense']).any()
    assert m.groupby(['pool','account','fee_case','defense']).capital.nunique().eq(2).all()
    p=m.merge(b[keys+['net_return','max_drawdown']].rename(columns={
        'net_return':'baseline_return','max_drawdown':'baseline_drawdown'}),on=keys,validate='many_to_one')
    p['increment']=p.net_return-p.baseline_return
    p.to_csv(OUT/'comparisons.csv',index=False)
    a=pd.read_csv(OUT/'signal_audit.csv',parse_dates=['monthly_entry','signal','entry'])
    targets=pd.read_parquet(PREV/'targets.parquet')
    targets=targets[targets.rule.eq(BASE)]
    path={}
    rows=[]
    for ev in a.itertuples():
        q=path.setdefault(ev.code,pd.read_parquet(STORE/f'daily/{ev.code}.parquet').set_index('date').adj_close) if ev.code not in path else path[ev.code]
        exit_day=targets.loc[targets.pool.eq(ev.pool)&targets.entry.gt(ev.monthly_entry),'entry'].min()
        if pd.isna(exit_day) or exit_day not in q.index:continue
        immediate=q.at[exit_day]/q.at[ev.monthly_entry]-1
        if exit_test:
            delayed=q.at[ev.entry]/q.at[ev.monthly_entry]-1 if pd.notna(ev.entry) else immediate
        else:
            delayed=q.at[exit_day]/q.at[ev.entry]-1 if pd.notna(ev.entry) else 0.
        rows.append(dict(pool=ev.pool,rule=ev.rule,month=ev.monthly_entry,entry=ev.entry,exit=exit_day,
                         immediate=immediate,delayed=delayed,delay_difference=delayed-immediate))
    isolated=pd.DataFrame(rows)
    isolated.to_csv(OUT/'gold_month_path_comparison.csv',index=False)
    nav=pd.concat([pd.read_parquet(OUT/'nav.parquet'),pd.read_parquet(GRID/'nav.parquet')])
    nav=nav[nav.pool.eq(LIVE)&nav.defense.isin([BASE,*m.defense.unique()])&nav.exit_fraction.eq(1)]
    plt.rcParams['font.sans-serif']=['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for j,cap in enumerate([10000,100000]):
        for name,g in nav[nav.capital.eq(cap)].groupby('defense'):
            v=g.sort_values('date').set_index('date').value
            axes[0,j].plot(v.index,v/cap-1,label=name)
            axes[1,j].plot(v.index,v/v.cummax().clip(lower=cap)-1,label=name)
        for i,label in enumerate(['累计净收益','回撤']):
            axes[i,j].set_title(f'{cap:,}元 · {label}')
            axes[i,j].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
            axes[i,j].grid(alpha=.2)
        axes[0,j].legend()
    fig.savefig(OUT/'nav_and_drawdown.png',dpi=150)
    plt.close(fig)
    z=p[p.account.isin(['2020至2025','共同2022至2025','2026年内','近5年','近3年','近1年','2026六月起'])].copy()
    cols=['pool','capital','account','fee_case','defense','net_return','baseline_return','increment','max_drawdown','sharpe']
    for c in ['net_return','baseline_return','increment','max_drawdown']:
        z[c]=z[c].map(lambda x:f'{x:.2%}')
    title='黄金月内单向退出检验' if exit_test else '黄金入场时机检验'
    rule=(
        '保留黄金月初入场、代表ETF、高广度行业配置与双弱退出。每交易周最后一日收盘检查黄金复权20日与60日收益。任一非正版在其中一项小于等于零时发信号，两窗非正版要求两项都小于等于零。下一交易日收盘退出，仅在本月有效，卖出后现金留到下个计划月度配置。独立账户不会接续起点前的月内订单。'
        if exit_test else
        '固定月末黄金双正资格、历史ETF代表、高广度A及周度双弱退出。原版次月首个交易日收盘入场。固定等待在其后第5个交易日收盘买入。首跌方案在其后五个交易日观察首次收跌，下一交易日收盘买入，找不到合格信号则当月持现金。月底结束前不能成交时保留现金。独立账户不会接续起点前已经确定的月内订单。')
    text=[
        '# '+title,'',rule,'',
        '以现有归档池为主，全目录动态池为对照，行情截至2026-11-13。两池覆盖与排除理由沿用[逐月覆盖](../compare_live_rule_gold_defense_results/monthly_coverage.csv)和[目录资格审计](../research_extended_price_history_results/catalog_audit.csv)。回放以1万元及10万元独立执行整手、最低佣金、现金和分红。2010请求列为数据不足。','',
        '标准费用双边万五且最低5元，ETF印花税为零。压力包含双倍佣金及加上额外一日成交延迟、双边15基点不利价格。退出前黄金不补仓。收益不包含现金利息，期末按市值计价。','',
        z[cols].to_markdown(index=False,floatfmt='.3f'),'',
        '逐月价格路径使用同只黄金ETF的复权毛收益，月度基线持有至下月计划成交日。账户结果另计全组合、费用及整手，逐笔路径差额不直接等于组合收益差。','',
        '![净值和回撤](nav_and_drawdown.png)','',
        '账户及逐年完整风险指标在 account_metrics.csv，配对结果在 comparisons.csv。'
    ]
    (OUT/(title+'.md')).write_text('\n'.join(text),encoding='utf-8')


if __name__=='__main__':
    main()
