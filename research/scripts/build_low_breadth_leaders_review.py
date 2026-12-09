"""Report controlled low-breadth leader tests."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from research_low_breadth_leaders import OUT,ROOT,STORE,EXT,END,BASE,LIVE,FULL,CAPITALS,SLOW,FAST,PERSIST,RULES

def fmt(d):
    x=d.copy()
    for c in ['net_return','cagr','volatility','alpha','max_drawdown','increment','return_vs_defense']:
        if c in x:x[c]=x[c].map(lambda v:'—' if pd.isna(v) else f'{v:.2%}')
    for c in x.select_dtypes('float'):x[c]=x[c].map(lambda v:'—' if pd.isna(v) else f'{v:.3f}')
    return x.rename(columns={'pool':'历史池','capital':'本金元','rule':'方案','account':'独立账户','fee_case':'费用情景','net_return':'净收益','cagr':'年化收益','volatility':'年化波动','sharpe':'夏普','alpha':'年化Alpha','beta':'Beta','max_drawdown':'最大回撤','turnover':'单边换手倍数','rebalance_days':'期间调仓日数','fees':'佣金元','increment':'相对防守增量','return_vs_defense':'相对防守增量','action':'动作','qualified':'当周合格候选数','score':'领涨残差得分','slow15':'慢分量','fast5':'快分量'}).to_markdown(index=False)

def main():
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False
    m=pd.read_csv(OUT/'account_metrics.csv');n=pd.read_parquet(OUT/'nav.parquet');tr=pd.read_parquet(OUT/'trades.parquet')
    good=m[m.coverage.eq('complete')].copy();keys=['pool','capital','account','fee_case']
    base=good[good.rule.eq(BASE)][keys+['net_return','final']].rename(columns={'net_return':'defense_return','final':'defense_final'})
    p=good.merge(base,on=keys,validate='many_to_one');p['increment']=p.net_return-p.defense_return;p.to_csv(OUT/'paired_comparisons.csv',index=False)
    verify=0
    for tags,z in n.groupby(keys+['rule']):
        q=good
        for k,v in zip(keys+['rule'],tags):q=q[q[k].eq(v)]
        assert len(q)==1 and np.isclose(z.value.iloc[-1],q.final.iloc[0],atol=1e-6)
        verify+=1
    actions=pd.read_csv(OUT/'leader_actions.csv',parse_dates=['monthly_entry','signal','entry'])
    elig=pd.read_csv(OUT/'leader_weekly_eligibility.csv',parse_dates=['monthly_entry','signal'])
    # Explicitly verify no direct leader-to-leader switch: every entry starts while flat and every exit returns defense.
    assert not ((actions.action.eq('enter_leader'))&actions.from_code.notna()).any()
    assert not ((actions.action.eq('return_defense'))&actions.to_code.notna()).any()
    leadertr=tr[tr.rule.isin([SLOW,FAST,PERSIST])].copy()
    cov=[]
    cat=pd.read_csv(EXT/'catalog_audit.csv').drop_duplicates('ts_code').set_index('ts_code')
    for pool,z in leadertr.groupby('pool'):
        cs=sorted(set(z.code));q=cat.reindex(cs)
        cov.append(dict(pool=pool,actual_traded_etfs=len(cs),actual_index_keys=q.canonical_index.nunique(),known_categories=q.corrected_category.fillna(q.full_category).nunique(),first_trade=str(z.date.min().date()),last_trade=str(z.date.max().date())))
    cov=pd.DataFrame(cov);cov.to_csv(OUT/'actual_traded_coverage.csv',index=False)
    core=p[p.pool.eq(LIVE)&p.fee_case.eq('标准费用')&p.account.isin(['2020至2025','2026年内','2026六月起'])]
    near=p[p.pool.eq(LIVE)&p.fee_case.eq('标准费用')&p.account.isin(['近5年','近3年','近1年'])]
    annual=p[p.account.str.match(r'^20\d\d独立$')&p.fee_case.eq('标准费用')];annual.to_csv(OUT/'annual_independent_accounts.csv',index=False)
    stress=p[p.pool.eq(LIVE)&p.fee_case.ne('标准费用')]
    # Multiple entries in a month are possible via the defensive allocation.
    action_summary=actions.groupby(['pool','rule','action']).size().rename('events').reset_index();action_summary.to_csv(OUT/'action_summary.csv',index=False)
    lowweeks=elig.groupby(['pool','rule']).agg(weeks=('signal','size'),candidate_mean=('candidates','mean'),qualified_mean=('qualified','mean'),weeks_with_candidate=('qualified',lambda x:int((x>0).sum())),held_weeks=('held',lambda x:int(x.notna().sum()))).reset_index();lowweeks.to_csv(OUT/'weekly_eligibility_summary.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(14,9),layout='constrained')
    for i,account in enumerate(['共同2020起连续','2026年内']):
        for j,capital in enumerate(CAPITALS):
            ax=axes[i,j]
            for rule in RULES:
                z=n[n.pool.eq(LIVE)&n.account.eq(account)&n.capital.eq(capital)&n.fee_case.eq('标准费用')&n.rule.eq(rule)].sort_values('date')
                ax.plot(z.date,z.value/capital-1,label=rule,lw=1.2)
            ax.set_title(f'{capital/10000:g}万元｜{account}');ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));ax.grid(alpha=.2);ax.legend(fontsize=8)
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2) if i else mdates.YearLocator(2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m' if i else '%Y'))
    fig.suptitle('低广度：黄金/现金防守与单一确认领涨行业｜实际扣费双本金\n截至2026-11-13；旧历史探索，非新增样本外')
    fig.savefig(OUT/'low_breadth_leader_nav.png',dpi=160,bbox_inches='tight');plt.close(fig)
    for drawdown,name in [(True,'low_breadth_leader_drawdown')]:
        fig,axes=plt.subplots(2,2,figsize=(14,9),layout='constrained')
        for i,account in enumerate(['共同2020起连续','2026年内']):
            for j,capital in enumerate(CAPITALS):
                ax=axes[i,j]
                for rule in RULES:
                    z=n[n.pool.eq(LIVE)&n.account.eq(account)&n.capital.eq(capital)&n.fee_case.eq('标准费用')&n.rule.eq(rule)].sort_values('date');v=np.r_[capital,z.value.to_numpy()]
                    ax.plot(z.date,(v/np.maximum.accumulate(v)-1)[1:],label=rule,lw=1.2)
                ax.set_title(f'{capital/10000:g}万元｜{account}');ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));ax.grid(alpha=.2);ax.legend(fontsize=8)
                ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2) if i else mdates.YearLocator(2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m' if i else '%Y'))
        fig.suptitle('同账户逐日回撤｜低广度单一领涨行业实验')
        fig.savefig(OUT/(name+'.png'),dpi=160,bbox_inches='tight');plt.close(fig)
    cat2=pd.read_parquet(STORE/'catalog.parquet').drop_duplicates('ts_code').set_index('ts_code')
    leaderassets=[]
    for (pool,rule,capital,account,fee),z in tr[tr.rule.isin([SLOW,FAST,PERSIST])].groupby(['pool','rule','capital','account','fee_case']):
        codes=z.code.unique()
        for c in codes:leaderassets.append(dict(pool=pool,rule=rule,capital=capital,account=account,fee_case=fee,code=c,name=cat2.at[c,'name'] if c in cat2.index else None,orders=int(z.code.eq(c).sum()),amount=float(z.loc[z.code.eq(c),'amount'].sum())))
    pd.DataFrame(leaderassets).to_csv(OUT/'leader_trade_exposure.csv',index=False)
    checks=json.loads((OUT/'checks.json').read_text(encoding='utf-8'));checks.update(curve_final_accounts_verified=verify,no_direct_leader_rotation_verified=True)
    (OUT/'checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
    report=[
        '# 低广度中的行业机会：单一领涨行业入场检验','',
        '研究日期2026-11-28，行情冻结至2026-11-13，以既有ETF历史共同样本运行；不是截至今日行情，也不是新增样本外。只研究低广度月如何允许少数行业进入，不修改S001或每日看板。','',
        '## 问题与结论边界','',
        '此前六月起独立账户因低广度黄金/现金分支而空仓：退出规则无法创造未准入的行业机会。本轮允许低广度环境出现一只、而非一篮子行业ETF的受控入场，检验是否存在可交易的持续领涨现象。它是更集中、更高单行业风险的候选，不是对原分散组合的等风险替代。','',
        '## 规则','',
        r'月初原A、行业池、B广度、行业权重和黄金20/60防守完全冻结。只有低广度月才启用周度观察。在当月历史可交易行业代表中，使用月初冻结的原双因子敏感度构造对数残差 \(u\)，并定义',
        r'$$S_{i,t}=\sum_{d=t-19}^{t-5}u_{i,d},\qquad F_{i,t}=\sum_{d=t-4}^{t}u_{i,d},\qquad Q_{i,t}=S_{i,t}+F_{i,t}.$$',
        'S与F分别为前15日、最近5日，不重叠；Q为20日残差对数收益。它是原A的相关表示，不是原算术A20的恒等替代。',
        '每个交易周最后一日收盘后，候选规则如下：慢趋势取S>0；快慢确认取S>0且F>0；连续确认取本周和前一周都满足快慢确认。若有多个候选，只在空仓时买入Q最高的一只；它持有后绝不换成新的周冠军，慢趋势规则在S≤0退出，另外两条在S≤0或F≤0退出。退出后回到**当月月初冻结的黄金或现金防守**。高广度月原五ETF完全不动。','',
        '信号后下一交易日收盘成交；未知因子、无报价或无成交量不进场，不当零收益。月初新计划覆盖前月状态。三条规则共享15/5划分；单一领涨和连续一周确认是明确对照，未做窗口、持仓数或阈值网格选优。','',
        '## 实盘归档池：核心结果','',fmt(core[['capital','rule','account','net_return','increment','max_drawdown','sharpe','turnover','rebalance_days','fees']]),'',
        '## 近五、三、一年和独立年度','',fmt(near[['capital','rule','account','net_return','increment','max_drawdown','sharpe','turnover','fees']]),'',
        fmt(annual[annual.pool.eq(LIVE)][['capital','rule','account','net_return','increment','max_drawdown','sharpe','turnover','fees']]),'',
        '年度独立账户由当年空仓开始，不继承前一年持仓；年份反例必须与整体累计结果一起看。','',
        '## 扩展池、固定池与执行压力','',fmt(p[p.fee_case.eq('标准费用')&p.account.eq('可得起点连续')][['pool','capital','rule','net_return','increment','max_drawdown','sharpe','turnover','fees']]),'',
        fmt(stress[['capital','rule','account','fee_case','net_return','increment','max_drawdown','sharpe','fees']]),'',
        '每个完整账户、逐年和压力情景均独立运行1万元和10万元，逐笔重算100份、现金、最低佣金、分红和拆分；没有把净值线性放大。标准双边万五、每笔最低5元，ETF印花税0；压力为万十/最低10，或额外次日成交与买入+15bp、卖出−15bp。期末不强制平仓。','',
        '## 机制审计','',fmt(lowweeks),'',fmt(action_summary),'',
        '每个低广度月可多次从防守重新进入，但持有领涨行业时禁止直接轮换；检查确认所有入场的from_code为空、所有退出的to_code为空。交易暴露、行业名称、订单数见leader_trade_exposure.csv，逐次入退、候选数、慢快分量见leader_actions.csv与leader_weekly_eligibility.csv。','',
        '## 覆盖与限制','',
        f'目录{len(cat)}只ETF，有报价文件{int(cat.quote_file.sum())}只，行业研究候选{int(cat.research_candidate.sum())}只。全目录历史代表档案覆盖73只ETF、67个指数键、28类，回测覆盖实盘归档、全目录动态及三个固定行业池。实际交易标的见下表。','',fmt(cov),'',
        '逐月代表池/排除原因沿用[扩展价格覆盖](../research_extended_price_history_results/monthly_coverage.csv)、[固定池覆盖](../research_risk_budget_broad_validation_results/monthly_coverage.csv)、[目录资格审计](../research_extended_price_history_results/catalog_audit.csv)。扩展旧ETF不等于新的独立样本；同指数、相邻周和相同市场阶段高度相关。2010请求依然数据不足，未伪装为完整回测。','',
        '收益、年化、波动、夏普、Alpha/Beta、回撤及修复期、换手和调仓全部写入account_metrics.csv。夏普和Alpha/Beta使用当时已知中国1年国债；相对510300的Alpha是统计截距，集中行业的Alpha不等于可持续纯选股能力。','',
        '如果快慢确认或连续确认只在某一阶段好，不能据此升级；如果它在低广度提高收益而显著放大回撤，也应视为承担单行业尾部风险而不是免费套利。下一步应先检验这条候选在每次真实低广度月中的盈亏分布、行业集中度与最坏月份，不能直接加入实盘。','',
        '![低广度单领涨行业收益](low_breadth_leader_nav.png)','',
        '![低广度单领涨行业回撤](low_breadth_leader_drawdown.png)','',
        '完整记录：protocol.json、checks.json、targets.parquet、leader_actions.csv、leader_weekly_eligibility.csv、action_summary.csv、weekly_eligibility_summary.csv、leader_trade_exposure.csv、account_metrics.csv、paired_comparisons.csv、annual_independent_accounts.csv、nav.parquet、trades.parquet。'
    ]
    (OUT/'低广度单领涨行业入场检验.md').write_text('\n'.join(report),encoding='utf-8')
    print('LOW_LEADER_REPORT_READY')

if __name__=='__main__':main()
