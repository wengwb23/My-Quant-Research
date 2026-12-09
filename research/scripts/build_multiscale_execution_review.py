"""Explain faster observation experiments without selecting a winner by recent history."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_multiscale_execution import OUT,ROOT,STORE,END,BASE,LIVE,FULL,CAPITALS,RULES,PREV

def table(d):
    d=d.copy()
    for c in ['net_return','cagr','volatility','alpha','max_drawdown','net_increment','exposure','cash_mean']:
        if c in d:d[c]=d[c].map(lambda x:'—' if pd.isna(x) else f'{x:.2%}')
    for c in d.select_dtypes('float'):
        d[c]=d[c].map(lambda x:'—' if pd.isna(x) else f'{x:.3f}')
    return d.rename(columns={'pool':'样本池','rule':'方案','account':'独立账户','capital':'本金元','fee_case':'费用情景','net_return':'净收益','cagr':'年化收益','volatility':'年化波动','sharpe':'夏普','alpha':'年化Alpha','beta':'Beta','max_drawdown':'最大回撤','net_increment':'相对月频增量','turnover':'单边换手倍数','rebalance_days':'期间调仓日数','orders':'订单数','fees':'佣金元','exposure':'日均证券市值占比','cash_mean':'日均现金比例'}).to_markdown(index=False)

def main():
    m=pd.read_csv(OUT/'account_metrics.csv');n=pd.read_parquet(OUT/'nav.parquet');tr=pd.read_parquet(OUT/'trades.parquet')
    good=m[m.coverage.eq('complete')].copy()
    keys=['pool','capital','account','fee_case']
    b=good[good.rule.eq(BASE)][keys+['net_return','max_drawdown','fees','turnover']].rename(columns={c:'base_'+c for c in ['net_return','max_drawdown','fees','turnover']})
    paired=good.merge(b,on=keys,validate='many_to_one')
    paired['net_increment']=paired.net_return-paired.base_net_return
    paired['drawdown_improvement']=paired.max_drawdown-paired.base_max_drawdown
    paired['additional_fees']=paired.fees-paired.base_fees
    paired.to_csv(OUT/'paired_comparisons.csv',index=False)
    assert n.groupby(keys+['rule']).capital.nunique().eq(1).all()
    for tags,g in n.groupby(keys+['rule']):
        row=good
        for col,value in zip(keys+['rule'],tags):row=row[row[col].eq(value)]
        assert len(row)==1 and np.isclose(g.value.iloc[-1],row.final.iloc[0],atol=1e-6)
    exposure=n.assign(exposure=(n.value-n.cash-n.receivable)/n.value,cash_mean=n.cash/n.value).groupby(keys+['rule'])[['exposure','cash_mean']].mean().reset_index()
    exposure.to_csv(OUT/'realized_exposure.csv',index=False)
    paired=paired.merge(exposure,on=keys+['rule'],validate='one_to_one')
    # Complete original coverage is linked, actual traded products are counted separately.
    cat=pd.read_csv(ROOT/'research/results/research_extended_price_history_results/catalog_audit.csv')
    by=cat.drop_duplicates('ts_code').set_index('ts_code')
    by['_category']=by.corrected_category.fillna(by.full_category)
    coverage=[]
    for pool,z in tr.groupby('pool'):
        codes=sorted(set(z.code));inds=by.reindex(codes).canonical_index
        industries=by.reindex(codes)['_category'].dropna()
        coverage.append(dict(pool=pool,actual_traded_etfs=len(codes),actual_index_keys=inds.nunique(),actual_known_categories=industries.nunique(),first_trade=str(z.date.min().date()),last_trade=str(z.date.max().date()),unknown_index_products=int(inds.isna().sum())))
    cov=pd.DataFrame(coverage);cov.to_csv(OUT/'actual_traded_coverage.csv',index=False)
    monthly=pd.read_csv(PREV/'monthly_coverage.csv')
    monthly.to_csv(OUT/'inherited_monthly_coverage.csv',index=False)
    yearly=[]
    for (pool,rule,capital,year),z in tr.assign(year=tr.date.dt.year).groupby(['pool','rule','capital','year']):
        yearly.append(dict(pool=pool,rule=rule,capital=capital,year=year,actual_etfs=z.code.nunique(),orders=len(z)))
    pd.DataFrame(yearly).to_csv(OUT/'trading_year_coverage.csv',index=False)
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,2,figsize=(14,9),layout='constrained')
    for i,account in enumerate(['共同2020起连续','2026六月起']):
        for j,capital in enumerate(CAPITALS):
            ax=axes[i,j]
            for rule in RULES:
                z=n[n.pool.eq(LIVE)&n.account.eq(account)&n.capital.eq(capital)&n.fee_case.eq('标准费用')&n.rule.eq(rule)]
                ax.plot(z.date,z.value/capital-1,label=rule,lw=1.2)
            ax.set_title(f'实盘归档池 {capital/10000:g}万元｜{account}')
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('月度选择保持不变，缩短观察及执行间隔｜实际扣费、整手与现金\n截至2026-11-13；旧历史研究，不是新增样本外')
    fig.savefig(OUT/'multiscale_nav.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(14,9),layout='constrained')
    for i,account in enumerate(['共同2020起连续','2026六月起']):
        for j,capital in enumerate(CAPITALS):
            ax=axes[i,j]
            for rule in RULES:
                z=n[n.pool.eq(LIVE)&n.account.eq(account)&n.capital.eq(capital)&n.fee_case.eq('标准费用')&n.rule.eq(rule)]
                v=np.r_[capital,z.value.to_numpy()]
                ax.plot(z.date,(v/np.maximum.accumulate(v)-1)[1:],label=rule,lw=1.2)
            ax.set_title(f'{capital/10000:g}万元｜{account}');ax.grid(alpha=.2)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));ax.legend(fontsize=8)
    fig.suptitle('同一账户的逐日回撤｜初始本金纳入历史高点')
    fig.savefig(OUT/'multiscale_drawdown.png',dpi=160);plt.close(fig)
    cols=['capital','rule','account','net_return','net_increment','max_drawdown','sharpe','turnover','rebalance_days','fees','exposure']
    core=paired[paired.pool.eq(LIVE)&paired.fee_case.eq('标准费用')&paired.account.isin(['2020至2025','2026年内','2026六月起'])]
    near=paired[paired.pool.eq(LIVE)&paired.fee_case.eq('标准费用')&paired.account.isin(['近5年','近3年','近1年'])]
    annual=paired[paired.account.str.match(r'^20\d\d独立$')&paired.fee_case.eq('标准费用')].copy()
    annual.to_csv(OUT/'annual_independent_accounts.csv',index=False)
    stress=paired[paired.pool.eq(LIVE)&paired.fee_case.ne('标准费用')]
    pools=paired[paired.fee_case.eq('标准费用')&paired.account.eq('可得起点连续')]
    # All required metrics and drawdown timing are retained in account_metrics.csv, no omitted failed years.
    yearsummary=annual[annual.rule.ne(BASE)].groupby(['pool','capital','rule']).agg(years=('account','size'),positive_increment_years=('net_increment',lambda x:int(x.gt(0).sum())),mean_year_increment=('net_increment','mean'),worst_year_increment=('net_increment','min')).reset_index()
    yearsummary.to_csv(OUT/'annual_increment_summary.csv',index=False)
    oldprimary=paired[paired.pool.isin([LIVE,FULL])&paired.fee_case.eq('标准费用')&paired.account.eq('2020至2025')&paired.rule.ne(BASE)]
    recentgold=paired[paired.pool.isin([LIVE,FULL])&paired.fee_case.eq('标准费用')&paired.account.eq('2026六月起')&paired.rule.str.contains('黄金切换')]
    report=[
        '# 月度选行业，周度/日度执行：分离时间尺度检验','',
        '研究日期2026-11-27。为与既有双本金结果作共同样本比较，行情冻结至2026-11-13，不是最新行情。只研究执行层，不修改实盘S001、看板、A定义、月初行业池及排序，也不叠加尚未证明增量信息的动态黄金限仓。','',
        f'本轮四个快反应方案在两主要池、两本金的2020—2025对照共{len(oldprimary)}组，其中净收益高于月频基线{int(oldprimary.net_increment.gt(0).sum())}组；六月起黄金切换共{len(recentgold)}组，其中亏损{int(recentgold.net_return.lt(0).sum())}组。这些共享同一市场历史，不能当作独立统计样本。本轮尚未找到可直接替代月频基线的通用提频改良。','',
        '## 研究问题与边界','',
        '月频可能错过月内变化，但观察频率、因子窗口、选行业频率、交易频率是四个不同选择。本轮先冻结行业选择和信号窗口，只缩短部分执行反应时间。周/日复核并不意味着每周/每天都交易。没有分钟数据，不能声称研究了尾盘、盘口或日内套利。','',
        '历史原A20直接每周重排的旧试验曾经落后于月频，且零费用也没有扭转相对结果；其旧样本与本轮池、截止日及双本金标准不同，只作动机，不当作本轮新增证据。[原频率研究](../research_A_execution_timing_results/A信号买卖时机_频率口径复核.md)。','',
        '## 固定规则与数学定义','',
        r'复权价格为 \(P_{i,t}\)，\(R_{i,t}^{(L)}=P_{i,t}/P_{i,t-L}-1\)，\(L\in\{20,60\}\) 为交易日。价格端点缺失时不将收益填零。月度计划持仓、A双窗口、B的70%门槛、强势30/25/20/15/10%权重均沿用原信号。','',
        '1. **月频黄金现金基线**：原高广度行业持仓不变；低广度时，月初黄金20日和60日收益同时为正才配黄金，否则现金。本轮比较基础是这一研究候选，不冒充原S001的实际持仓收益。',
        '2. **周/日复核提前退出**：月度买入后，股票ETF若R20≤0，下一交易日收盘卖出该只；黄金若20/60双正条件失效，同样退出。退出现金留到下月。没有新行业买入，没有同月再入；其他实际份额不动，不因退出顺便重新等比例配权。',
        '3. **周/日复核黄金切换**：仅低广度月，每月信号日按当时过去20日平均成交额选择合格黄金ETF并整月冻结代表；周/日重算原20/60双正条件，仅状态改变才在下一交易日收盘切换黄金或现金。高广度股票不动。不根据本月未来最活跃产品更换代表。','',
        '周度观察日为该交易周最后一个交易日，包含节假日短周；日度为每个完成交易日。都不按信号当日价格成交。原来20/60窗口被保留，是隔离时间尺度的控制设计，不是证明这些参数有理论最优性。','',
        '退出后反弹可能踏空；黄金双向切换可能反复挨打。因此不能预先称为“优化”，必须将损耗与改善一起列出。','',
        '## 核心结果：旧历史、今年、六月起独立账户','',table(core[cols]),'',
        '## 近五、三、一年独立账户','',table(near[cols]),'',
        '所有账户起始空仓，等各自区间内下一次月度计划分配后，才允许月内退出或黄金切换。不继承区间前模拟持仓；因子预热允许使用此前已知数据。六月起账户不能与年初已有持仓跨六月的账户混算。','',
        '## 不同行业池的共同规则','',table(pools[['pool','capital','rule','net_return','net_increment','max_drawdown','sharpe','turnover']]),'',
        '## 逐年独立检验','',table(annual[annual.pool.eq(LIVE)][cols]),'',
        '全部五池逐年结果见annual_independent_accounts.csv。年度独立账户不是跨年连续净值的年度切片；重叠区间不是额外独立市场样本。','',
        '## 成交成本及反应延迟压力','',table(stress[['capital','rule','account','fee_case','net_return','net_increment','sharpe','max_drawdown','fees']]),'',
        '所有可执行区间、年度及压力场景都有1万元和10万元独立份额、现金及费用；不是净值线性放大。标准每笔佣金=max(成交额×0.0005,5元)，ETF印花税0，100份取整，现金不计息、期末不强制平仓。双倍费用为万十/最低10；组合压力另将订单推迟一个交易日，买价提高15bp、卖价降低15bp，并重算真实现金。不是盘口冲击、涨跌停排队或实际可保证收盘成交的模型。','',
        '各方案收益差是完整交易路径差异，不能将两条终值差简单减去手续费差，宣称得到精确因果择时贡献。日均证券市值占比有助于识别收益提高是否伴随更多承担市场风险，但没有做同风险收益匹配，不能据此证明纯Alpha。','',
        '## 为什么更快也会失效','',
        '更频繁复核20/60日收益，并不会把它变成领先信号。比如实盘归档池2026-08-21，黄金20日收益已约+11.96%、60日约+2.80%，两者刚满足条件，日度和周度均计划8月24日才买；它判断的是过去上涨已足够，不保证后续趋势延续。9月初日度条件又多次在正负附近翻转，造成入场、退出、再次入场。完整事前数值见gold_switch_signals.csv；这里按信号日期举例，不将其宣称为全部差额的因果分解。','',
        '同样，行业R20跌破0既可能是趋势结束，也可能是上涨中的普通回撤。退出后原月度规则不允许恢复买入，就可能卖掉后来修复的走势。提前退出的回撤改善若伴随低证券敞口和少赚，首先属于风险预算变化，不能自动称作更强选行业能力。','',
        '## 数据覆盖与限制','',
        f'来源目录{len(cat)}只ETF，其中有报价文件{int(cat.quote_file.sum())}只，行业研究候选{int(cat.research_candidate.sum())}只；另审查16只黄金/上海金ETF。历史池、行业及指数去重规则沿用已审计月度档案，未用今日赢家回填。仅月度代表和持仓用于本轮执行实验，没有冒充每日全目录重新选行业。','',
        table(cov),'',
        '全目录动态池主要月度覆盖为73只行业代表、67指数键、28行业类、102个月；实盘归档池为68只、62原标识、28类、83个月。固定2020/2021/2022初11/14/19类按历史池运行；实际交易代码数另见上表，包含黄金，不应与可观察池数量混同。静态行业分类、部分历史指数身份和退市更名档案仍有限。','',
        '逐期池规模：[主要池与固定池覆盖](inherited_monthly_coverage.csv)、[扩展与固定池原始覆盖](../research_risk_budget_broad_validation_results/monthly_coverage.csv)；逐项排除及无报价：[原目录资格审计](../research_extended_price_history_results/catalog_audit.csv)、[早期预热/不足期](../research_extended_price_history_results/monthly_coverage.csv)。2010请求保留不足状态，不用2018或2020起冒充2010完整策略。','',
        '本轮不重新补下载，是为了冻结相同信号、行情及费用后的执行比较；所需成交与持仓报价、成交量及公司行动已核查。没有假设所有1870只均可于每个历史时点交易。月内发生的新上市、新行业与新代表机会未纳入，属于后续重新选行业的另一层问题。','',
        '## 指标、核验与如何使用','',
        'account_metrics.csv保留收益、按日历年化、日波动、历史中国1年国债无风险利率下夏普、相对510300的日超额收益OLS Alpha/Beta、最大回撤峰谷/修复日和时长、换手、调仓及费用。黄金/现金混合资产的股票基准Alpha是统计截距，不是已证明选行业能力。日收益口径沿用统一账本；首次建仓费用计入净收益。','',
        '账户净利润与分资产日损益逐日加总核对；月频基线每个账户终值与上一轮独立双本金结果复现；所有信号严格早于成交。成交价与正成交量、费用、份额及历史分红/拆分核验；缺成交报价推迟记录在execution_deferrals.csv，未知公司行动应为空。','',
        '不能因今年或单个池最好就替换策略。若只有黄金切换改善，应解释为低广度防守资产的月内趋势捕捉，不能归功于A升级；若提前退出旧历史少赚，则需承认快反应会切断可修复的波动。下一步必须围绕被证据支持的具体模块，而不是对全部因子同时提频、缩窗、加阈值。','',
        '更值得继续检验的是让慢信号衡量已有趋势、快信号衡量本周新增信息，再研究两者组合后未来是延续还是反转；观察可每日进行，换行业的执行可按周候选比较。此前单独缩短A窗口也曾失败，因此不能直接把A5取代A20当作改良。快慢组合、持续确认及交易成本门槛目前没有在本轮验证，不能以设计思路替代收益证据。','',
        '执行设计参考：[Frazzini、Israel、Moskowitz交易成本研究](https://www.aqr.com/Insights/Research/Working-Paper/Trading-Costs-of-Asset-Pricing-Anomalies)讨论了交易成本和组合实施的权衡；其市场、规模与本项目不同，不当作A股效果证据。','',
        '![月度选择与更小执行尺度](multiscale_nav.png)','',
        '![相同账户的回撤过程](multiscale_drawdown.png)','',
        '完整数据：account_metrics.csv、paired_comparisons.csv、annual_independent_accounts.csv、nav.parquet、trades.parquet、early_exit_signals.csv、gold_switch_signals.csv、gold_monthly_representatives.csv、protocol.json、checks.json。'
    ]
    (OUT/'月度选行业与日周度执行的双本金检验.md').write_text('\n'.join(report),encoding='utf-8')
    print('MULTISCALE_REVIEW_READY',flush=True)
    print(core[['capital','rule','account','net_return','net_increment','max_drawdown']].to_string(index=False),flush=True)

if __name__=='__main__':main()
