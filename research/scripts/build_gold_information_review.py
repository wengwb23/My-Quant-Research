"""Assess incremental gold-budget information rather than conflating it with less exposure."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from validate_gold_budget_information import ROOT,OUT,DUAL,BASE,DYN,AVG,HALF,PURE,LIVE,FULL,CAPITALS,MODELS

def table(d):
    x=d.copy()
    for c in ['net_return','cagr','volatility','alpha','max_drawdown','net_increment','budget','mean_budget','net_return_rank','drawdown_rank','annualized_relative_loggrowth_point','conditional_lower','conditional_upper','observed_relative_terminal_wealth']:
        if c in x:x[c]=x[c].map(lambda v:'—' if pd.isna(v) else f'{v:.2%}')
    for c in x.select_dtypes('float'):x[c]=x[c].map(lambda v:'—' if pd.isna(v) else f'{v:.3f}')
    return x.rename(columns={'pool':'样本池','rule':'方案','capital':'本金元','account':'独立账户','fee_case':'费用情景','net_return':'净收益','cagr':'年化','volatility':'年化波动','sharpe':'夏普','alpha':'年化Alpha','beta':'Beta','max_drawdown':'最大回撤','turnover':'单边换手倍数','rebalance_days':'实际调仓日','fees':'实际佣金元','net_increment':'净收益增量','annualized_relative_loggrowth_point':'年化相对增长点估计','conditional_lower':'条件区间下界','conditional_upper':'条件区间上界','net_return_rank':'净收益条件分位','drawdown_rank':'回撤条件分位'}).to_markdown(index=False)

def main():
    m=pd.read_csv(OUT/'account_metrics.csv');n=pd.read_parquet(OUT/'nav.parquet');tr=pd.read_parquet(OUT/'trades.parquet');pnl=pd.read_parquet(OUT/'detail_pnl.parquet');audit=pd.read_csv(OUT/'causal_average_audit.csv',parse_dates=['entry','signal','latest_prior_signal']);cycles=pd.read_csv(OUT/'cyclic_cash_accounts.csv');ranks=pd.read_csv(OUT/'cyclic_conditional_ranks.csv');boot=pd.read_csv(OUT/'paired_month_bootstrap.csv');checks=json.loads((OUT/'checks.json').read_text(encoding='utf-8'));keys=['pool','rule','capital','account','fee_case']
    assert not m.duplicated(keys).any();good=m[m.coverage.eq('complete')];assert good.groupby(['pool','rule','account','fee_case']).capital.nunique().eq(2).all()
    assert np.allclose(good.final/good.capital-1,good.net_return)
    last=n.sort_values('date').groupby(keys).tail(1).merge(good[keys+['final']],on=keys,validate='one_to_one');assert np.allclose(last.value,last.final)
    profit=pnl.groupby(keys).pnl.sum().reset_index().merge(good[keys+['final']],on=keys,validate='one_to_one');assert np.allclose(profit.pnl,profit.final-profit.capital,atol=1e-6)
    # Prove the average uses only the previous qualified-gold risk budgets, including valid warmup history.
    count=0
    for pool,g in audit[audit.rule.eq(AVG)&audit.asset.eq('黄金')].groupby('pool'):
        g=g.sort_values('entry');expected=g.current_dynamic_budget.expanding().mean().shift().fillna(1);assert np.allclose(expected,g.budget);assert (g.latest_prior_signal.dropna()<g.loc[g.latest_prior_signal.notna(),'signal']).all();count+=len(g)
    # At 10000 in 2026, fixed-half and dynamic produce exactly the same actual holdings path.
    match=[]
    for rule in [DYN,HALF]:
        g=n[n.pool.eq(LIVE)&n.rule.eq(rule)&n.capital.eq(10000)&n.account.eq('2026年内')&n.fee_case.eq('标准费用')].sort_values('date')
        match.append(g[['date','value','cash','receivable']].reset_index(drop=True))
    pd.testing.assert_frame_equal(*match)
    # Zero shift is the real dynamic strategy; transformed schedules are diagnostic controls only.
    for r in cycles[cycles['shift'].eq(0)].itertuples():
        label='历史截至2025' if r.pool==PURE else '2020至2025';actual=good[good.pool.eq(r.pool)&good.rule.eq(DYN)&good.capital.eq(r.capital)&good.account.eq(label)&good.fee_case.eq('标准费用')].iloc[0];assert np.isclose(r.final,actual.final,atol=1e-6)
    std=good[good.fee_case.eq('标准费用')];core=std[std.pool.eq(LIVE)&std.account.isin(['2020至2025','2026年内'])]
    pairs=[]
    for (pool,capital,label,fee),g in good.groupby(['pool','capital','account','fee_case']):
        z=g.set_index('rule')
        for other in [BASE,AVG,HALF]:
            a,b=z.loc[DYN],z.loc[other];pairs.append(dict(pool=pool,capital=capital,account=label,fee_case=fee,against=other,net_increment=a.net_return-b.net_return,sharpe_change=a.sharpe-b.sharpe,drawdown_change=a.max_drawdown-b.max_drawdown,fee_difference=a.fees-b.fees))
    pairs=pd.DataFrame(pairs);pairs.to_csv(OUT/'dynamic_control_pairs.csv',index=False)
    # Matched cash-account asset/fee bridge, excluding unmatched reused older-prefix PnL.
    cat=pd.read_parquet(ROOT/'data/etf_full_history_2010/catalog.parquet');gold=set(cat.loc[cat.name.str.contains('黄金ETF|上海金ETF',na=False),'ts_code']);pg={k:g for k,g in pnl.groupby(keys)};tg={k:g for k,g in tr.groupby(keys)};bridge=[]
    for k,z in pg.items():
        pool,rule,capital,label,fee=k
        if rule!=DYN:continue
        for other in [AVG,HALF,BASE]:
            otherkey=(pool,other,capital,label,fee)
            if otherkey not in pg:continue
            b=pg[otherkey];ta=tg.get(k,tr.iloc[:0]);tb=tg.get(otherkey,tr.iloc[:0]);gross={}
            for asset,flag in [('gold',True),('industry',False)]:
                aa=z[z.code.isin(gold).eq(flag)];bb=b[b.code.isin(gold).eq(flag)];fa=ta.loc[ta.code.isin(gold).eq(flag),'fee'].sum();fb=tb.loc[tb.code.isin(gold).eq(flag),'fee'].sum();gross[asset+'_gross_increment']=aa.pnl.sum()+fa-bb.pnl.sum()-fb
            feeDelta=ta.fee.sum()-tb.fee.sum();net=z.pnl.sum()-b.pnl.sum();assert np.isclose(sum(gross.values())-feeDelta,net,atol=1e-6);bridge.append(dict(pool=pool,capital=capital,account=label,fee_case=fee,against=other,net_increment_CNY=net,additional_fee=feeDelta,**gross))
    bridge=pd.DataFrame(bridge);bridge.to_csv(OUT/'matched_asset_profit_bridge.csv',index=False)
    annual=std[std.account.str.match(r'20\d\d独立$')];annual.to_csv(OUT/'annual_accounts.csv',index=False)
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,2,figsize=(16,10))
    for ax,(capital,label) in zip(axes.flat,[(10000,'2020至2025'),(100000,'2020至2025'),(10000,'2026年内'),(100000,'2026年内')]):
        for rule in MODELS:
            g=n[n.pool.eq(LIVE)&n.rule.eq(rule)&n.capital.eq(capital)&n.account.eq(label)&n.fee_case.eq('标准费用')].sort_values('date');ax.plot(pd.to_datetime(g.date),g.value/capital,label=rule)
        ax.set_title(f'实盘归档池 {capital/10000:g}万元 {label}');ax.legend(fontsize=8);ax.grid(alpha=.25);ax.tick_params(axis='x',rotation=20)
    fig.suptitle('黄金动态预算是否提供额外信息：同一行业选择与黄金入场\n截止2026-11-13；独立现金重算，非新增样本外');fig.tight_layout();fig.savefig(OUT/'gold_information_controls.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    for ax,capital in zip(axes,CAPITALS):
        g=cycles[cycles.pool.eq(LIVE)&cycles.capital.eq(capital)];ax.hist(g.net_return*100,bins=12,alpha=.7);actual=g.loc[g['shift'].eq(0),'net_return'].iloc[0];ax.axvline(actual*100,color='red',label='真实动态时序');ax.set_title(f'{capital/10000:g}万元，旧2020—2025循环移位');ax.set_xlabel('实际扣费现金账户净收益 %');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'old_budget_shift_distribution.png',dpi=150);plt.close(fig)
    checks.update(curve_final_accounts_verified=len(last),detail_profit_accounts_verified=len(profit),causal_gold_average_observations_verified=count,every_configuration_has_both_capitals=True,half_equals_dynamic_10000_2026_full_NAV=True,zero_shift_reproduces_dynamic=True,matched_asset_profit_bridge_verified=True,cyclic_accounts=len(cycles))
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    math=r'''设\(\mathcal G_{t^-}\)为本池在t之前黄金趋势合格、原方案计划配置黄金的月份，c为原动态名义黄金预算。平均仓位为

$$b_t=\frac1{|\mathcal G_{t^-}|}\sum_{u\in\mathcal G_{t^-}}c_u.$$

若没有历史黄金月份，首个取1；当前c在作出本期决策之后才进入下期历史。A等因子允许使用评估起点前可见数据，平均仓位同样使用本池起点后、账户起点前的已知信号历史；持仓和资金不继承。

四个黄金目标分别为1、\(c_t\)、\(b_t\)、0.5。它们都先满足原20/60双正入场，否则现金。行业A、70%广度、五档与交易日期完全相同。

不确定性使用实际扣费月收益，第一月相对初始本金计算，保证包含首次费用。令

$$d_m=\log(1+r^{dyn}_m)-\log(1+r^{control}_m),\qquad
g_\Delta=\exp(12\bar d)-1.$$

报告的是年化相对财富增长统计量，**不是OLS Alpha，也不是两策略CAGR简单相减**。1/3/6个月循环连续块、1999次成对重采样，所有长度均展示；这是已实现收益序列的条件不确定性，不重新运行重排后的持仓/费用，不能当作新的可执行回测或未来收益保证。'''
    cols=['capital','rule','account','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','turnover','rebalance_days','fees']
    bootstrapview=boot[boot.pool.eq(LIVE)&boot.against.eq(AVG)]
    text=rf'''# 动态黄金预算：收益信息还是仅仅少买黄金

研究日期2026-11-27，行情冻结至2026-11-13以匹配既有研究，非今天最新。新增{checks['new_unique_cash_accounts']}个真实资金账户，原黄金满仓/动态五行业池复用已核对双本金账户；另外232个循环移位现金反事实。所有可执行方案和诊断现金账户均独立1万元/10万元，未改S001、看板或实盘。重复旧历史不是新增样本外。

## 本轮结论

当前没有证据证明动态黄金公式提供了稳定的额外赚钱能力。它在2026降低黄金暴露，有风险保险用途；旧历史相对过去平均仓位略少赚，真实减仓时序在同平均预算的其他安排中也没有突出。

实盘池2020—2025，动态1万元237.06%、此前均仓238.35%；10万元259.72%对260.25%。2026动态17.37%/17.55%，此前均仓9.85%/11.15%。这说明当年保护方向跨本金，但不等于长期选时信息已证实。

固定半仓在1万元2026与动态**整条净值、现金及红利路径完全相同**，不是只碰巧终值相同；整手约束使两个名义比例买到相同份额。10万元固定半仓今年18.76%/回撤10.81%，动态17.55%/12.48%。但旧2020—2025固定半仓仅185.34%/204.37%，明显少赚；不能因此把今年最佳半仓替换成长期规则。

截至2025，同预算序列循环移位，动态真实时序的旧收益在两主要池约52%—59%分位，接近中间，而不是明显优于其他时点安排。含2026共同长样本的收益增量条件区间两本金均跨零；旧样本无正优势，个别块长度还略偏负，所有结果保留。

## 1. 因果可见的对照与统计定义

{math}

固定半仓不是与动态同平均风险的公平等风险对照，它只说明单纯减少黄金暴露可以做到什么；此前均仓则是一条可按当时信息执行、没有当前波动择时的参照。因原动态历史绝大多数黄金月份为满仓，2026三月此前均仓约99.04%，在1万元时整手之后与原100%黄金实际相同；不能用相同净值宣称两信号完全一样。

## 2. 同实盘归档池，全部完整指标

{table(core[cols])}

近五/三/一年：

{table(std[std.pool.eq(LIVE)&std.account.isin(['近5年','近3年','近1年'])][cols])}

默认2010请求仍保留历史不足，不能造ETF历史；逐年、2026前五月/六月、峰谷修复时间、换手与实际调仓日见account_metrics.csv和annual_accounts.csv。空仓收益0与已有持仓卖出前损失不同，本轮不再把六月新账户0当预测成功。

## 3. 其他固定行业池、较早黄金模块

共同2022—2025，同一评估日期：

{table(std[std.pool.ne(PURE)&std.pool.ne(LIVE)&std.account.eq('共同2022至2025')][['pool',*cols]])}

独立黄金模块2014-06-03起（风险窗口最低200/50共同观测；不是完整A策略从2014就可交易）：

{table(std[std.pool.eq(PURE)&std.account.isin(['早期2014至2018','历史截至2025','2026年内'])][cols])}

该模块无A与广度，只考察相同黄金方向入场的投入比例。2014—2018仍可能亏损；黄金底层价格历史不是16个独立市场。多个行业池也重复了同一黄金事件，不能累计为独立样本。

## 4. 保持平均黄金名义投入，移动减仓时点

只使用截至2025的预算，不把2026年三月大幅缩仓带入旧年份。保持黄金资格月份、产品、行业目标、预算数值集合及其平均值不变，对黄金资格月份内的预算序列循环移位；每种时序在两个本金下真实重算整手、费用和现金。移动后的安排包含事后信息，只是条件反事实，不是可执行候选。

{table(ranks)}

净收益分位接近50%表示接近该条件参照的中位，**不是模型有效的概率或显著性p值**。循环移位保留预算在资格月份内的相对顺序，但资格月份在日历上不连续，也不完全保持所有时间依赖；平均名义仓位相同不保证平均实际投入或波动相同。旧减仓事件很少，随机化分辨率有限。零移位已逐本金复现真实动态账户。

## 5. 扣费收益差的条件不确定性

动态相对此前均仓，旧2020—2025与含2026的共同连续账户：

{table(bootstrapview[['capital','account','months','block_months','annualized_relative_loggrowth_point','conditional_lower','conditional_upper','interval_includes_zero','nonzero_paired_months']])}

95%区间是条件重采样区间，不表示未来有95%概率获利。两资本、多个块长度和多个控制都不是独立检验；规则已反复探索，不能按某个最好区间挑结论。非零月收益差也可能是同一早期减仓引起的后续资金/份额路径，不等于那么多个独立决策。

## 6. 资产损益、费用与压力

{table(bridge[bridge.pool.eq(LIVE)&bridge.fee_case.eq('标准费用')&bridge.against.eq(AVG)&bridge.account.isin(['2020至2025','2026年内'])])}

净利润差=黄金毛差＋行业毛差−额外费用，逐账户对平。行业名义选择不变，但黄金损益改变以后本金，行业毛差不是A信息改善。

两本金费用与不利执行共同比较：

{table(good[good.pool.eq(LIVE)&good.fee_case.ne('标准费用')&good.account.isin(['2020至2025','2026年内'])][['fee_case',*cols]])}

每笔双边万五/最低5、100份、ETF印花税0、现金不计息、期末不强制平仓。双倍费用为万十/最低10；组合压力再延迟一个交易日、买价提高15bp/卖价降低15bp，股数/现金实际重算，权重冻结原信号日。压力不是实际盘口或涨跌停排队模拟。Sharpe/Alpha使用当时已知中国1年国债，基准510300；黄金或混合资产Alpha只是统计截距。

## 7. 使用范围与下一步

源目录1870、1848有报价、673行业候选；全目录动态2018六月起73只代表/67指数键/28类/102月，实盘归档2020起68只/62原标识/28类/83月，固定2020/2021/2022初11/14/19类前向测试，另16只黄金产品历史选代表。静态分类、部分指数身份及退市更名覆盖仍有限。没有新下载新行情，重复历史和双本金都不构成新的市场样本。

逐期规模及排除原因沿用[主要池覆盖](../compare_live_rule_gold_defense_results/monthly_coverage.csv)、[更早动态及固定池覆盖](../research_risk_budget_broad_validation_results/monthly_coverage.csv)与[目录资格审计](../research_extended_price_history_results/catalog_audit.csv)；黄金独立模块的暖机排除见[2014起覆盖记录](../research_gold_budget_reference_results/older_gold_coverage.csv)。本轮只更换黄金目标比例，没有新筛选ETF或用未来表现排除产品。

收益增强目标下，不能把动态预算称作已经验证的Alpha，应保留黄金现金作为收益基线。若愿意付出少赚上涨行情的代价换取黄金风险控制，可以将原动态预算保留为保险候选；该用途也不保证未来回撤上限。固定半仓的今年成绩不能覆盖其长期机会成本。下一阶段需要冻结形式后新增风险事件的证据，不再以今年回测最好为目标反复换公式。

![同池四种黄金仓位](gold_information_controls.png)

![旧时点反事实分布](old_budget_shift_distribution.png)
'''
    (OUT/'动态黄金预算的增量信息检验.md').write_text(text,encoding='utf-8');print('GOLD_INFORMATION_REVIEW_READY',flush=True)

if __name__=='__main__':main()
