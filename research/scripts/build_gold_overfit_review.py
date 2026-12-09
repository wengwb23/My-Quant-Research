"""Readable frozen-strategy audit including accounting attribution and gold ablation."""
from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/audit_low_breadth_gold_sources_results'
SOURCE=ROOT/'research/results/research_low_breadth_gold_reentry_results'


def main():
    contributions=pd.read_csv(OUT/'asset_contributions.csv')
    bridge=pd.read_csv(OUT/'improvement_bridges.csv')
    exposure=pd.read_csv(OUT/'actual_average_exposure.csv')
    regression=pd.read_csv(OUT/'explanatory_regressions.csv')
    uncertainty=pd.read_csv(OUT/'monthly_relative_block_uncertainty.csv')
    ablation=pd.read_csv(OUT/'gold_filter_ablation.csv')
    selected=contributions[contributions.window.eq('近五年')&contributions.pool.eq('原行业池')]
    rows=[]
    for name in ['原配置','月初趋势预算','月初趋势补黄金']:
        g=selected[selected.rule.eq(name)].set_index('asset')
        rows.append({'方案':name,'股票价格及折算损益':g.at['equity','price_and_split_pnl'],'股票分红':g.at['equity','dividends'],
                     '黄金毛损益':g.at['gold','gross_pnl'],'总佣金':g.fees.sum(),'净利润':g.net_pnl.sum(),'期末资产':10000+g.net_pnl.sum()})
    detail=pd.DataFrame(rows)
    b=bridge[bridge.pool.eq('原行业池')&bridge.candidate.eq('月初趋势补黄金')&bridge.reference.eq('原配置')]
    b=b[b.window.isin(['近五年','2022独立','2023独立','2024独立','2025独立','2026独立','2026六月'])]
    cross=ablation[ablation.pool.eq('原行业池')&ablation.window.isin(['近五年','近三年','近一年','2022独立','2023独立','2024独立','2025独立','2026独立','2026六月'])][['window','filtered_return','unfiltered_return','filter_gain']].copy()
    for col in ['filtered_return','unfiltered_return','filter_gain']:cross[col]=cross[col].map(lambda v:f'{v:.2%}')
    weights=exposure[exposure.pool.eq('原行业池')&exposure.window.eq('近五年')].copy()
    for col in ['stock_weight','gold_weight','cash_and_receivable_weight']:weights[col]=weights[col].map(lambda v:f'{v:.2%}')
    text='''# 过拟合与收益来源：对黄金趋势候选的收紧判断

审计日期2026-11-25，数据与所有比较冻结到2026-11-13。研究和解释不修改实盘、原S001或看板。**当前结论是过拟合/选择偏差风险明显，不能把候选认定为已经验证的策略升级。** 上一轮107.59%的结果只说明旧历史中的表现，不足以证明未来收益优势。

## 1．收益来源：账户到底赚了什么

各区间独立初始一万元，佣金万五最低5元、100份、ETF印花税零、现金不计息，期末不强制卖出。近五年同一账户区间从2021-11-15到2026-11-13，首次计划建仓2021-12-01。

'''
    text+=detail.to_markdown(index=False,floatfmt='.2f')+'\n\n'
    text+='''原策略11796.30元毛损益中，140.50元为分红，其余11655.80元为股票ETF价格及份额折算损益。候选股票毛损益11365元、黄金毛损益1070.10元、佣金1676.212元，合计净利润10758.888元。黄金净贡献为883.888元，其余净利润9875元来自股票ETF。

因此，候选绝大多数绝对利润仍来自股票ETF价格变化，主要继承原行业/风格配置及强势分支，而不是股息、现金利息或黄金凭空产生收益。A是选择风险暴露的工具，不是收益的支付来源；本轮账本没有把股票损益进一步完全剥离为市场、行业、动量等风险溢价，不能称其全是A的独立预测能力。

## 2．改善来源：为什么多赚1197.59元

定义股票毛损益G_S、黄金毛损益G_G、实际佣金C。现金利息为0，故账户净利润=G_S+G_G−C。候选相对原版的期末差额精确满足：

**1197.588元 = −431.30元股票毛损益变化 + 1070.10元黄金毛损益 + 558.788元节省佣金。**

黄金净收益与股票净收益也可分为883.888+313.70=1197.588元。两种写法只是费用放在哪一项的不同口径，不能把两套数字相加。

这并未显示股票本身赚得更多：股票毛损益略少。约559元直接来自费用降低，约占净改善的47%；黄金的正贡献抵消了少参与股票的部分机会成本。贡献比例有正有负，不能当成互不重叠的正收益饼图。

不同阶段的桥接如下，单位元：

'''
    text+=b[['window','stock_gross_change','gold_gross_change','fees_saved','net_improvement']].to_markdown(index=False,floatfmt='.2f')+'\n\n'
    text+='''2022的改善既有股票少亏，也有黄金盈利和省佣金。2024黄金虽赚456.50元，却不足以抵消股票少赚2162.50元。2026独立账户中黄金毛亏696.50元，是候选落后的重要部分。今年六月原版亏243.80元、候选亏25.80元：改善218元由股票毛损益多88元、省费130元构成，黄金贡献为0。

同样不能把“候选减纯趋势现金”的2406.99元全叫黄金直接收益。该比较中黄金净收益883.89元，另有股票净损益多1523.10元；此前黄金收益改变了后续可投入股票的本金、整手和数量，形成资金路径作用。实际账本归因能精确加总，却不是唯一的经济因果分摊。

## 3．风险结构已经改变

近五年各日收盘实际持仓比例平均：

'''
    text+=weights[['rule','stock_weight','gold_weight','cash_and_receivable_weight']].to_markdown(index=False)+'\n\n'
    text+='''股票平均投入从97.12%降到47.81%，另有28.32%黄金、23.87%现金及应收。强势分支仍接近满股票，低广度才减少；所以它不是简单把全时段股票恒定减半，但也不能把低风险期间的少亏称为选中了更好的行业。

六月、七月目标现金，八月三日才首次买股票。整个六月起区间平均股票约20.99%、现金79.01%，黄金为0；少亏主要是少承担股票风险与省费，净结果仍负。现金不计息，国债利率仅用于夏普/Alpha机会成本统计。

黄金持仓承担的是黄金ETF价格、跟踪偏离和交易风险；它不保证与股票反向，也不是市场中性。2026独立账户已显示黄金也会亏损。纯趋势减少股票时，2024的大反弹又会少赚；这种代价是风险配置改变的真实结果。

## 4．“黄金参与”与“黄金择时有效”不能混为一谈

本轮新增一个解释性对照：股票目标、黄金流动性代表、费用和月频完全相同，只移除黄金R20/R60双正条件，空出的钱有合格历史代表就补黄金。该对照不是推荐新规则，更不按结果挑新赢家。

'''
    text+=cross.to_markdown(index=False)+'\n\n'
    text+='''近五年无条件补黄金122.80%，反而高于双正过滤107.59%；但六月起无条件为−13.18%，过滤后−0.26%。过滤在2026避免了部分亏损，在2022—2025若干阶段却限制黄金收益。因此，尚无跨阶段稳定证据证明20/60双正过滤自身提供额外优势。不能看到无条件版五年更好，就马上改成无条件版；那会继续在同一历史上选优。

该对照按真实一万元、佣金和100份现金账本跑了两个池、近五三一年及各年；2010档原归档缺88个月目标，明确标为不足，不编造完整长期业绩。无条件代表曾在2021年10月选159934，其2025年份额变化不在这段持仓内；相关行动审计保留，没有忽略持有期间的未核实折算。

## 5．为什么有经济含义仍可能过拟合

过拟合不只发生在搜索“最佳20日还是23日”。我们已经看过弱市损失，再试趋势预算；看过反弹代价，再试回补；再加入黄金，最后保留较好的组合。选择模块、交易频率、资产范围和比较区间，都是模型自由度。

最近四阶段共38个有名称的“实验族×池×规则”，去重为22个不同目标计划：两池各11类。成本压力、年度/近五三一年报表不是独立新策略或新样本。这22个也高度相关，还不包含更早的A、广度、权重等历史探索。本次又增加两池各一个无条件黄金对照，只作机制审计。

所以“20/60没有网格寻优”“没有按未来收益选择ETF”“日账本勾稽正确”都不能排除研究者反复看结果造成的选择偏差。这个问题对应[回测过拟合研究](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf)与[Deflated Sharpe Ratio](https://davidhbailey.com/dhbpapers/deflated-sharpe.pdf)讨论的多重选择问题。完整尝试数及其有效独立性未知，不能负责任地给出一个精确PBO/DSR或“过拟合概率”。

## 6．现有数据反对什么过强结论

- 原池五年107.59%对95.61%较好，但近三年93.91%对107.43%、近一年18.90%对23.31%较差。
- 换广指数低波池后，五年候选91.11%对原广池98.92%，不能证明跨池迁移。
- 完整2020—2025年度独立账户，平均候选减原版约+2.44个百分点；剔除2025后只+0.38，剔除2024后+6.16。它是年度差异的平均，不是删除一年后连续策略还赚多少。
- 对近五年账户的59个完整自然月作6个月区块重采样，原池平均每月对数相对收益约+0.115%，探索区间约[−0.581%,+0.832%]，含0；且没有校正规则选优、不能当正式显著性保证。广池均值为负，区间同样含0。
- 手续费加倍仍可改善原池部分区间，能排除一些低成本假象，不能排除资产行情巧合、周期集中或选择偏差。更多ETF也不能等价为更多独立行情周期。

## 7．Alpha与夏普应该怎样读

近五年原版/候选夏普0.698/0.872、股票基准Beta0.825/0.421，反映风险结构变化。股票单因子年化回归Alpha却为16.11%/15.87%，没有提高。再同时控制500−300风格代理与黄金，原版/候选截距年化约14.78%/11.29%，候选黄金斜率约0.251。

这是同日历史解释性OLS：黄金暴露解释了候选部分平均收益，不能把股票基准残差全叫独立选股Alpha。也不能反过来把回归差额当因果证明；模型只有少数代理，行业/估值/流动性和时变仓位并未完全控制。加变量使样本内R²提高本身不是新预测能力。

## 收紧后的判断与验证边界

已经确认：历史利润主要由股票ETF价格变化产生；改善包含黄金收益、省费和时点/资金路径变化；弱市少亏常伴随明显减少股票参与。尚未确认：A更有预测能力、20/60条件最优、黄金过滤有稳定增量，以及候选未来能持续胜出。

因此，把它降格为**解释机制的研究候选**，暂不能认定为原策略的可靠升级。原策略本身也经过历史探索，并不因此自动拥有无偏样本外证明。真正下一步是固定规则和比较口径，用此前未观察的后续市场验证；重切旧年份只能作稳健性诊断。不能因为研究需要，就恢复用户此前要求去掉的看板前向模块。

全部归因复现66组已有日净值，新增无条件对照22组现金账本；没有改动实盘。数据源覆盖、除权/分红、ETF历史身份与退市不全等限制沿用既有档案，2010档不作完整结论。本审计不是寻找新最佳因子，不改变现行风险/费用定义。

![账本改善来源](improvement_sources.png)

![黄金过滤对照](gold_filter_ablation.png)

[精确金额桥接](improvement_bridges.csv) · [含分红资产贡献](asset_contributions.csv) · [实际股票/黄金/现金仓位](actual_average_exposure.csv) · [三组解释回归](explanatory_regressions.csv) · [黄金过滤拆解](gold_filter_ablation.csv) · [无条件对照完整指标](unfiltered_gold_metrics.csv) · [试验清单](trial_manifest.csv) · [详细审计原表](黄金候选的过拟合与收益来源审计.md)
'''
    filtered=pd.read_parquet(SOURCE/'daily_nav.parquet')
    unfiltered=pd.read_parquet(OUT/'unfiltered_gold_daily_nav.parquet')
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ax,window in zip(axs.flat,['近五年','近三年','近一年','2026六月']):
        for rule,label in [('原配置','原策略'),('月初趋势预算','趋势留现金'),('月初趋势补黄金','黄金双正过滤')]:
            g=filtered[filtered.window.eq(window)&filtered.pool.eq('原行业池')&filtered.rule.eq(rule)&filtered.cost.eq('standard')]
            ax.plot(g.date,g.value/10000-1,label=label,lw=1.2)
        g=unfiltered[unfiltered.window.eq(window)&unfiltered.pool.eq('原行业池')]
        ax.plot(g.date,g.value/10000-1,label='不加黄金趋势过滤',lw=1.2,ls='--')
        ax.set_title(window+'独立1万元');ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));ax.legend(fontsize=8);ax.tick_params(axis='x',rotation=25)
    fig.suptitle('解释性拆解：固定股票预算，仅移除黄金趋势条件｜非新策略推荐')
    fig.savefig(OUT/'gold_filter_ablation.png',dpi=160);plt.close(fig)
    (OUT/'过拟合风险与收益来源详解.md').write_text(text,encoding='utf-8')
    print(OUT/'过拟合风险与收益来源详解.md')


if __name__=='__main__':
    main()
