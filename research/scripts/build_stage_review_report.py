"""Build the stage review from the frozen execution experiment's outputs."""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/research_stage_execution_review_results'


def formatted(frame, percentages=()):
    frame = frame.copy()
    for c in frame:
        if c in percentages:
            frame[c] = frame[c].map(lambda v: f'{v:.2%}' if pd.notna(v) else '不可计算')
        elif pd.api.types.is_float_dtype(frame[c]):
            frame[c] = frame[c].map(lambda v: f'{v:.3f}' if pd.notna(v) else '—')
    return frame.to_markdown(index=False)


def main():
    stats = pd.read_csv(OUT / 'metrics.csv')
    paired = pd.read_csv(OUT / 'paired_comparison.csv')
    coverage = json.loads((OUT / 'coverage.json').read_text())
    standard = stats[stats.cost.eq('standard')]
    windows = ['近五年', '近三年', '近一年', '2026年初', '2026六月']
    returns = standard[standard.window.isin(windows)].pivot(index='window', columns='rule', values='net_return').reindex(windows)
    annual = standard[standard.window.str.contains('年独立')].pivot(index='window', columns='rule', values='net_return')
    availability = standard[standard.rule.eq('原版')].set_index('window')
    annual['缺信号月份'] = availability.unavailable_months
    annual['说明'] = annual.index.map(lambda x: '完整归档；2026未满年' if x.startswith('2026') else ('完整归档' if availability.at[x, 'unavailable_months'] == 0 else '数据不全，仅诊断'))
    metriccols = ['window', 'rule', 'net_return', 'cagr', 'volatility', 'sharpe', 'alpha', 'beta', 'max_drawdown', 'turnover', 'rebalance_days', 'orders', 'fees']
    metricview = standard[standard.window.isin(windows)][metriccols]
    annualmetrics = standard[standard.window.str.contains('年独立') & standard.coverage_status.eq('complete_archived_targets')][metriccols]
    repaircols = ['window','rule','peak','trough','peak_to_trough_trading_days','recovery','recovery_trading_days','peak_to_recovery_trading_days','unrecovered_observation_days']
    repairs = standard[standard.window.isin(windows)][repaircols]
    times = standard[standard.rule.eq('原版')][['window','requested_start','start','end','first_signal','first_trade','valid_signal_months','unavailable_months']]
    attribution = paired[paired.cost.eq('standard') & paired.window.isin(windows)][['window','rule','extra_net_yuan','fees_saved','other_path_pnl','orders_saved','max_single_weight_gap']]
    stress = paired[paired.cost.eq('double_fees') & paired.window.isin(windows)][['window','rule','base_return','candidate_return','delta_pp','fees_saved']]
    percentmetrics = ['net_return','cagr','volatility','alpha','max_drawdown']
    text = '''# 阶段总结与原策略执行层改良回测

整理日期：2026-11-24。账户实验统一冻结到2026-11-18，这是沿用上轮已审计行情与目标、用于同口径比较的截止日，**不是声称覆盖11月24日最新行情**。本轮完成三组独立现金账户回放；没有修改实盘策略、每日脚本或看板。

## 目前最重要的认识

我们的成果首先是一套逐渐清晰的市场解释框架，其次才是一条有历史盈利的ETF规则。已经观察到的规律，尚未全部成为能扣费赚钱的交易规则。尤其要区分三件事：解释行业为何同步波动、估计相对强弱、让一万元账户获得绝对正收益。

1. **A是相对强弱的混合信号。** 它减去沪深300及“中证500减沪深300”的线性代理暴露，保留与这些代理解释不一致的近期涨幅；余下仍混有行业、动量、估值、流动性等暴露。它不是基本经济单位，也不是已经剥离所有风险的纯Alpha。不同第二因子和PCA拆解，不能只凭解释方差或数学正交就证明存在独立赚钱来源。
2. **广度主要描述上涨的参与面。** 它与市场涨跌有关，但不等于市场涨幅。原策略利用普涨时追行业相对强势、非普涨时持低波行业。70%仍是冻结的经验设计，不是理论推导出的临界常数；我们尚未建立能跨所有年份稳定成立的“广度越低、低波绝对收益越高”关系。
3. **弱市有上涨行业，但事先挑出来远比事后列榜难。** 历史机会地图显示热点轮换，例如2022年的煤炭、2023年的通信、2024年的银行；这只是已发生行情的描述。银行和能源的部分韧性来自不同风险暴露，不代表国企不会跌。简单追过去赢家、按低指标一律空仓、更频繁换行业，均有失败年份或成本后失败。
4. **周度P/D/H适合先当观测坐标。** P描述近期价格推进，D描述行业同行上涨参与面的变化，H描述相对历史的交易热度。D/H目前主要来自行业股票代理，并非每只ETF精确持仓；三者不是正交基，也不是主力身份或资金目的证明。热度更像风险幅度线索，尚非稳定方向信号。
5. **ETF联动规律比交易收益证据更扎实。** 同指数产品通常高度同涨同跌，跨指数在去除两类市场代理后也保留大量共同波动；P状态对未来联动估计有很小增量。最新年度向前检验中，新增P位置使关系估计MSE约下降0.155%，这是误差改善，不能写成策略收益。再加入坐标变化未显示可靠增量。
6. **小额交易效率是目前较明确的改善入口。** 多次研究提示一万元分五只时最低佣金和整手误差重要；但减少交易也会错过应有配置，不能把“少交易”当普遍正确答案。

## 证据如何约束策略改良

| 研究方向 | 当前证据 | 对原策略的含义 |
|---|---|---|
| 月改周、A改短窗 | 原同池2020—2026机制对照中，月度净214.58%、周度−47.28%；零费周度也显著落后月度 | 更快不是自动更聪明；这些是旧研究特定区间，不能与本轮不同起点账户直接比收益 |
| 协方差重排五档权重 | 60/120日候选降波动但明显牺牲收益，回撤并未同步改善 | 不直接替换排名倾斜权重 |
| 非线性/内部参与面模型 | 有局部排序增量，跨年与绝对收益不稳 | 保留研究，不把复杂度当有效性 |
| 弱市机会与空仓门槛 | 有正收益板块，稳定事前识别证据不足 | 不据事后赢家加仓，不新增拍脑袋现金阈值 |
| 同指数价差回摆 | 部分未来相对收益很小，入场前跳空、净值与基差分解后显著缩水 | ETF现货账户不能据此声称锁定套利；尚无完整可执行净收益验证 |
| P/D/H与ETF关系 | 当前P位置有微小关系信息，D/H及坐标变化增量较弱 | 暂作状态和共同风险记录，不新增买卖触发 |
| 被动小额再平衡过滤 | 本轮同目标现金回放继续改善净收益 | 优先保留这条执行候选；并未解决弱市的方向损耗 |

上述负面结果是研究成果的一部分。大量旧历史已被反复使用；更广样本、年度向前划分和更多模型都不等于真正新增样本外。不同研究池中的统计数也不能拼成一条账户净值。

## 本轮回测：只改小额订单执行

基准是当前S001：月末选行业，下一月首个交易日收盘调仓；B<70%选五只低波行业、各20%，B≥70%按双20日A持续资格排序，配30/25/20/15/10%。A斜率仍为252日与60日带截距双因子回归的均值。其他筛选、历史目标、信号与成交时点均不改变。

三个实验：**原版**全部执行；**被动500**仅在前后规定权重相同的续持ETF上跳过不足500元的调整；**延续仓小额500**把过滤扩展到规定权重发生变化的续持ETF。新增ETF、全部卖出、目标整手为零均照常执行，不拿手续费理由阻止退出。

记执行前份额N、原目标份额N*、参考价P，续持条件C=(N>0且N*>0)，调整额V=|N*−N|P。被动版仅在C且w本月=w前月且0<V<500时设置实际目标为N；扩展版去掉权重相等这一项。**V=500仍交易。** 比较的是上期规定权重，不是漂移后的实际权重。过滤后不重新把其他标的归一化，按原卖后买、现金约束和100份取整执行。

500元沿用既有候选，来自5元最低佣金÷1%单笔费用容忍度；1%是执行偏好，不是最优收益的理论定理。本轮不搜索阈值，也不按每个年份重选规则。标准成本两侧佣金万五、每笔最低5元、ETF印花税零；压力情景同时把费率与最低费加倍为万十/10元。现金不计息，分红应收/到账和已知份额折算均入账，期末不虚构清仓。只模拟收盘成交，未包含额外滑点、盘口成交与开盘延迟风险。

每个区间独立从空仓一万元开始，非计划交易日等待下一月调仓，不继承此前仓位。六月账户与全年账户从六月截取的收益不同。

## 净收益对照

'''
    text += formatted(returns.reset_index(), ['原版','被动500','延续仓小额500'])
    text += '''

**本轮结论：优先保留被动500候选，不扩大过滤范围。** 近五年被动版比原版多717.20元，其中直接少佣金245元、其他持仓/资金路径多472.20元；扩展版只比被动版再多69.20元，而最大调仓后单ETF目标偏差约从3.89%升至5.42%。这不是月内最大偏差，也不是相对原版实际仓位偏差，两组本来都有整手误差。近三年扩展仅再多30.10元，近一年及2026完全相同；较早2014/2015受限诊断中反而更差，长历史受限回放也明显弱于被动版。

2022年被动版只改善6元：少付40元佣金，却被其他持仓路径抵消34元，仍亏11.166%。2023年由−0.167%变+0.643%，但夏普仍负，未跑赢当时国债代理的收益要求。今年六月起由−1.761%变−1.165%，仍亏损。**执行效率改善不能冒充弱市盈利问题的解决。**

本轮没有提出经验证更强的新选行业因子。更宽松的候选通过近年收益对照，却没有表现出足以抵偿配置偏离的优势，保留失败/无显著额外价值结果更合适。下面金额分解满足“期末多赚=少付佣金+其他路径贡献”；其他路径包括权重、整手、现金以及省费再投入，并非纯Alpha。

'''
    text += formatted(attribution, ['max_single_weight_gap'])
    text += '\n\n![独立账户收益](account_comparison.png)\n\n![回撤](drawdown_comparison.png)\n\n## 逐年独立一万元账户\n\n'
    text += formatted(annual.reset_index(), ['原版','被动500','延续仓小额500'])
    text += '''

2010—2013尚无可执行归档目标；2014—2019均有缺信号月份，不作正式绩效结论。特别是2016/2017的零收益来自缺信号后现金等待，**不是成功躲过市场下跌**。2020—2026有完整月度归档，被动版七个年度的净收益点估计都高于原版；2026仅到11月18日。七年不是七个真正独立样本外，也未对全部历史多重尝试作校正。

## 成本压力

'''
    text += formatted(stress, ['base_return','candidate_return'])
    text += '\n\n加倍费用后被动过滤在这些区间仍好于原版，但六月账户仍负。这里没有同时改变成交价格，不能冒称已通过全部成交可行性压力。\n\n## 完整指标\n\n'
    text += formatted(metricview, percentmetrics)
    text += '\n\n净收益/年化/波动/Alpha/最大回撤为比例；Beta、夏普无量纲，换手为区间单边倍数；rebalance_days不含首建仓，orders含首建仓订单，计划调仓为月度。完整CSV另列实际调仓日数除以年数的实现频率。\n\n### 完整年份的全部指标\n\n'
    text += formatted(annualmetrics, percentmetrics)
    benchmark=pd.read_csv(OUT/'benchmark_metrics.csv')
    text += '\n\n### 同起点沪深300ETF买持账户\n\n'+formatted(benchmark[benchmark.account.isin(windows)][['account','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','turnover','rebalance_days','orders','fees']],percentmetrics)
    text += '\n\n基准各区间也从一万元开始，区间首日收盘买入、100份取整、实际扣佣金，之后持有含现金分红，不月度归一化；曲线与策略使用同一截止日。2010档因510300尚未上市，完整窗口账户基准不可计算，不用后发产品回填。Alpha/Beta回归仍用约定的ETF复权日收益，而非这个含佣金现金买持账户。\n\n### 回撤及修复\n\n'
    text += formatted(repairs)
    text += '''

recovery为空表示期末未修复；unrecovered_observation_days是谷底以后观察交易日，不是已完成的修复期。首日初始本金纳入高点。完整逐年修复日期和天数保存在metrics.csv。

年化按自然日复利；波动和夏普按252交易日。中国1年国债使用历史已知滞后收益率，而非零利率；本轮合并本地国债数据，最后源日期2026-11-11，在14日容忍内沿用。Alpha/Beta是日净收益对510300.SH复权日收益、双方减相同无风险收益的带截距OLS，Alpha为日截距×252；**它不是多风格中性后的纯Alpha**。长历史基准ETF尚未上市的早期日期没有回归标签，metrics.csv单列回归观察起点和数量，不将局部回归伪装成完整2010指标。日风险统计沿用相邻日终净值口径；首日费用进入总收益，首个相邻日之前没有日收益标签。

## 样本覆盖与限制

'''
    text += '```json\n' + json.dumps(coverage, ensure_ascii=False, indent=2) + '\n```\n\n'
    text += '''本地目录1870只，冻结原策略元数据720只；本轮为执行差异实验，保留其全部历史归档目标，不为了扩池同时改变选行业。实际历史入选61只ETF、61个benchmark名称及28类行业代理；加基准共62只行情进入现金账本。名称数不等于已核实的历史独立指数数。目录中1150只不在冻结元数据内，不视为“劣质排除”，本轮不评价它们，亦不声称完成全市场新策略选股回测。退市、改跟踪指数等原归档可得性仍受旧数据限制。

202个月度计划中114个月有有效目标、88个月缺信号；2014-06-03才首次可建仓。2010档的曲线与数值只是缺信号按原引擎清出/空仓处理的**受限回放**，不是完整2010以来的策略可交易业绩。每月缺信号原因原文、选中ETF数量及广度见monthly_coverage.csv；原始逐月全部合格候选池数量未归档，记未知，不能用每月选中五只替代候选池。缺口主要由两基准可得性、历史/份额预热及合格行业不足造成，具体原因以文件记录为准。没有重新抓取并完整重建缺失资格，本轮不粉饰这个限制。

'''
    text += formatted(times)
    reasons = pd.read_csv(OUT / 'monthly_coverage.csv').groupby('status').size().rename('月份数').reset_index()
    text += '\n\n### 月度目标有效性与缺失原因\n\n' + reasons.to_markdown(index=False)
    text += '''

原目标文件哈希保存在coverage.json，所有实验完全同池同信号。2026全年与六月三种规则均与独立逐日现金/持仓/PnL账本核对，每日净值和总费用相符；账本检查现金不负、分红及份额折算、逐日损益勾稽。边界测试确认初买、新买、全卖不拦截，500元边界执行。其他年份使用同一快速引擎与公司行为审计，不声称逐年另建独立账本核对。

## 下一步的优先级

1. 执行层继续保留被动500候选；未经用户确认不改原实盘。以后应在固定规则与更真实成交条件下继续累积记录，不能靠旧样本里多试阈值强化信心。
2. 弱市问题单独立项：分别评估可投资行业的绝对收益、相对市场收益和交易净收益。先用广ETF池确认机会持续的事前信息，再考虑改变S001低波分支，不把未来赢家标签作为信号。
3. 市场坐标继续服务解释与风险：优先验证H对未来波动幅度/相对价差尾部的增量，而不是强迫三个坐标都预测涨跌；检验P关系信息能否改善组合重复暴露的估计。旧最小方差方案已失败，新的风险估计也必须证明其收益代价。
4. 如研究同指数产品替代，先给相同持仓指数下的最低订单成本/可成交性对照；在现货账户里，它是交易载体选择，不包装成市场中性套利。未达到这一步前，不添加价差交易。

## 主要研究证据入口

- [当前S001](../../../个人量化库/策略库/广度择势.md)；[被动小额执行候选](../../../个人量化库/策略库/执行候选_被动再平衡.md)
- [2026原策略逐月损益和六月独立账户](../review_strategy_2026_results/广度择势2026年表现回顾.md)
- [A与执行频率](../../../个人量化库/策略库/研究备忘_A与交易时机.md)
- [协方差配权失败与共同风险](../research_portfolio_common_risk_results/购买组合共同风险与配权验证.md)
- [弱市机会地图](../research_weak_opportunity_map_results/弱市行业ETF与个股机会地图.md)
- [全状态内部结构模型](../research_allstate_internal_model_results/全状态内部结构与弱市机会研究.md)
- [原P/D/H定义](../../../个人量化库/因子库/周度市场三坐标.md)
- [ETF相对波动](../research_etf_relative_dynamics_results/ETF共同波动与相对偏离研究.md)；[净值和入场时点核验](../research_etf_pair_nav_audit_results/ETF价差回摆的净值与时点核验.md)
- [市场坐标与配对关系](../research_coordinates_pair_dynamics_results/市场坐标系与ETF相对波动.md)；[坐标变化的增量检验](../research_coordinate_relationship_changes_results/坐标变化与ETF联动延续检验.md)

[本轮全部指标](metrics.csv) · [配对成本分解](paired_comparison.csv) · [逐月覆盖](monthly_coverage.csv) · [独立账本检查](independent_ledger_checks.csv) · [过滤边界检查](boundary_checks.json)
'''
    path = OUT / '阶段研究总结与策略改良回测.md'
    path.write_text(text, encoding='utf-8')
    print(path)


if __name__ == '__main__':
    main()
