"""Summarize the complete budget, defensive-asset and reentry experiment ladder."""
from pathlib import Path
import json
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/research_low_breadth_gold_reentry_results'


def pct_table(frame):
    z=frame.copy()
    for col in z:
        if pd.api.types.is_numeric_dtype(z[col]):z[col]=z[col].map(lambda v:f'{v:.2%}')
    return z.to_markdown(index=False)


def main():
    s=pd.read_csv(OUT/'metrics.csv');base=ROOT/'research/results'
    budget=pd.read_csv(base/'research_low_breadth_position_budget_results/metrics.csv')
    restore=pd.read_csv(base/'research_low_breadth_reentry_budget_results/metrics.csv')
    defensive=pd.read_csv(base/'research_low_breadth_defensive_budget_results/metrics.csv')
    periods=['近五年','近三年','近一年','2022独立','2023独立','2024独立','2025独立','2026独立','2026六月']
    cols=['原配置','月初趋势预算','趋势预算日回补','月初趋势补黄金','黄金加日回补']
    exposure=pd.read_csv(base/'research_low_breadth_position_budget_results/monthly_exposure.csv',parse_dates=['entry'])
    june=exposure[exposure.pool.eq('原行业池')&exposure.rule.eq('趋势预算')&exposure.entry.ge('2026-06-01')][['entry','equity_target']]
    june['entry']=june.entry.dt.strftime('%Y-%m-%d');june=june.rename(columns={'entry':'计划执行日','equity_target':'股票目标比例'})
    text='''# 低广度策略改良：仓位预算、防守资产与回补的完整验证

2026-11-25整理，统一行情/账户截止2026-11-13，以保持广池原生数据完整；不是最新11月25日行情。所有账户独立一万元，100份整手、双侧佣金万五最低5元、ETF印花税零、现金不计息，期末不强制清仓。S001及每日看板均未修改。

## 本轮结论

形成一条值得保留的**弱市缓冲研究候选**：原低广度五行业先按各自20/60日绝对趋势决定投入；空出的预算在黄金趋势合格时买黄金，否则留现金；强势分支、选行业和月频都保留。原行业池近五年净收益95.61%→107.59%，2022由−11.23%→−1.29%，2023由−0.17%→+2.81%；但近三年、近一年和广池对照都没有全面胜出。当前不应按“追求最大超额收益”的偏好直接替换原版。

这条改良更准确的定位是改变所承担的风险：降低股票趋势不佳时的股票暴露，条件性转为黄金价格风险，减少小额交易。它没有证明找到稳定的弱市上涨行业，也不是市场中性或无风险套利。单一股票基准回归Alpha不能解释黄金收益来源。

## 规则可以明确执行

1. 月末照原规则确定B及下一期五只ETF；B≥70%保留原30/25/20/15/10%，不启用以下预算。
2. B<70%时，对每只原低波持仓计算复权简单收益R20、R60，趋势票数T=(1[R20>0]+1[R60>0])/2。原20%目标乘T，因此每只股票ETF目标只能是0%、10%或20%；不把剩余权重重新分给其他股票。
3. 黄金从全部可观察历史黄金现货ETF目录出发，按当时20日平均成交额选择流动性代表，至少60日完整历史、平均成交额5000千元、已上市未退市。先按流动性选代表，再判断该代表R20>0且R60>0。合格则承接剩余预算，不合格就留现金。黄金产业股票ETF不算现货黄金；本地八只现货产品都审查，实际历次流动性代表为518880，并非按未来收益挑它。
4. 信号月末收盘后已知，次月首交易日收盘按100份、真实现金与佣金计算份额，卖后买。候选本身月内不回补、不止损，期末不虚构清仓。

20/60沿用已有观察尺度，等票与双正条件是明确研究设计，0有方向含义；没有声称它们由理论推出最优收益，也没有在本轮搜索最优窗口。黄金条件与日回补的组合是在分别看到实验结果后追加，须算作探索，不能冒称预注册或真正新增样本外。

## 同期净收益：原行业池

'''
    for pool in ['原行业池','广指数池']:
        t=s[s.pool.eq(pool)&s.cost.eq('standard')].pivot(index='window',columns='rule',values='net_return').reindex(index=periods,columns=cols)
        if pool=='广指数池':text+='\n\n## 相同公式在广指数池的对照\n\n'
        text+=pct_table(t.reset_index())+'\n\n'
    text+='''广池控制用上一轮全部可用A股指数代表中的低波目标，而非原28行业去重目标。若同一预算只在某池有效，不能推成普适市场规律。更多重复指数不等于更多独立观察；两池仍共用相同市场历史。

## 每一步解决了什么，又付出什么

**先区分选行业与投入多少。** 纯趋势预算在原池把2022亏损−11.23%缩到−5.36%，2026六月从−2.44%缩到−0.26%；但2024由+32.04%降到+11.24%，主要代价是减少股票参与后漏掉反弹。原低广度固定半仓2022为−2.03%，甚至优于更复杂的趋势预算；不能把减风险自动解释为更会预测。

**同仓位对照说明还存在分配差异，但不稳定。** 原池近五年趋势预算83.52%，相同每期名义股票总比例、均匀缩放原五只的对照72.72%；广池对应72.68%/68.82%。但2026六月广池趋势选择−1.20%，同仓位均匀分配−0.71%。实际仓位还受整手、费用、资金路径影响，Beta不完全匹配；不能将所有差额命名为独立Alpha。

**仅按波动调投入没有足够收益增量。** 以同一当前篮子过去60日波动除以20日波动、上限1来减仓，原池近五年95.84%对95.61%，差约22.50元；广池101.09%对98.92%，也不是显著全面改善。风险预算思路有学术依据，但本轮公式与[Moreira、Muir的波动管理研究](https://www.nber.org/papers/w22208)不是同一策略，也不能把其样本结论直接移植到A股。

**黄金承接改善了部分弱市，不能修复所有阶段。** 原池2022趋势现金−5.36%、趋势黄金−1.29%；2025分别+32.41%/+40.67%，但2026分别+24.21%/+16.73%。近三年原版107.43%、趋势黄金93.91%；收益来源和失效年份必须一起记录。

**更快回补确实找回部分反弹，也会重返假反弹。** 只用现金时，按日回补将2024趋势预算的11.24%恢复到20.27%，仍低于原32.04%；今年六月又从−0.26%变为−1.88%。加入黄金后，日回补2024为23.02%，但2022从不回补−1.29%降至−6.05%。按周回补总体更弱，保留完整失败结果。频率快慢没有消除这项冲突。

**国债ETF还有小账户可实施性约束。** 另审查九只纯国债ETF（含退市），黄金/国债各先选历史流动性代表、再按正趋势和收益/波动评分选一类承接。原池近五年87.70%，落后纯黄金107.59%。部分国债ETF一手100份接近或超过万元，剩余预算买不够则现金保留，不假装按理想比例成交；不同久期也不是现金替代的同一种风险。货币ETF收益分配本轮未审计，不虚构其收入。

## 当前弱市少亏主要靠什么

2026六月独立账户，趋势候选股票目标如下；这些是冻结研究信号，不是11月25日交易指令：

'''
    text+=pct_table(june)+'\n\n'
    text+='''六月、七月目标为现金，直到8月3日才首次实际建仓；当期没有合格黄金买入。账户期末9974.20元，净亏25.80元，10笔订单费用50元，所持ETF价格/分红毛贡献约24.20元。原版同期净亏243.80元、费用180元。候选少亏包含更少股票暴露、持仓差异及更少费用，不能据此声称发现了弱市赚钱的新因子。日回补在这段增加了假恢复参与和费用。

## 成本压力与收益来源边界

费率与最低佣金同时加倍为万十/10元，其余保持，未额外叠加滑点：

'''
    for pool in ['原行业池','广指数池']:
        t=s[s.pool.eq(pool)&s.cost.eq('double')].pivot(index='window',columns='rule',values='net_return').reindex(index=['近五年','近三年','近一年','2026六月'],columns=cols)
        text+='\n'+pool+'：\n\n'+pct_table(t.reset_index())+'\n'
    oldnav=pd.read_parquet(base/'research_stage_execution_review_results/daily_nav.parquet')
    endpoint=oldnav[oldnav.window.eq('近五年')&oldnav.cost.eq('standard')&oldnav.date.eq(pd.Timestamp('2026-11-13'))].set_index('rule').value
    baseline=s[s.pool.eq('原行业池')&s.rule.eq('原配置')&s.cost.eq('standard')&s.window.eq('近五年')].iloc[0]
    assert abs(endpoint.at['原版']-baseline.final)<1e-6
    passive_return=endpoint.at['被动500']/10000-1
    text+=f'\n另外，已有被动500执行候选在同一11月13日期末为{passive_return:.2%}，并非本轮95.61%的完整执行原版。两次请求起点相差三个现金日，但首次实际建仓均为2021-12-01，原版期末已核对一致；这里只比较期末收益，不冒称同口径夏普。黄金候选107.59%相对它的增量约4.85个百分点，不能把全部11.98个百分点都称作超越已有执行候选。\n'
    text+='''
原池近五年黄金候选加倍费用后77.46%，原版54.55%；频繁回补方案的优势则明显被费用消耗。原池黄金候选标准成本手续费1676.21元、334单，原版2235元、447单。期末收益差不能简单全部归因于省佣金，因为整手、持仓资金、黄金收益及后续复利路径也变了。

原池近五年：原版/黄金候选年化收益14.38%/15.75%，年波动20.67%/17.21%，夏普0.698/0.872，回归Beta0.825/0.421，回归Alpha16.11%/15.87%，最大回撤23.82%/13.39%。Alpha并未同步升高；含黄金后的股票基准回归也不能称纯择时能力。完整各年、修复日期、换手及实际调仓频率在各实验metrics.csv。

## 覆盖、执行核对及下一步

原元数据720只，固定原历史行业目标61只；广池冻结前来源覆盖467只历史ETF、358指数/名称组，逐月当时可用性、去重与成交额限制沿用上一轮。最新本地ETF目录1870，股票目标与黄金/国债目录分层，不能为了数量混入无关资产。2010请求仍有88个月原归档缺目标、2014年才首次可执行，仅受限回放，未当正式长期业绩。

四份实验均有近5/3/1年及2020—2026逐年独立一万元账户，统一截止11月13日。中国1年国债使用历史滞后已知值；现金实际不计息。Alpha/Beta按510300ETF复权日超额收益OLS，日截距乘252。最大回撤含初始资金；修复未完成不伪填日期。四份合计76组独立现金/持仓/PnL日账本通过，首次实际成交、费用和调仓日数与快速引擎逐日一致；初始等待现金不冒充一次建仓。

回补只买趋势票数增加的原股票ETF；黄金筹资版的回补卖单只能是原黄金，不能卖其他股票；没有变动的权重不因为检查而再平衡。零权重且未持有的无报价ETF不需成交，已修正此判断并做边界核验；真实非零买卖若缺报价仍拒绝回测，不用旧价编造成交。日内不可成交、滑点和真实盘口仍未模拟。

全部历史已被多次探索；黄金承接和回补是根据先前失败机制逐步提出，不能用这个过程宣称样本外显著提升。尤其广池收益和2024/2026反例尚未通过“最大超额收益”目标，暂保留为弱市缓冲候选，不替换S001或看板，也不叠加此前E003小额过滤来掩盖本轮预算本身的作用。

下一步重点是：用真正新增时段检验黄金候选的增量；获得独立信息区分股票的趋势恢复与假反弹。继续对着这些相同价格窗口调整阈值，不能提供新的机制证据。

![原池各候选收益](nav_原行业池.png)

![原池回撤](drawdown_原行业池.png)

[月度投入预算与同仓位对照](../research_low_breadth_position_budget_results/低广度月度仓位预算回测.md) · [现金/黄金/国债](../research_low_breadth_defensive_budget_results/趋势预算后现金黄金与国债的回测.md) · [纯股票周/日回补](../research_low_breadth_reentry_budget_results/低广度月初预算与单向回补回测.md) · [黄金与回补组合完整报告](低广度趋势黄金与日回补回测.md) · [组合全部指标](metrics.csv) · [同区间沪深300现金基准](../research_low_breadth_resilience_accounts_results/benchmark_metrics.csv)
'''
    annual=s[s.pool.eq('原行业池')&s.cost.eq('standard')&s.window.isin([f'{y}独立' for y in range(2020,2026)])].pivot(index='window',columns='rule',values='net_return')
    diff=annual['月初趋势补黄金']-annual['原配置']
    leave=pd.DataFrame([dict(omitted_year='none',years=len(diff),mean_annual_return_difference=float(diff.mean()))]+[dict(omitted_year=year,years=len(diff)-1,mean_annual_return_difference=float(diff.drop(year).mean())) for year in diff.index])
    leave.to_csv(OUT/'annual_paired_leave_one_year.csv',index=False)
    addition='## 完整年份留一敏感性\n\n'+pct_table(leave[['omitted_year','mean_annual_return_difference']])+'\n\n这里只用2020—2025完整自然年独立一万元账户，各年等票比较黄金候选减原版收益；2026未满年不混入。全六年平均差约+2.44个百分点，去掉2025后只剩约+0.38个百分点，去掉2024则约+6.16个百分点。优势大小对少数年份很敏感。这不是删除某年后重跑连续持仓，也不是六个独立样本外，不把均值差复利成年化。\n\n'
    text=text.replace('## 每一步解决了什么，又付出什么',addition+'## 每一步解决了什么，又付出什么')
    correlations=[]
    for pool,g in exposure[exposure.rule.eq('趋势预算')&exposure.breadth.lt(.7)].groupby('pool'):
        correlations.append(dict(pool=pool,months=len(g),pearson=g.equity_target.corr(g.breadth),spearman=g.equity_target.corr(g.breadth,method='spearman')))
    correlations=pd.DataFrame(correlations);correlations.to_csv(OUT/'budget_breadth_correlations.csv',index=False)
    note='另外，本轮趋势投入预算与原广度在77个低广度月份中，原池Pearson/Spearman约0.533/0.523、广池0.543/0.537，相关并不低。它仍属于价格趋势风险预算，**没有满足此前寻找与广度低相关的独立弱市坐标这一目标**；不能把它包装成新的独立市场维度。\n\n'
    text=text.replace('## 覆盖、执行核对及下一步',note+'## 覆盖、执行核对及下一步')
    text=text.replace('## 本轮结论','后续[过拟合与收益来源审计](../audit_low_breadth_gold_sources_results/过拟合风险与收益来源详解.md)已收紧判断：不能据此认定可靠升级，需同时看黄金不择时对照与实际费用归因。\n\n## 本轮结论',1)
    (OUT/'低广度改良_仓位黄金与回补阶段总结.md').write_text(text,encoding='utf-8')
    print(OUT/'低广度改良_仓位黄金与回补阶段总结.md')


if __name__=='__main__':
    main()
