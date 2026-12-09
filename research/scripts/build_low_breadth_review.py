"""Combine the resilience information audit and its failed/sensitive cash rules."""
from pathlib import Path
import json
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
MECH=ROOT/'research/results/research_low_breadth_resilience_results'
OUT=ROOT/'research/results/research_low_breadth_resilience_accounts_results'


def percent_table(frame):
    frame=frame.copy()
    for c in frame:
        if pd.api.types.is_numeric_dtype(frame[c]):
            frame[c]=frame[c].map(lambda v:f'{v:.2%}')
    return frame.to_markdown(index=False)


def main():
    stats=pd.read_csv(OUT/'metrics.csv')
    standard=stats[stats.cost.eq('standard')]
    returns=standard.pivot(index='window',columns='rule',values='net_return')
    rows=['近五年','近三年','近一年','2022独立','2023独立','2026六月']
    returns=returns.reindex(index=rows,columns=['原策略','广池低波','广池抗跌','抗跌行业分散'])
    stress=stats[stats.cost.eq('double')].pivot(index='window',columns='rule',values='net_return').reindex(index=['近五年','近三年','近一年','2026六月'],columns=returns.columns)
    mechanism=pd.read_csv(MECH/'summary.csv').set_index('rule')
    covariance=pd.read_csv(MECH/'IC_summary.csv').set_index('factor')
    scope=pd.read_csv(OUT/'mixed_scope_sensitivity/metrics.csv')
    scope=scope[scope.cost.eq('standard')&scope.rule.eq('广池低波')].set_index('window')
    cov=json.loads((OUT/'coverage.json').read_text())
    mcov=json.loads((MECH/'coverage.json').read_text())
    features=pd.read_parquet(MECH/'analysis_panel.parquet')
    mappings=pd.read_csv(ROOT/'research/results/research_weak_industry_participation_results/ETF_theme_mapping.csv').set_index('key').industry
    proxy=features.key.map(mappings)
    cov['selected_target_ETF_union']=cov.pop('executed_ETF_union',cov.get('selected_target_ETF_union'))
    cov.pop('source_known_industry_proxy_groups',None);cov.pop('source_unmapped_index_name_groups',None)
    cov['mechanism_source_known_industry_proxy_groups']=int(proxy.nunique())
    cov['mechanism_source_unmapped_index_name_groups']=int(features.loc[proxy.isna(),'key'].nunique())
    (OUT/'coverage.json').write_text(json.dumps(cov,ensure_ascii=False,indent=2))
    summary='''# 低广度怎么办：逆势韧性、广池低波与行业分散的阶段结论

2026-11-25整理。**本轮没有找到足以替换S001低广度分支的统一增强规则。** 完成了新的条件收益拆解与四组现金回测，能把失败原因说得更具体；不因某年改善就改实盘。账户固定到2026-11-13，使用与广池原生行情一致的共同截止日，不能与上一轮11月18日数字直接相减。

## 本轮实际尝试了什么

第一步，从过去60日里抽出大盘下跌日，检验抗跌是较小市场暴露，还是扣除两类市场代理后仍存在条件均值差。后者C=下跌日残差均值−非下跌日残差均值，斜率沿用原A的252/60日OLS均值。对原B<70%的周，做同池控制和2020—2026年度向前预测。

第二步，以原策略为控制，强势分支/广度/月频/成交时点/本金/费率不变，低广度分别使用：原行业低波、较广A股指数池低波、较广A股池过去大盘下跌日表现最好的五只。第三步看到军工重复风险后，追加抗跌行业分散，只对已知行业去重；这是事后启发的探索候选，不能当独立样本外。

## 最终净收益

四个方案均从一万元现金独立开始，买卖佣金各万五、每笔最低5元、100份整手、ETF印花税零；目标首次执行前留现金，期末不强制清仓。

'''
    summary+=percent_table(returns.reset_index())
    summary+='''

2010请求也保留在完整报告与CSV，但88个月原归档无目标，2014年才首次可执行，该档只能作受限回放，不能拿它证明长期可交易能力。2020—2026逐年独立账户与全部规定指标已保存，不只展示2023这个有利年份。

## 真正新增的认识

**1．“曾经抗跌”不是一种固定的安全属性。** 2022年1月，抗跌排序同时选了512670、512660、512710三只军工ETF，合计60%目标仓位。它们当时的市场下跌日表现较好，后来仍可共同下跌。这不是三类独立机会。指数代码不同、文本名称不同，都不能代替经济风险分散。

**2．简单去除行业重复，确实缓解某些集中损失，但会舍弃热点集中带来的收益。** 2022年由抗跌版−22.64%改善至分散版−13.81%，仍落后原版−11.23%；2023年抗跌版+13.13%，行业分散后只+0.72%。收益与分散之间的取舍真实存在，不能称为全面增强。

**3．把共同市场影响扣得更干净，没有自动得到更会赚钱的信号。** 193个共同低广度周，C排序的后四周平均毛收益约−0.07%，低波约+0.56%；给控制模型加入C，所选五只的平均毛收益变化约−0.025个百分点，不确定区间跨零。控制趋势、波动、Beta和A后，C的排名相关约−0.0047，区间跨零。它没有通过独立信息筛选。

**4．跨市场和风格暴露会让“低波改善”的解释发生变化。** 逐项审计后发现，富时中国国企开放共赢指数包含A股与港股，粤港澳大湾区创新100也包括港股通股票，不能归为纯A股内部选择。主表剔除这两类，旧混合范围保留为敏感性对照。不能把两组差异全归因于港股，指数的A股部分、国企风格、资金路径和费用也同时变化。

'''
    scope_compare=pd.DataFrame({'区间':['近五年','2026六月'],
        '含已知跨市场指数的广池低波':[scope.at[x,'net_return'] for x in ['近五年','2026六月']],
        '剔除后A股主样本广池低波':[returns.at[x,'广池低波'] for x in ['近五年','2026六月']]})
    summary+=percent_table(scope_compare)
    summary+='''

这些是资产范围敏感性，不能从中挑收益较好的范围再回填历史。两类指数定义见[富时中国国企开放共赢ETF招募说明书](https://www.sse.com.cn/disclosure/fund/announcement/c/new/2025-04-21/517180_20250421_6CTO.pdf)及[湾区创新100ETF官方披露](https://static.cninfo.com.cn/finalpage/2024-11-29/1221879722.PDF)。

**5．近年总收益优势尚不足以证明有效。** 纯A股广池低波近五年由95.61%到98.92%，近三年107.43%到113.47%，但近一年由23.31%降至16.00%；2022也更差。费用加倍后，其近五年结果反而低于原版。没有稳定跨期优势，原策略本次不改。

## 费用压力

同时把佣金费率/最低费加倍为万十/10元，其余完全一致。未声称加倍费用包含滑点和实际盘口冲击。

'''
    summary+=percent_table(stress.reset_index())
    summary+='''

## 对下一步研究的约束

- 把低广度机会明确分成：较低市场暴露带来的相对抗跌、某个行业自己的持续趋势、以及下跌后的阶段反弹。这三者可以同时出现，单个“抗跌分数”容易混淆。
- 分开检验“选对方向”和“承担多少重复风险”。本轮证明了集中风险会放大失败，也证明去重可能牺牲盈利；下次不能只看候选的累计收益。
- 新信息优先考虑盈利/股息与估值变化这类经济锚，或能区别行业趋势和反弹的独立证据，先验证增量，不继续只重排过去收益就宣布弱市已解决。股息与国企身份也不保证本金安全。
- 保留原S001与此前被动小额再平衡候选。本轮新选法、行业分散和跨市场范围都只入研究档案，不改实盘和看板。

## 数据审计与可复现性

'''
    summary+='```json\n'+json.dumps(cov,ensure_ascii=False,indent=2)+'\n```\n\n'
    summary+=f'机制研究实际低广度覆盖{mcov["low_B_ETF"]}只ETF、{mcov["low_B_indexes"]}个指数名称组；共同193周，因任一事前选定组合缺未来标签，32周不进入组合对照，不补选。现金账户逐月事前池规模、陈旧天数与原B见monthly_pool.csv。名称/指数代理不等于独立经济行业，退市覆盖与历史更名/指数变更记录仍不完善。\n\n'
    summary+='''20日成交额至少5000千元复用原S001门槛，是发现不活跃ETF缺报价后的执行修订，未按未来缺失名单剔除；同指数别名去重也在本轮审计后明确，两者均不冒称事前冻结。对同一指数的上证50/180全称别名及精确匹配代码先合并，按已知历史流动性选代表；未知映射不猜测合并。原始四周机制诊断与可交易账户的可用池不同。

分红冲突按[512390分红公告](https://www.sse.com.cn/disclosure/fund/announcement/c/new/2024-06-19/512390_20240619_1FIK.pdf)核对为每份0.1818元，未重复入账；512040的1:2折算按[拆分公告](https://www.sse.com.cn/disclosure/fund/announcement/c/new/2023-09-27/512040_20230927_B1UN.pdf)补充。研究副本没有改写原始数据或实盘折算文件。

持有期四个缺报价记录仅发生在非调仓日，按上一已知收盘估值并留痕，原始成交价格从不填充；任何计划成交日缺原始报价都会停止回测。本轮2021、2022、2023和2026六月共16组逐日现金/PnL账本核对通过，不只比期末值。所有已用旧历史不构成新增样本外，探索候选未作全研究多重比较校正。

完整报告包含收益率、年化、波动、夏普、Alpha/Beta、回撤峰谷/修复时间、换手和调仓次数。中国1年国债使用滞后已知收益率；Alpha/Beta对沪深300ETF复权超额收益回归，不能称为纯经济Alpha。更多方法与价格约定见下方报告。

![独立现金账户](account_results.png)

![回撤](drawdown_results.png)

[因子定义及信息检验](../research_low_breadth_resilience_results/低广度逆势韧性与独立信息检验.md) · [完整账户报告](低广度广池抗跌与低波现金回测.md) · [全部指标](metrics.csv) · [真实逐月损益](monthly_actual_pnl.csv) · [ETF贡献](ETF_actual_contribution.csv) · [16组账本核对](ledger_checks.csv)
'''
    (OUT/'低广度研究_逆势与分散阶段结论.md').write_text(summary,encoding='utf-8')
    # Keep the account report's headline readable without sacrificing raw audit tables.
    p=OUT/'低广度广池抗跌与低波现金回测.md';text=p.read_text(encoding='utf-8')
    if '本轮结论及审计后的主结果见' not in text:text=text.replace('## 独立账户净收益','本轮结论及审计后的主结果见[阶段结论](低广度研究_逆势与分散阶段结论.md)。未找到跨年份稳定替代原低广度规则的方案。\n\n## 独立账户净收益',1)
    if '[同起点基准账户]' not in text:text+='\n\n[回撤图](drawdown_results.png) · [同起点基准账户](benchmark_metrics.csv)\n'
    p.write_text(text,encoding='utf-8')
    print(OUT/'低广度研究_逆势与分散阶段结论.md')


if __name__=='__main__':
    main()
