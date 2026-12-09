"""Produce the reviewable research note from saved, checked results."""

# Shared project locations and imports, independent of the script folder.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_root = getattr(_layout_sys.modules.get('project_paths'), 'ROOT', None)
if _layout_root is None:
    _layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '_generated.py')).resolve()
    _layout_root = next(p for p in _layout_file.parents if (p / 'project_paths.py').is_file())
if str(_layout_root) not in _layout_sys.path:
    _layout_sys.path.insert(0, str(_layout_root))
from project_paths import ROOT as PROJECT_ROOT, source_path

from pathlib import Path
import json
import numpy as np
import pandas as pd
from research_etf_four_objectives import OUT,plot

LABELS=dict(original='原策略',band_1pct='小额调仓过滤1%',band_halfpct='小额调仓过滤0.5%',half_low='弱市半仓',beta_1='Beta限额1.0',beta_08='Beta限额0.8',beta_12='Beta限额1.2',combined='组合改动')
def table(frame,cols):
 d=frame[cols].copy()
 if 'rule' in d:d['rule']=d.rule.map(LABELS)
 for c in d:
  if c in ['rule','test','cost','wins','n']:continue
  if c in ['beta','sharpe','turnover']:d[c]=d[c].map(lambda x:f'{x:.3f}')
  elif c in ['orders','rebalance_days','fees']:d[c]=d[c].map(lambda x:f'{x:.0f}')
  else:d[c]=d[c].map(lambda x:f'{100*x:.2f}%')
 return d.to_markdown(index=False)

def main():
 m=pd.read_csv(OUT/'metrics.csv');std=m[m.cost.eq('standard')]
 full=std[std.test.eq('full')];rolling=pd.read_csv(OUT/'rolling_comparisons.csv')
 regress=pd.read_csv(OUT/'alpha_2026_models.csv');account=json.loads((OUT/'alpha_2026_account.json').read_text(encoding='utf-8'))
 checks=json.loads((OUT/'checks.json').read_text());assert checks['live_and_original_files_unchanged']
 exposure=pd.read_csv(OUT/'ex_ante_exposure.csv')
 for rule,cap in [('beta_1',1),('beta_08',.8),('beta_12',1.2),('combined',1)]:
  assert exposure[exposure.rule.eq(rule)].estimated_beta.max()<=cap+1e-10
 p=OUT/'rolling_protocol_amendment.json'
 if not p.exists():p.write_text(json.dumps(dict(added_after='Initial annual and full-period results had been examined.',purpose='Check whether cost-filter improvements are spread across monthly start dates.',accounts=70,bootstrap=5000,block=12,selection='No parameter promoted; unadjusted exploratory confidence intervals.'),indent=2),encoding='utf-8')
 sections=['# 广度择势ETF：四项目标的受控验证',
 '研究日期：2026-11-12。冻结实盘策略、每日复核和看板均未改动。',
 '## 判断',
 '最有希望的是减少持仓内的小额机械调仓。弱市减仓改善的是风险承受，而不是自动创造收益。Beta上限降低平均市场暴露，却不能保证极端下跌日的损失上限。2026年收益有真实行业损益支撑，但较高的回归Alpha同时受到基准、风格遗漏和短样本影响。四个目标不能合并成“加一个规则即可全面升级”。',
 '## 账户与研究边界',
 '初始资金1万元，买入100份整数手，月末信号、次月首个交易日收盘成交，卖出后买入；延续原ETF选择、广度分支和排序权重。佣金双边万五、每笔最低5元，ETF印花税为0。分红、拆并份额沿用核验过的实际处理。现金不计利息。Sharpe、Alpha/Beta沿用逐日、滞后可知的一年期中国国债收益率口径。',
 '原历史行业代表池合计70只代码，并非全市场1868只ETF。可比信号起点2020年，标准回测至2026-11-02；联合压力至2026-11-03。没有把2010年少量上市ETF强行当成今天的行业池。扩容数据上的验证仍是独立待办，本文不构成2010年以来的全面验证。',
 '每年重新投入1万元，年度结束于下一年首个调仓日收盘清仓，2026仅为年内；因此不是严格12月31日会计年。近5/3/1年按首个可交易月度入口对齐，精确起止见metrics.csv，非逐日精确周年。70个滚动一年账户起点每次前移一个月，其收益高度重叠，不能当70次独立试验。',
 '## 改动定义与参数来源',
 '### 1. 小额调仓过滤',
 r'同一只ETF仍在目标持仓时，设调仓金额为 $D=|N^*-N|P$，最低佣金为 $F_{min}$，单次调仓的费用预算比例为 $c$。若 $D<F_{min}/c$，保持原份额。',
 '新买入、完全退出和最后清仓始终执行。c取1%和0.5%：标准最低费5元对应500元、1000元门槛；压力测试最低费10元，对应1000元、2000元。门槛随费用变动是预先定义的执行机制。c本身是待验证的容忍度，数学只给出换算关系，不能证明1%最优。忽略小额调仓也会造成持仓权重漂移。',
 '### 2. 弱市半仓',
 '保持原广度分类：B<0.7时仍选择原低波五只，但各权重缩为原来一半，剩余现金；普涨分支不变。0.5属于研究情景，不是推导出的最优比例。这里不重新优化0.7，也不声称弱市半仓是新的择时规律。',
 '### 3. 事前Beta预算',
 r'在信号日，用过去L=60、252个交易日的简单复权日收益分别估计含截距的单市场回归：$r_{i,d}=a_{i,L}+b_{i,L}r_{300,d}+e_{i,d}$，其中 $b_{i,L}=operatorname{Cov}(r_i,r_{300})/operatorname{Var}(r_{300})$。取 $\widehat b_i=(b_{i,60}+b_{i,252})/2$，目标组合 $\widehat b_p=\sum_iw_i\widehat b_i$。',
 r'上限h取0.8、1.0、1.2，单独使用时 $q=\min(1,h/\max(\widehat b_p,h))$，所有原权重乘q。组合改动取 $q=\min(q_{weak},1/\max(\widehat b_p,1))$。',
 '这是对原A排序之外的仓位约束；原A双因子不变。组合改动在任何缩仓月份关闭小额调仓过滤，避免执行过滤阻碍风险缩减。实际100份取整、估计误差、月中波动和权重漂移都会使事后Beta偏离预算。该预算不是尾部保险。',
 '## 全期结果',table(full,['rule','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','fees','orders','turnover']),
 '完整文件还包含最大回撤谷底至修复、峰值至修复时间、未修复观察天数、实际调仓次数、最差单日收益和95%尾部平均损失。turnover为区间单边换手倍数，非年化。风险与修复天数不能只用最终收益替代。',
 '## 逐年重点核验',table(std[std.test.isin(['2021','2022','2023','2025','2026']) & std.rule.isin(['original','band_1pct','half_low','beta_1','combined'])],['test','rule','net_return','beta','max_drawdown','fees']),
 '2022年，小额过滤只改善约0.06个百分点，半仓改善约8.87个百分点，说明主要问题是持续承担下跌风险，不只是手续费。2023年，小额过滤由接近零收益改善至约0.81%，半仓却略亏；因而不能将2021—2023当成同一种亏损机制。2021半仓收益也略低于原版。',
 '2025年Beta限额1.0把事后Beta从1.153降到1.009，仍略高于1；95%尾部平均日收益由-3.49%改善至-2.89%，但最差单日由-6.76%仅改善至-6.72%。因此这一规则对平均暴露有效，对最坏单日仍不足。组合改动该年Beta约0.804、最大回撤约-10.12%，代价是全期收益降低。',
 '## 成本压力与起点稳健性',
 '联合压力：佣金和最低费同时加倍，额外延后一个交易日开盘执行，买价调高、卖价调低各15bp，末日同样移到开盘并加卖出滑点。',
 table(m[m.cost.eq('combined')&m.test.eq('full')],['rule','net_return','sharpe','max_drawdown','fees']),
 table(rolling,['cost','rule','wins','n','mean_return_delta','ci_low','ci_high']),
 'mean_return_delta为候选减原策略的滚动一年收益差；置信区间使用5000次、连续12个月起点为一块的循环区块抽样。未经多重比较校正，且是在看过年度结果后追加的回顾性核验；不能称为样本外胜率。',
 '1%费用预算过滤在标准成本下70个起点有68个优于原版，平均约+0.98个百分点；压力下63个更优，平均约+1.44个百分点。0.5%预算全期标准收益更高，但近一年收益低于原版，压力下滚动改善区间跨零。较大过滤门槛不是越大越好。',
 '过滤1%使全期订单605笔降到527笔，手续费3025元降到2635元；区间换手52.10倍仅降到51.71倍，实际调仓月份仍为81次。主要减少的是小订单，不是行业轮换的大额换手。不能称已经消除了无效行业轮换。',
 '## 2026年Alpha拆解',
 '先分清账户：独立年度1万元账户年内收益+22.93%、年化Alpha约39.68%、Beta约0.647；2020年开始的连续账户在2026年初约24953元，截至11月2日赚6505.3元、期间收益+26.07%。两者因本金、整手、最低佣金和期初持仓不同，不应拼接解释。',
 '连续账户6505.3元净利润已经扣除445元费用，行业损益也已含费用，不再重复扣一次。油气2047元、有色1392.2元、半导体1095.3元、化工865.3元合计5399.8元，约为净利润的83.0%；银行和机械也有正贡献，其他行业存在抵消。这里是实际赚到钱的行业来源，不能直接等同某个纯风格。',
 '为比较模型，统一使用风格代理完整的2026-01-05至09-30共181个交易日、同一个连续账户：',
 regress[regress.term.eq('const')][['model','estimate','ci_low','ci_high','n']].to_markdown(index=False,floatfmt='.4f'),
 '上表Alpha和上下界用小数表示：单市场模型年化40.84%，原双因子37.43%，加Size、Momentum、Liquidity、EarningsYield和Volatility代理后27.14%。三个95%区间都包含零。风格模型R²由25.3%升至45.7%。模型改变使Alpha减少约13.7个百分点，说明遗漏风格有影响；剩余27.1%仍不是已经证明的纯选行业收益。',
 '这些为自建行业内多空风格代理，覆盖有限，非官方Barra；个别风格系数区间较宽。2026单年中，Size系数偏负、盈利收益率偏正，与部分小盘及盈利风格相容，但不足以将收益确定归结为这些风格。回归解释度也不能当成某种风格“贡献了45.7%的收益”。',
 r'年化Alpha定义为 $252\widehat\alpha_d$，其中 $r_{p,d}-r_{f,d}=\alpha_d+\sum_k\beta_k f_{k,d}+\epsilon_d$。它是线性模型的截距年化，不是今年实际多赚39.7%，更不是保证明年能赚39.7%。',
 '同期间按上一日净资产逐日折算的模型损益分解见alpha_2026_model_pnl.csv，可逐项加回实际净损益。截距项和残差仍是模型未充分解释的表现，不应重新命名为可复制的纯Alpha。',
 '## 下一步与保留结论',
 '优先保留“费用预算1%的小额调仓过滤”为候选执行改良，继续固定跟踪并换ETF池复核；暂不据历史样本直接替换冻结版。弱市半仓列为风险偏好选项，不能当收益增强。Beta预算需要与极端损失、相关性集中和持仓行业集中一起评价，当前月频Beta限额尚未解决最坏单日风险。2026需继续做行业/风格中性对照和逐月归因，积累真正新样本。',
 '## 复核与文件',
 f"原版全路径净值复现最大误差：{checks['baseline_nav_parity_max_error']:.1f}元；冻结文件哈希未变：{checks['live_and_original_files_unchanged']}。所有事前Beta预算均满足定义的信号日上限，不能据此保证事后上限。",
 '- metrics.csv：1296条完整账户结果（8规则×2费用场景×81账户区间）。\n- daily_nav.parquet：全部净值路径。\n- rolling_comparisons.csv：滚动起点对比与区块置信区间。\n- ex_ante_exposure.csv：每月事前Beta与目标仓位。\n- alpha_2026_models.csv：同样本风格回归及稳健置信区间。\n- alpha_2026_industry_pnl.csv：2026实际行业损益。\n- alpha_2026_model_pnl.csv：按模型分解的实际金额。\n- protocol.json、rolling_protocol_amendment.json、checks.json：方案与核验记录。',
 '![研究结果](four_objectives.png)']
 assert len(m)==1296
 (OUT/'四项目标验证报告.md').write_text('\n\n'.join(sections)+'\n',encoding='utf-8')
 plot(m)
 print('REPORT',OUT/'四项目标验证报告.md', 'ROWS',len(m),flush=True)

if __name__=='__main__':main()
