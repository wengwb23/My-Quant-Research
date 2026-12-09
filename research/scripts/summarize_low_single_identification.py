"""Summarize mechanism evidence without promoting the historical best rule."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_low_single_identification import OUT
from research_leadership_participation import hashes

def main():
 m=pd.read_csv(OUT/'metrics.csv');rs=pd.read_csv(OUT/'random_summary.csv');random=pd.read_csv(OUT/'random_controls.csv');trace=pd.read_csv(OUT/'selection_trace.csv')
 full=m[m.test.eq('full')];standard=full[full.cost.eq('standard')].set_index('rule')
 exclusions=['bank','transport','utilities','realestate','bank_transport_utilities_realestate'];pairs=[]
 for cost,g in full.groupby('cost'):
  g=g.set_index('rule')
  for excluded in ['none']+exclusions:
   one='half1' if excluded=='none' else 'half1_no_'+excluded;five='half5' if excluded=='none' else 'half5_no_'+excluded
   pairs.append(dict(cost=cost,excluded=excluded,one_return=g.at[one,'net_return'],five_return=g.at[five,'net_return'],difference=g.at[one,'net_return']-g.at[five,'net_return']))
 paired=pd.DataFrame(pairs);paired.to_csv(OUT/'paired_exclusions.csv',index=False)
 leave=[]
 for (test,cost),g in m[m.test.str.startswith('omit_')].groupby(['test','cost']):
  p=g.set_index('rule');leave.append(dict(omitted_year=int(test[5:]),cost=cost,half1_minus_full5=p.at['half1','net_return']-p.at['full5','net_return'],half1_minus_half5=p.at['half1','net_return']-p.at['half5','net_return']))
 leave=pd.DataFrame(leave);leave.to_csv(OUT/'leave_year_differences.csv',index=False)
 # Recompute randomized counts directly from all executed paths.
 for r in rs.itertuples():
  g=random[(random.pool==r.pool)&(random.cost==r.cost)]
  assert len(g)==500 and int(g.net_return.ge(r.candidate_return).sum())==r.at_or_above
  assert np.isclose(g.net_return.lt(r.candidate_return).mean(),r.conditional_rank_fraction)
 # Independent fixed-bank trace check and joint exclusion audit against explicit strings.
 bank=trace[trace.rule.eq('half_bank')];bank_months=int(bank.target_exposure.gt(0).sum())
 assert bank.loc[bank.target_exposure.gt(0),'categories'].eq('bank').all()
 ex=trace[trace.rule.eq('half1_no_bank')];assert not ex.categories.fillna('').str.split(',').map(lambda s:'bank' in s).any()
 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(2,2,figsize=(14,9),constrained_layout=True)
 for i,pool in enumerate(['all','bottom5']):
  g=random[(random.pool==pool)&(random.cost=='standard')];candidate=standard.at['half1','net_return']
  ax[0,i].hist(g.net_return*100,bins=25,color='#70a8c4',edgecolor='white');ax[0,i].axvline(candidate*100,color='#cc4331',lw=2,label='最低波第一名候选')
  ax[0,i].set(title='同仓位随机选一只：'+('全行业池' if pool=='all' else '低波前五只'),xlabel='全期净收益（%）',ylabel='路径数');ax[0,i].legend(fontsize=9)
 p=paired[paired.cost.eq('standard')];ax[1,0].bar(range(len(p)),p.difference*100,color='#367f9d');ax[1,0].set_xticks(range(len(p)),['原池','剔除银行','剔除运输','剔除公用','剔除地产','共同剔除四类'],rotation=15)
 ax[1,0].axhline(0,color='grey',lw=1);ax[1,0].set(title='同池半仓一只减半仓五只',ylabel='累计净收益差（百分点）')
 p=leave[leave.cost.eq('standard')].sort_values('omitted_year');ax[1,1].plot(p.omitted_year,p.half1_minus_full5*100,'o-',label='半仓一只减原满仓五只');ax[1,1].plot(p.omitted_year,p.half1_minus_half5*100,'o-',label='半仓一只减半仓五只');ax[1,1].axhline(0,color='grey',lw=1)
 ax[1,1].set(title='把指定年份全部改为现金后的比较',xlabel='被剔除年份',ylabel='剩余全期净收益差（百分点）');ax[1,1].legend(fontsize=9)
 fig.suptitle('低广度半仓一只：银行配置比“最低波第一名”更值得解释\n原广度与高广度配置固定｜历史机制检验，未改实盘',fontsize=14)
 fig.savefig(OUT/'single_identification.png',dpi=160);plt.close(fig)
 def pct(v):return f'{v*100:+.2f}%'
 lines=['# 低广度半仓一只：银行依赖与最低波排序识别','','研究日期2026-11-15。固定上一轮候选继续检验，原ETF策略和看板未改。本轮共'+str(len(m))+'个执行账户，其中1000条随机计划各跑标准及压力，共2000个随机账户；共享数据，不是独立样本数量。',
 '','## 阶段判断','','**上一轮候选不能被认定为普遍改良。银行依赖和弱市风险控制，比“最低波第一名具有独特预测力”的解释更有证据。**',
 '', '1. 原池半仓一只净收益261.71%，半仓五只201.52%；低状态排除银行后，两者降为167.05%和168.66%，原优势消失。零成本下排除银行，一只反而落后五只约31.46个百分点。',
 '2. 事后固定银行对照全期331.45%，高于半仓一只261.71%；这说明最低波逐月切换未必优于简单银行配置，但不能据此立即启用固定银行。',
 '3. 标准费用下，在全部行业随机选一只，500条路径有36条超过候选；只在低波前五随机挑，500条有109条超过。最低波第一名不特别突出，不能把其历史优势认证为独立因子。',
 '4. 剔除2022整年后，半仓一只相对原满仓五只由领先39.93个百分点变为落后约1.38个百分点。对原方案的改善明显依赖2022风险控制；对半仓五只的优势则逐个剔除年份后仍保留，二者是不同问题。',
 '','## 规则如何保持可比','','行业剔除仅发生在B<70%的低状态候选名单中：一只和五只都剔除相同类别，均保留50%ETF目标仓位；高状态原五只、A双窗口及30/25/20/15/10完全不变，广度本身也不重算。银行、运输、公用事业、地产按上一轮选择频率确定，未按本轮收益挑行业。共同剔除四类为较强敏感性，不能视为另一独立验证。',
 '', '另设同样50%低状态仓位的第二低波、第五低波以及固定银行对照。固定银行仅用当时可投行业代表，缺银行时留现金；'+f'58个低广度月份中银行可用{bank_months}个月。'+'固定银行是看见银行频繁入选后增加的事后机制对照，不是预先独立发现。',
 '', '每个随机计划在每个低状态月独立均匀抽一只ETF：全池500条、当月低波前五500条。所有高状态计划与候选一致。逐条运行真实费用、100份整手、现金和分红拆并账本，因此随机对照包含不同换手与路径影响。它没有匹配候选的行业频率、持仓持续性或风格；不能识别因果。',
 '', '标准每边万五/最低5元，ETF印花税0；压力每边万十/最低10元、额外延后1交易日开盘、双边15bp不利滑点。原500元被动调整过滤共同保留。每个独立年度从空仓1万元开始，现金不计息；国债历史利率用于风险指标。标准全期2020-01-02—2026-11-02，压力到11-03。',
 '','## 全期标准账户','','| 方案 | 净收益 | 年化 | 波动率 | 夏普 | 年化α | β | 最大回撤 | 费用元 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in full[full.cost.eq('standard')].itertuples():lines.append(f'| {r.rule} | {pct(r.net_return)} | {pct(r.cagr)} | {r.volatility:.2%} | {r.sharpe:.3f} | {pct(r.alpha)} | {r.beta:.3f} | {r.max_drawdown:.2%} | {r.fees:.1f} |')
 lines+=['','完整metrics.csv保留标准、压力和零成本账户的全部指标，包含回撤修复、未修复观察期、换手倍数及实际调仓天数。α是对300ETF日超额收益的回归年化截距，不是Barra纯α。所有候选都有行业暴露。',
 '','## 剔除行业后，同仓位比较','','| 成本 | 低状态排除类别 | 半仓一只净收益 | 半仓五只净收益 | 一只减五只 |','|---|---|---:|---:|---:|']
 for r in paired.itertuples():lines.append(f'| {r.cost} | {r.excluded} | {pct(r.one_return)} | {pct(r.five_return)} | {r.difference*100:+.2f}个百分点 |')
 lines+=['','排除银行使原候选收益下降约94.66个百分点，这是允许替代行业与费用路径变化的反事实，不是精确的“银行贡献”。排除地产后收益更高也如实保留，但不能据此删除地产：这个结果仍是事后剔除检验，若继续挑不利行业就会再度拟合历史。共同排除四类后还有正的同仓位差，但不能抵消单独排除银行失败这一主要结果。',
 '','## 随机对照','','| 随机池 | 成本 | 候选净收益 | 随机中位数 | 随机5%—95%分位 | 超过或等于候选 | 候选条件分位 |','|---|---|---:|---:|---|---:|---:|']
 for r in rs.itertuples():lines.append(f'| {r.pool} | {r.cost} | {pct(r.candidate_return)} | {pct(r.random_median)} | [{pct(r.random_p05)},{pct(r.random_p95)}] | {r.at_or_above}/{r.n} | {r.conditional_rank_fraction:.1%} |')
 lines+=['','这里的条件分位只是这批历史与指定随机计划的排名。尾部比例加一修正也保存random_summary.csv，但不视为校正研究选择后的p值，更不能说有92.8%概率未来有效。全池候选仍处于较高分位，说明不能简单判定最低波毫无信息；前五随机对照则削弱“第一名特别好”的证据。',
 '','## 留一年检验','','将指定年份全部持现金，各方案共同退出，下一年按规则恢复；保留日历、现金与交易路径，没有直接删除收益日。年间现金0收益仍承担无风险机会成本，因此不是将剩余年份拼成独立回测。',
 '', '| 成本 | 剔除年份 | 半仓一只减原满仓五只 | 半仓一只减半仓五只 |','|---|---:|---:|---:|']
 for r in leave.itertuples():lines.append(f'| {r.cost} | {r.omitted_year} | {r.half1_minus_full5*100:+.2f}个百分点 | {r.half1_minus_half5*100:+.2f}个百分点 |')
 lines+=['','2022剔除使对原满仓的优势消失，支持检查减仓的弱市风险收益，而不支持将全部改善命名为新选行业α。逐年剔除高度相关，也受样本长度与交易边界影响，不以七次方向当独立七票。',
 '','## 近期与固定银行：不挑冠军','','| 独立区间（标准成本） | 原满仓五只 | 半仓五只 | 半仓一只 | 固定半仓银行 |','|---|---:|---:|---:|---:|']
 for test in ['2020','2021','2022','2023','2024','2025','2026','2026_Jun']:
  g=m[(m.test==test)&(m.cost=='standard')].set_index('rule')
  lines.append('| '+test+' | '+' | '.join(pct(g.at[name,'net_return']) for name in ['full5','half5','half1','half_bank'])+' |')
 lines+=['','6月起半仓一只亏4.45%，原满仓亏2.62%；固定银行同期赚6.20%是事后对照，不构成下次还应买银行的依据。不能仅因近期及全期都好便改成固定银行。需要区分银行行业风险、估值/分红/利率等可能机制；这些具体风格本轮尚未测量，不直接贴高股息或利率因子标签。',
 '','## 决策','','保留原实盘。将半仓一只从“可能全面改良”降级为“行业集中与费用背景下的历史候选”。继续研究的重点应是低广度时为何银行相对有利，以及这种优势是否跨时期、是否超出一般低β与行业暴露；先解释再谈是否加入配置。',
 '', '尚未覆盖更古早或扩容池，也没有真实新增样本。历史数据不变、反复提出新问题，仍有研究层面过拟合风险。本轮完整保存失败与有利结果，不增加剔除地产或固定银行实盘规则。',
 '', '[图表](single_identification.png) · [全部账户](metrics.csv) · [随机控制明细](random_controls.csv) · [选择名单](selection_trace.csv) · [核验](checks.json)']
 (OUT/'验证结论.md').write_text('\n'.join(lines),encoding='utf-8')
 protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'));assert hashes()==protocol['live_before']
 checks=json.loads((OUT/'checks.json').read_text());checks.update(random_counts_independently_recomputed=True,fixed_bank_trace_checked=True,no_bank_trace_checked=True,bank_eligible_months=bank_months)
 (OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
 print('REPORT AND AUDIT PASSED; bank eligible months',bank_months)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
