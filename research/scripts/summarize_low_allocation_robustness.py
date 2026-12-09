"""Audit allocation robustness, expose concentration, and publish results."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_low_allocation_robustness import OUT,DEFS
from research_etf_frozen_validation import context
from research_leadership_participation import hashes

def main():
 m=pd.read_csv(OUT/'metrics.csv');rolling=pd.read_csv(OUT/'rolling_comparisons.csv');attribution=pd.read_csv(OUT/'concentration_attribution.csv');nav=pd.read_parquet(OUT/'daily_nav.parquet')
 b,g,px,codes=context();plan=np.load(OUT/'plans.npz');rows=[]
 for j,r in enumerate(b.itertuples()):
  if r.breadth>=.7:continue
  low=g[j].sort_values(['vol20','code']);selected=low.iloc[0]
  code=low.index[0]
  # Separately reconstruct the single-name plan and compare to saved code ids.
  k=next(i for i,d in enumerate(DEFS) if d[0]=='low50_1')
  assert plan['ids'][k,j,0]==codes.index(code) and np.isclose(plan['weights'][k,j,0],.5)
  future=px.loc[r.exit,low.index]/px.loc[r.entry,low.index]-1
  rows.append(dict(entry=r.entry,breadth=r.breadth,code=code,category=selected.category,single_return=future[code],five_return=future.iloc[:5].mean(),single_minus_five=future[code]-future.iloc[:5].mean()))
 low=pd.DataFrame(rows);low.to_csv(OUT/'low_state_selection.csv',index=False)
 counts=low.groupby('category').agg(months=('entry','size'),single_return_mean=('single_return','mean'),single_minus_five_mean=('single_minus_five','mean')).sort_values('months',ascending=False)
 counts.to_csv(OUT/'single_name_industry_counts.csv')
 # Independent rolling win counts and differences, also retain all observed starts.
 paired=[]
 for (test,cost),s in m[m.test.str.startswith('rolling')].groupby(['test','cost']):
  p=s.pivot(index='account_start_index',columns='rule',values='net_return')
  for rule in ['low0','low50_5','low50_3','low50_1']:
   d=p[rule]-p.full5
   old=rolling[(rolling.rule==rule)&(rolling.reference=='full5')&(rolling.cost==cost)&(rolling.horizon==int(test[7:]))].iloc[0]
   assert np.isclose(d.mean(),old.mean_delta) and int(d.gt(0).sum())==old.wins
   for start,v in d.items():paired.append(dict(test=test,cost=cost,rule=rule,start=b.iloc[int(start)].entry,delta=v))
 pd.DataFrame(paired).to_csv(OUT/'paired_starts.csv',index=False)
 # Fixed-exposure zero-cost paths isolate selection/price paths from direct fee savings.
 full=m[m.test.eq('full')&m.capital.eq(10000)];standard=full[full.cost.eq('standard')].set_index('rule')
 annual=m[m.capital.eq(10000)&m.cost.eq('standard')&m.test.str.fullmatch(r'202[0-6]')].copy()
 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
 fig,axes=plt.subplots(2,2,figsize=(14,9),constrained_layout=True)
 labels={'full5':'低广度满仓五只','low50_5':'低广度半仓五只','low0':'低广度现金','low50_1':'低广度半仓一只'}
 for rule,label in labels.items():axes[0,0].plot(nav.index,nav[f'10000_standard_{rule}']/10000,label=label)
 axes[0,0].set(title='1万元连续账户净值｜标准费用',ylabel='净值（本金=1）');axes[0,0].legend(fontsize=9)
 p=annual.pivot(index='test',columns='rule',values='net_return');xs=np.arange(len(p))
 for i,rule in enumerate(labels):axes[0,1].bar(xs+(i-1.5)*.19,p[rule]*100,width=.19,label=labels[rule])
 axes[0,1].set_xticks(xs,p.index);axes[0,1].axhline(0,color='grey',lw=1);axes[0,1].set(title='每年重新投入1万元｜2026为年内',ylabel='净收益（%）')
 pp=pd.DataFrame(paired);gg=pp[(pp.test=='rolling12')&(pp.cost=='standard')]
 for rule in ['low0','low50_1']:
  s=gg[gg.rule.eq(rule)];axes[1,0].plot(s.start,s.delta*100,label=labels[rule])
 axes[1,0].axhline(0,color='grey',lw=1);axes[1,0].set(title='滚动一年相对满仓五只的收益差',ylabel='百分点',xlabel='独立账户建仓月');axes[1,0].legend(fontsize=9)
 counts.head(8).months.sort_values().plot.barh(ax=axes[1,1]);axes[1,1].set(title='半仓一只实际选择了哪些行业？',xlabel='低广度月份数',ylabel='历史行业类别')
 fig.suptitle('低广度参与与交易成本：降低仓位≠稳定提高收益\n2020—2026历史探索；各候选尚未通过新样本验证',fontsize=15)
 fig.savefig(OUT/'allocation_robustness.png',dpi=160);plt.close(fig)
 def pct(x):return f'{x*100:+.2f}%'
 lines=['# 低广度仓位：起点、费用与集中度复核','','研究日期2026-11-15。固定候选后共模拟'+str(len(m))+'个账户。原看板和实盘配置保持不变。',
 '','## 主要发现','','1. 低广度减仓主要改善风险，标准费用下并不稳定增加收益。低广度全现金在70个滚动一年起点仅29次超过满仓五只，平均少1.13个百分点；最差一次少29.98个百分点。',
 '2. 成本会改变选择：联合压力下全现金40/70次超过满仓，平均多3.04个百分点，但分块区间跨零，不能确认稳定增益。',
 '3. 半仓一只最低波ETF是值得保留的集中度线索，标准全期净收益更高；但2026年6月以来反而更差，而且没有独立样本外。不得把当前历史最优候选直接升级。',
 '','## 固定规则与成本','','普涨仍为原A双窗筛选、五只按30/25/20/15/10。B<70%时比较：原低波五只满仓、五只75%仓位、五只50%仓位、全现金、最低波三只50%仓位、最低波一只50%仓位。三只/一只是固定敏感性情景，不是推导出的最优持仓数；不在多个排名中选历史收益最高者。',
 '', '每账户从空仓投入1万元；另做10万元全期控制。100份整手、现金限制、核验分红拆并、终点清仓。所有候选共同保留“目标权重未变，过滤不足500元调整”，首次买入和完全退出正常执行。现金收益为0，风险指标用历史中国1年期国债作为无风险利率；没有假定闲钱自动获得国债收益。',
 '', '标准费用：每边万五、最低5元、ETF印花税0，原月初收盘调仓。联合压力：佣金及最低费加倍，执行额外延后1交易日至开盘，买卖各15bp不利滑点，终点也对应延后。无最低费与完全零成本只用于全期归因控制，仍保留100份整手。',
 '', '时间口径：标准全期2020-01-02—2026-11-02；压力到11-03。年度终点为下一年首执行日，2026为年内；6月个人区间本轮也只到11-02，不能混用旧的11-12结果。每个滚动12/24月账户都重新建仓，各70/58个；重叠起点绝不是70/58次独立实验。',
 '','## 全期账户对照','','| 费用 | 低广度方案 | 净收益 | 年化 | 年波动 | 夏普 | 年化α | β | 最大回撤 | 费用元 |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in full[full.cost.isin(['standard','combined'])].itertuples():lines.append(f'| {r.cost} | {r.rule} | {pct(r.net_return)} | {pct(r.cagr)} | {r.volatility:.2%} | {r.sharpe:.3f} | {pct(r.alpha)} | {r.beta:.3f} | {r.max_drawdown:.2%} | {r.fees:.1f} |')
 lines+=['','α/β是全账户日超额收益对沪深300ETF日超额收益回归；不是Barra剥离后的纯α。完整metrics.csv另列最大回撤谷至修复、峰至修复、未修复观察日、换手、实际调仓次数与每年频率、订单、现金平均比例；未修复留空，不能读成0。',
 '','## 不同起点是否支持','','| 持有期 | 成本 | 候选减满仓五只 | 胜出起点/总数 | 平均收益差 | 最差收益差 | 条件95%区间 |','|---|---|---|---:|---:|---:|---|']
 for r in rolling[(rolling.reference=='full5')&rolling.rule.isin(['low0','low50_5','low50_1'])].itertuples():lines.append(f'| {r.horizon}月 | {r.cost} | {r.rule} | {r.wins}/{r.n} | {r.mean_delta*100:+.2f}个百分点 | {r.worst_delta*100:+.2f}个百分点 | [{r.ci_low*100:+.2f},{r.ci_high*100:+.2f}] |')
 lines+=['','区间按账户起点顺序分别12/24个月块长循环抽样5000次，仅作相关历史样本的描述。24个月窗口有效块数很少，区间不能提供可靠的样本外认证。压力下半仓一只区间较好，是同批历史的条件结果，不是多轮研究校正后的发现。',
 '','## 错过反弹与近期表现','','| 独立区间 | 满仓五只 | 半仓五只 | 低广度现金 | 半仓一只 |','|---|---:|---:|---:|---:|']
 for test in ['2020','2021','2022','2023','2024','2025','2026','2021_2023','2026_Jun']:
  s=m[(m.test==test)&(m.cost=='standard')&(m.capital==10000)].set_index('rule')
  lines.append('| '+test+' | '+' | '.join(pct(s.at[r,'net_return']) for r in ['full5','low50_5','low0','low50_1'])+' |')
 lines+=['','低广度全现金2024年少赚约22.14个百分点；这既包含错过低状态的上涨，也包含现金/费用/复利路径差，不能全部叫作一次反弹损失。半仓一只全期虽好，6月起亏4.45%，比满仓五只的−2.62%更差，说明它没有解决当前个人区间的问题。',
 '','## 少持几只：省费还是持仓发生变化？','','所有以下差额以半仓五只为参照。净利润差=直接佣金节省+其他价格、分红、整手及复利路径差，后者不叫纯选股α。不同费用下重跑的反事实不能与此恒等式混为独立因果分解。',
 '', '| 资金 | 成本 | 候选 | 净收益差 | 直接佣金节省元 | 其他路径差元 |','|---|---|---|---:|---:|---:|']
 for r in attribution.itertuples():lines.append(f'| {r.capital} | {r.cost} | {r.rule} | {r.net_return_delta*100:+.2f}个百分点 | {r.commission_saved:.1f} | {r.other_path_delta:.1f} |')
 lines+=['','1万元标准成本，半仓一只比半仓五只终值多约6020元，其中直接佣金少约1151元，其余约4869元。完全零成本下也多约36.04个百分点，所以不是单纯省最低费。半仓三只则零成本落后约4.24个百分点，标准成本小幅领先，费用背景更重要。',
 '', '10万元时半仓一只比半仓五只依然好约33.48个百分点，但佣金反而更多：较大的财富与成交路径会增加比例收费。不能从持仓数量少直接推出总佣金一定少。',
 '','### 单只候选暴露在哪里','','| 行业类别 | 被选月份 | 当月该行业毛收益均值 | 该行业减原低波五只均值 |','|---|---:|---:|---:|']
 for category,r in counts.iterrows():lines.append(f'| {category} | {int(r.months)} | {r.single_return_mean:.2%} | {r.single_minus_five_mean:.2%} |')
 lines+=['','上表是月度计划观察，不等于实际成交持仓天数或精确账户收益归因；较高频次可能意味着行业/风格集中。未来若继续，应在固定半仓一只方案上做剔除主要行业、跨年份和更广池控制，而不是搜索更多K值选冠军。',
 '','## 阶段决策','','继续保留原配置。低广度现金是明确的风险控制对照，并非最大收益目标下的全面替代；半仓一只保留为研究候选，优先解释行业集中和收益贡献。仅把五只一起减半却不减少交易单，最低费依然明显，经济性较弱。',
 '', '本轮并未验证新的广度阈值，也没有验证从市场实时状态自动选择仓位。各候选改变了β、集中度与现金比例，不应只依据夏普排名选方案。下一步用已经固定的候选做留一行业和费用/毛收益归因，再决定是否值得新增规则。',
 '', '[图表](allocation_robustness.png) · [全部账户与完整指标](metrics.csv) · [逐个滚动起点差](paired_starts.csv) · [计划行业暴露](low_state_selection.csv) · [核验](checks.json)']
 (OUT/'验证结论.md').write_text('\n'.join(lines),encoding='utf-8')
 checks=json.loads((OUT/'checks.json').read_text());checks.update(independent_single_name_ranking_checked=True,rolling_differences_recomputed=True)
 assert hashes()==json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))['live_before']
 (OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
 print(counts.to_string());print('REPORT AND AUDIT PASSED')

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
