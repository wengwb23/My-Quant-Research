"""Cost/asset-path attribution, rolling starts, and early index replication."""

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

import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from research_etf_lowvol_rotation import OUT,ROOT,RULES,context

LABELS=dict(dashboard='现行看板',passive500='保留的小额过滤',keep_valid='尽量保留原篮子',buffer7='低波排名7名缓冲',buffer10='低波排名10名缓冲',basket_even_month='偶数月更新篮子',basket_odd_month='奇数月更新篮子',risk_cost20='20日风险预算下少换',risk_cost60='60日风险预算下少换',risk_only20='20日仅最小估计方差')
def table(df,cols,pct=(),money=()):
 d=df[cols].copy()
 if 'rule' in d:d['rule']=d.rule.map(LABELS)
 for col in pct:d[col]=d[col].map(lambda x:f'{100*x:.2f}%')
 for col in money:d[col]=d[col].map(lambda x:f'{x:.2f}')
 for col in ['sharpe','beta','turnover']:
  if col in d:d[col]=d[col].map(lambda x:f'{x:.3f}')
 return d.to_markdown(index=False)

def main():
 m=pd.read_csv(OUT/'metrics.csv');trace=pd.read_csv(OUT/'selection_trace.csv',parse_dates=['entry','signal'])
 checks=json.loads((OUT/'checks.json').read_text());unit=json.loads((OUT/'unit_checks.json').read_text())
 protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
 assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in protocol['inputs'].items())
 rows=[]
 for key,g in m.groupby(['test','cost','capital'],sort=False):
  b=g[g.rule.eq('passive500')].iloc[0]
  for r in g.itertuples():
   net=r.final-b.final;saving=b.fees-r.fees;other=(r.final+r.fees)-(b.final+b.fees)
   assert np.isclose(net,saving+other,atol=1e-7)
   rows.append(dict(test=key[0],cost=key[1],capital=key[2],rule=r.rule,net_delta=net,commission_saved=saving,other_path_delta=other))
 attribution=pd.DataFrame(rows);attribution.to_csv(OUT/'accounting_attribution.csv',index=False,encoding='utf-8-sig')
 rng=np.random.default_rng(2026111302);inference=[]
 for cost,g in m[m.test.str.startswith('rolling_')].groupby('cost'):
  d=g.pivot(index='test',columns='rule',values='net_return').sort_index();n=len(d)
  idx=((rng.integers(0,n,(5000,int(np.ceil(n/12))))[:,:,None]+np.arange(12))%n).reshape(5000,-1)[:,:n]
  for rule in RULES[2:]:
   delta=(d[rule]-d.passive500).to_numpy();lo,hi=np.quantile(delta[idx].mean(axis=1),[.025,.975])
   inference.append(dict(cost=cost,rule=rule,n=n,wins=int((delta>0).sum()),mean_delta=delta.mean(),ci_low=lo,ci_high=hi))
 inference=pd.DataFrame(inference);inference.to_csv(OUT/'rolling_inference.csv',index=False,encoding='utf-8-sig')
 # Compare equal-weight target baskets' realized holding-month volatility to the same-date original.
 base,groups,px,codes=context();future=[]
 for r in trace[trace.dataset.eq('history')&~trace.high].itertuples():
  row=base[base.entry.eq(r.entry)].iloc[0]
  for basket,field in [(r.chosen,'chosen'),(r.original,'original')]:
   names=basket.split(',');prices=px.loc[r.entry:row.exit,names];v=(prices/prices.iloc[0]).mean(axis=1)
   future.append(dict(entry=r.entry,rule=r.rule,basket=field,forward_return=v.iloc[-1]-1,realized_volatility=v.pct_change().std()*np.sqrt(252)))
 future=pd.DataFrame(future).pivot(index=['entry','rule'],columns='basket',values=['forward_return','realized_volatility'])
 future.columns=['_'.join(c) for c in future.columns];future=future.reset_index();future.to_csv(OUT/'holding_month_outcomes.csv',index=False,encoding='utf-8-sig')
 risk=trace[trace.rule.isin(['risk_cost20','risk_cost60'])&trace.dataset.eq('history')&trace.risk_reference.notna()]
 risk=risk.merge(future,on=['entry','rule'],validate='one_to_one');risk['realized_risk_exceeded_original']=risk.realized_volatility_chosen>risk.realized_volatility_original+1e-12
 risk['basket_changed']=[set(a.split(','))!=set(b.split(',')) for a,b in zip(risk.chosen,risk.original)]
 risk.to_csv(OUT/'estimated_vs_realized_risk.csv',index=False,encoding='utf-8-sig')
 risks=risk.groupby('rule').agg(observations=('entry','size'),estimated_ratio=('risk_chosen',lambda x:0.),fraction_realized_higher=('realized_risk_exceeded_original','mean'))
 risks['estimated_ratio']=(risk.risk_chosen/risk.risk_reference).groupby(risk.rule).mean()
 risks['changed_baskets']=risk.groupby('rule').basket_changed.sum()
 risks['changed_fraction_realized_higher']=risk[risk.basket_changed].groupby('rule').realized_risk_exceeded_original.mean()
 risks.to_csv(OUT/'risk_forecast_summary.csv',encoding='utf-8-sig')
 early=pd.read_csv(OUT/'early_index_diagnostic.csv');e=early[early.low]
 early_trace=pd.read_csv(OUT/'early_selection_trace.csv')
 early_trace['basket_changed']=[set(a.split(','))!=set(b.split(',')) for a,b in zip(early_trace.chosen,early_trace.original)]
 er=e.pivot(index='entry',columns='rule',values='gross_return');ev=e.pivot(index='entry',columns='rule',values='realized_volatility')
 early_summary=[]
 for rule in RULES[2:]:
  delta=er[rule]-er.passive500
  changed=early_trace[early_trace.rule.eq(rule)&~early_trace.high].set_index('entry').basket_changed.reindex(er.index)
  higher=ev[rule]>ev.passive500+1e-12
  early_summary.append(dict(rule=rule,n=len(delta),changed_baskets=int(changed.sum()),mean_gross_delta=delta.mean(),wins=int((delta>1e-12).sum()),losses=int((delta<-1e-12).sum()),ties=int((delta.abs()<=1e-12).sum()),fraction_volatility_higher=float(higher.mean()),changed_fraction_volatility_higher=float(higher[changed].mean()) if changed.any() else np.nan))
 early_summary=pd.DataFrame(early_summary);early_summary.to_csv(OUT/'early_summary.csv',index=False,encoding='utf-8-sig')
 full=m[(m.test=='history_full')&(m.capital==10000)&(m.cost=='standard')]
 recent=m[(m.test=='recent_june')&(m.capital==10000)&(m.cost=='standard')]
 annual=m[(m.capital==10000)&(m.cost=='standard')&m.test.isin(['2022','2023','2024'])]
 costs=attribution[(attribution.cost=='standard')&(attribution.capital==10000)&attribution.test.isin(['history_full','recent_june'])&attribution.rule.isin(['keep_valid','risk_cost20','risk_cost60','basket_even_month','basket_odd_month','risk_only20'])]
 descriptions=['# 低波分支：整笔少换仓是否能改善弱市损耗',
 '研究日期2026-11-13。原看板与交易规则不改。保留“同一ETF目标权重未变时，过滤不足500元的小额调整”为共同执行候选。本轮只改变连续非普涨阶段的持仓篮子选择，比较整笔行业替换是否值得。',
 '## 阶段结论',
 '**小额调整过滤与少换行业是不同问题。** 前者此前有较分散的费用改善证据；本轮减少行业替换虽然省钱，却大多损伤持仓收益。不能从“佣金占亏损很大”推断“删掉换仓即可收回同样比例的损失”。',
 '尤其是当前6月以来：尽量留住原篮子，费用180元降到60元，但收益由−2.41%变成−8.66%。20日风险预算下最少换仓，费用降到150元，却亏约6.08%。因此本轮不把减少整笔换仓写入实盘。',
 '## 一、严格保持哪些东西不变',
 '行业池、A、广度门槛、普涨名单与30/25/20/15/10权重保持原样；低波仍五行业、每只20%。首次建仓和每次从普涨转入低波，立即按原低波五只防守，不为省费延迟。任何普涨信号出现时立即采用原普涨目标。',
 '原持仓只有仍为本月合格行业代表时才可留存；不合格者立即换出。资格仍继承原代表筛选，因此不研究“虽然不再是当前代表、但仍有流动性的旧ETF可否保留”。这属于另一项改变，不能将本轮结论外推为所有稳定代表机制均无效。',
 '每个年度、滚动起点、近5/3/1年和6月个人区间均从空仓重新生成候选路径，绝不直接截取已有持仓路径。价格历史仍可用，虚构的前期持仓不可用。冷启动、普涨及时性与不合格退出均有专门检查。',
 '## 二、比较的方案',
 '- 尽量保留原篮子：保留仍合格的旧行业，不足五只用当前低波排序补齐。\n- 排名缓冲：原行业仍处于低波前7/前10时保留；两个数只是预先设定的敏感性对照，不是数学最优值。\n- 双月更新篮子：偶数月/奇数月分别试验，两种起点都报告；每月仍复核比例及资格，大额漂移仍可能交易，非完全跳过执行。\n- 风险预算下少换：在估计风险不高于原五只组合的集合内，先最少换行业，再选更低估计方差；20、60日都试。\n- 仅最小方差：同一候选集合只按估计风险选，检验成本优先是否真的有贡献。',
 '## 三、风险与成本如何数学定义',
 r'本月原低波五只为 $O_t$；上期拟持有篮子中仍符合本月资格的集合为 $P_t$；候选集合 $S_t=O_t\cup P_t$，最多10只。枚举 $\mathcal C_t=\{C\subseteq S_t:|C|=5\}$，最多252组。',
 r'用信号日及之前W=20或60个交易日的简单复权日收益估计样本协方差 $\widehat\Sigma_{t,W}$；固定集合、共同完整观测，至少80%窗口数据，否则回原篮子。每个篮子的目标权重 $w_i^C=\frac15 1\{i\in C\}$，估计日方差 $\widehat v(C)=(w^C)^\top\widehat\Sigma_{t,W}w^C$。',
 r'原风险预算为 $\widehat v(O_t)$。换入数 $k(C)=|C\setminus P_t|$。在每槽资金约 $V/5$、双边佣金率c、最低费F时，预计整笔替换费用约为 $\widehat F(C)=2k(C)\max(F,cV/5)$。相同正系数下，最小预计费用等价于最小k。',
 r'因此按字典序选择 $\min_C\big(k(C),\widehat v(C),\text{代码顺序}\big)$，满足 $\widehat v(C)\le\widehat v(O_t)$。仅最小方差对照则交换前两项顺序。',
 '这没有新增一个拍定的风险惩罚系数，风险预算直接继承原组合。但原预算本身不因此变得最优；也没有假设每个行业未来收益相等的事实证据。这里是在不引入收益预测的条件下，讨论“维持原估计风险目标能否少付换仓成本”，不是最大收益优化。',
 '预计费用使用等权槽位和上期拟持有篮子，属于预估；实际持仓漂移、未买足整手、可用现金、后续本金及小额过滤均另由真实账户引擎计算。目标方差约束也不是对实际漂移后权重或未来回撤的保证。',
 '## 四、6月起实际可执行账户',
 table(recent,['rule','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','fees','orders','turnover'],['net_return','cagr','volatility','alpha','max_drawdown'],['fees']),
 '初始1万元，2026-06-01至11-12，双边万五、每笔最低5元，ETF印花税0，100份整手，期末模拟清仓；现金不计息。保留小额过滤为主要比较基准，现行看板列仅供与用户实际看到的数值对应。',
 '偶数月更新亏8.20%，奇数月更新约+0.25%；同样想降频，两种起点差约8.45个百分点。不能挑出赚钱的奇数月就当成日历规律。历史较长区间中两种起点也都不及保留过滤方案。',
 '## 五、2020年以来及逐年对照',
 table(full,['rule','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','fees','orders','turnover'],['net_return','cagr','volatility','alpha','max_drawdown'],['fees']),
 '历史共同口径2020-01-02至2026-11-02，当前个人区间至11-12，不能混合端点。保留过滤方案全期221.78%，尽量保留篮子142.32%，20日风险预算下少换202.06%，60日173.71%，多数方式没有补回收益。',
 table(annual,['test','rule','net_return','sharpe','max_drawdown','fees'],['net_return','max_drawdown'],['fees']),
 '2022和2023也没有一致改善：少换不必然使下跌市场更安全。有些方式在2024改善，不能据单一年份挑选。',
 '## 六、到底省下了什么，损失了什么',
 table(costs,['test','rule','net_delta','commission_saved','other_path_delta'],money=['net_delta','commission_saved','other_path_delta']),
 '逐账户严格相等：相对基准的最终净损益差=佣金节省+佣金之外的路径损益差。后者含资产选择、资金再投入、整手及压力场景滑点，不可命名为纯选股Alpha。',
 '当前尽量保留篮子省120元佣金，但佣金之外的路径少赚745.4元，合计净少赚625.4元。历史全期省1020元佣金，其他路径损失约8965.9元，合计少赚约7945.9元。很多整笔轮换的资产差异远大于费用差异。',
 '## 七、起点和成本压力',
 table(inference,['cost','rule','wins','n','mean_delta','ci_low','ci_high'],['mean_delta','ci_low','ci_high']),
 '70个滚动一年、独立空仓重建路径；收益差相对保留过滤。5000次循环区块抽样、12个月连续起点成块，区间高度重叠且未经多重比较校正，不是70个独立新样本。近5/3/1年、10万元账户同样保存在metrics.csv，不只选6月展示。',
 '标准历史终点11月2日，综合压力终点11月3日；压力含佣金与最低费加倍、额外延后一交易日开盘、买卖各15bp不利滑点。当前个人压力仅使用已取得的11月12日开盘作为共同终点，不虚构11月13日退出价；各方案在相同压力内比较。',
 table(m[(m.capital==10000)&(m.cost=='combined')&m.test.isin(['history_full','recent_june'])],['test','rule','net_return','sharpe','max_drawdown','fees'],['net_return','max_drawdown'],['fees']),
 '## 八、为什么数学风险约束仍可能失败',
 table(risks.reset_index(),['rule','observations','estimated_ratio','changed_baskets','fraction_realized_higher','changed_fraction_realized_higher'],['fraction_realized_higher','changed_fraction_realized_higher']),
 'estimated_ratio是信号日候选/原组合的估计日方差比均值；fraction_realized_higher是随后持有窗口候选篮子的实际年化波动高于原篮子的比例。实际篮子按期初等权买持、期间自然漂移，未扣费。',
 '若仅统计确实改变目标篮子的月份，20日模型有19次改变、其中约47.4%之后波动更高；60日模型有37次、约40.5%更高。没有换篮子的月份风险自然相同，不能把它们全算作成功预测。',
 '所有被比较的风险预算解在信号日都满足约束，但未来相关性、行业波动和实际份额会改变。20日风险预算方案全期最大回撤约25.06%，保留方案约23.04%；当前也约7.69%对6.74%。能推导一个客观比较规则，不能推导出一个永远准确的未来协方差矩阵。',
 '仅最小估计方差全期收益231.85%，高于基准，但当前亏6.08%、2022和2023也不及基准；不能据一个全期总数直接替换。成本优先与风险优先是不同目标，需要分别检验。',
 '## 九、较早历史的独立机制观察',
 table(early_summary,['rule','n','changed_baskets','mean_gross_delta','wins','losses','ties','fraction_volatility_higher','changed_fraction_volatility_higher'],['mean_gross_delta','fraction_volatility_higher','changed_fraction_volatility_higher']),
 '2010-01至2016-06固定九个行业价格指数，共77个持有月，其中47个非普涨月；表中为非普涨月毛收益差及实际波动比较。指数不能按股票ETF100份交易，不计算虚构的1万元净费后表现，也不补造尚未上市ETF。该表仅作不同历史和行业粒度的机制诊断，不与近年ETF净收益直接合并。',
 '早期只有九行业，因此前10名缓冲等同于保留所有合格旧行业；近期行业更多，同一个名次阈值含义不同。表中近乎零的浮点收益差按1e−12容差计为持平，避免把顺序误差当成胜负。',
 '## 当前决定与下一步',
 '保留此前小额过滤候选；不新增本轮的固定留仓、排名缓冲、双月起点或风险预算少换规则。原策略的整笔轮换在当前样本中并非都可删掉，单纯把“省手续费”作为目标无法解决弱市。',
 '下一步应回到风险预算和收益机会的区分：继续研究参与面与何时恢复权益仓位，或为低广度另找独立收益来源。若研究更低成本的ETF代表选择，应固定同指数、流动性和资格标准单独验证，不能把换不同指数与换同指数基金混为一谈。',
 '## 审计与文件',json.dumps({**checks,**unit},ensure_ascii=False),
 'metrics.csv：全部风险/收益指标，含最大回撤、谷底及峰值到修复天数、换手与实际调仓日；selection_trace.csv：每次计划、强制退出、估计风险；accounting_attribution.csv：费用与其他路径差；holding_month_outcomes.csv：后续篮子风险；early_index_diagnostic.csv：旧指数毛收益；protocol.json：预先定义。',
 '![低波轮换检验](lowvol_rotation.png)']
 (OUT/'低波整笔换仓的成本与价值.md').write_text('\n\n'.join(descriptions)+'\n',encoding='utf-8')
 plot(m,inference,early_summary)
 print('ROLLING',inference.round(5).to_string(index=False));print('RISK',risks.round(5).to_string());print('EARLY',early_summary.round(5).to_string(index=False));print('REPORT READY',flush=True)

def plot(metrics,inference,early):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 fig,axes=plt.subplots(2,2,figsize=(15,11));picks=['passive500','keep_valid','buffer7','basket_even_month','basket_odd_month','risk_cost20','risk_cost60','risk_only20']
 for ax,test,title in [(axes[0,0],'recent_june','6月起：省费用不等于提高净收益'),(axes[0,1],'history_full','2020起：全期累计收益差')]:
  d=metrics[(metrics.capital==10000)&(metrics.cost=='standard')&metrics.test.eq(test)].set_index('rule').reindex(picks)
  values=d.net_return*100 if test=='recent_june' else (d.net_return-d.loc['passive500','net_return'])*100
  ax.barh([LABELS[r] for r in picks],values);ax.axvline(0,color='gray',lw=.7);ax.set(title=title,xlabel='收益率 %' if test=='recent_june' else '相对保留过滤的收益差（百分点）')
 d=metrics[(metrics.capital==10000)&(metrics.cost=='standard')&metrics.test.eq('recent_june')].set_index('rule').reindex(picks)
 axes[1,0].scatter(d.fees,d.net_return*100,s=40)
 for r in ['passive500','keep_valid','basket_even_month','basket_odd_month','risk_cost20']:
  left=d.at[r,'fees']>=160
  axes[1,0].annotate(LABELS[r],(d.at[r,'fees'],d.at[r,'net_return']*100),fontsize=8,xytext=(-4 if left else 3,5),ha='right' if left else 'left',textcoords='offset points')
 axes[1,0].set(title='近期佣金与净收益：整笔替换有机会成本',xlabel='佣金（元）',ylabel='收益率 %')
 d=inference[inference.cost.eq('standard')].set_index('rule').reindex(picks[1:]);y=np.arange(len(d));axes[1,1].errorbar(d.mean_delta*100,y,xerr=np.vstack([d.mean_delta-d.ci_low,d.ci_high-d.mean_delta])*100,fmt='o',capsize=3);axes[1,1].set_yticks(y,[LABELS[r] for r in d.index]);axes[1,1].axvline(0,color='gray');axes[1,1].set(title='70个滚动一年：均值与区块95%区间',xlabel='相对保留过滤的收益差（百分点）')
 for ax in axes.flat:ax.grid(alpha=.15)
 fig.tight_layout();fig.savefig(OUT/'lowvol_rotation.png',dpi=150);plt.close(fig)

if __name__=='__main__':main()
