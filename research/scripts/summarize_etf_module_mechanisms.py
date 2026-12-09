"""Readable mechanism report; no live strategy mutation."""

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

import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from research_etf_module_mechanisms import OUT,PRIOR,CORE
from research_etf_frozen_validation import context

LABEL={f'{s}_{f}_{w}':f'{"A" if s=="A" else "原始涨幅"}／{"双窗筛选" if f=="dual" else "当前排序"}／{"倾斜" if w=="tilt" else "均配"}'
       for s in ['raw','A'] for f in ['single','dual'] for w in ['equal','tilt']}
LABEL.update(A_always_strength='所有月份追强A',raw_always_strength='所有月份追原始强势',always_low='所有月份低波')

def table(df):
 return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in df.itertuples(index=False,name=None))

def main():
 sys.stdout.reconfigure(encoding='utf-8')
 metrics=pd.read_csv(OUT/'account_metrics.csv');monthly=pd.read_parquet(OUT/'monthly.parquet')
 m=pd.read_csv(OUT/'mechanism_monthly.csv',parse_dates=['entry']).set_index('entry')
 stats=pd.read_csv(OUT/'conditional_differences.csv');reg=pd.read_csv(OUT/'breadth_regressions.csv')
 pieces=pd.read_csv(OUT/'two_factor_decomposition.csv');shap=pd.read_csv(OUT/'shapley.csv')
 high=monthly.query("rule=='A_dual_tilt' and high").copy()
 fallback=high.qualified.lt(5)
 hp=monthly.pivot(index='entry',columns='rule',values='strength_gross')
 gate=(hp.A_dual_tilt-hp.A_single_tilt).reindex(high.entry).to_numpy()
 fallback_summary=pd.DataFrame(dict(fallback=fallback.to_numpy(),difference=gate)).groupby('fallback').difference.agg(['count','mean'])
 fallback_summary.to_csv(OUT/'fallback_summary.csv',encoding='utf-8-sig')
 # Inspect actual changed industry identities in the four most harmful gate months.
 base,groups,px,codes=context();held=pd.read_parquet(OUT/'holdings.parquet');cases=[]
 for date in m[m.high].nsmallest(4,'gate_A').index:
  j=np.flatnonzero(base.entry.eq(date))[0];g=groups[j]
  original=held[held.entry.eq(date)&held.rule.eq('A_dual_tilt')].code.tolist()
  alternate=held[held.entry.eq(date)&held.rule.eq('A_single_tilt')].code.tolist()
  nowonly=[c for c in alternate if c not in original];kept=[c for c in original if c not in alternate]
  cases.append(dict(entry=str(date.date()),breadth=m.at[date,'breadth'],gate_delta=m.at[date,'gate_A'],
                    first_high=bool(m.at[date,'first_high']),
                    original_only=','.join(f'{g.at[c,"category"]}({c})' for c in kept),
                    current_only=','.join(f'{g.at[c,"category"]}({c})' for c in nowonly)))
 pd.DataFrame(cases).to_csv(OUT/'gate_cases.csv',index=False,encoding='utf-8-sig')
 cols=['name','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','recovery_trading_days','turnover','rebalance_days','fees']
 f=metrics[cols].copy();f.name=f.name.map(LABEL)
 for c in ['net_return','cagr','volatility','alpha','max_drawdown']:f[c]=f[c].map(lambda x:f'{x:.2%}')
 for c in ['sharpe','beta','turnover']:f[c]=f[c].map(lambda x:f'{x:.2f}')
 f.recovery_trading_days=f.recovery_trading_days.map(lambda x:'未修复' if pd.isna(x) else str(int(x)))
 f.columns=['方案','净收益','年化','年波动','夏普','年化α','β','最大回撤','谷至修复交易日','换手倍数','调仓次数','佣金元']
 condition=stats[stats.condition.isin(['high','low'])][['comparison','condition','n','mean','ci_low','ci_high']].copy()
 meanings={'A_vs_raw':'A减原始涨幅','gate_A':'双窗减当前排序','tilt_A':'倾斜减均配','strength_vs_low':'A追强减低波','raw_strength_vs_low':'原始追强减低波'}
 condition.comparison=condition.comparison.map(meanings);condition.condition=condition.condition.map({'high':'高广度','low':'低广度'})
 for c in ['mean','ci_low','ci_high']:condition[c]=condition[c].map(lambda x:f'{100*x:+.3f}')
 condition.columns=['配对差异','状态','期数','平均增益百分点','区块区间下限','区块区间上限']
 text=f'''# 广度择势ETF：收益模块与市场状态

2026-11-11登记方案后运行；历史2020-01-02—2026-11-02，82个月度持仓期，其中24期高广度、58期低广度。保持现有实盘版本不变，本轮没有替换A、阈值、配权或交易流程。全部使用与前轮相同的历史行业池、已核验公司行动与现金账户引擎。

## 这轮最重要的结论

1. A与倾斜配权的历史增益，比“双窗口持续性筛选”的增益更清楚。去掉前一窗口门槛，A当前直接排名的累计净收益227.04%，原策略214.58%；配对月度收益差的区间跨零，不能认定新方案更好。
2. 原策略高广度时，A相对原始涨幅每期平均多1.711个百分点；相同五只的倾斜配权相对均配每期多0.879个百分点。前后阶段方向基本一致，但A优势分段后的区间均跨零。不能把24期的均值当成稳健的未来收益承诺。
3. 不做广度切换、全年都追强A，净收益仅28.48%、最大回撤50.55%；原策略214.58%、最大回撤23.53%。广度切换对当前版本很关键，但尚未证实广度提供超越过去市场涨跌的独立线性预测力，也没有推导出70%的理论最优值。
4. A的增益不是简单提高了两项回归因子暴露：高广度时A组合的目标市场β和价差β反而比原始涨幅组合略低；两因子没有解释掉这部分收益，仍不能将其命名为纯α。

## 1. 三个模块交叉拆开

八个组合交叉改变：A或原始20日涨幅、双窗口中位数筛选或仅当前排名、倾斜或同五只均配。所有组合都保留B≥70%追强、其他低波五只各20%的广度切换。

“当前排序”只去掉双窗口筛选，不再设置单独的当前中位数门槛；按当前评分直接取前五。“双窗筛选”仍要求当前和前一不重叠20日窗口各自高于中位数，不足五个用低波行业补足。倾斜固定30/25/20/15/10，均配各20%。另列始终追强、始终低波用于检查广度模块；它们是研究对照，不是看板新增选项。

每个账户初始1万元，佣金买卖各万五、最低5元，ETF印花税0；100份买入整手、现金约束，计分红及拆合，月初首交易日收盘调仓，终点清仓。完整指标如下：

{table(f)}

波动与夏普按252日；无风险收益采用历史已知中国1年期国债收益率。年化收益按自然日，α/β为对沪深300ETF日超额收益的回归，α截距乘252。修复指最大回撤谷底至恢复此前峰值的交易日，另有峰值至修复和期末未修复观察日数保存在account_metrics.csv。区间换手=双边成交额/(2×平均账户净值)，调仓次数按实际交易日计、排除首次建仓和终点清仓；本例每月都有实际调仓，不表示一般情况下必然如此。标准回测未附加滑点，费用压力结果沿用前轮。

三模块存在交互，不能将“只改一个模块”的收益差直接相加。若把原始涨幅当前排序均配139.39%作为起点，对三个模块所有6种加入顺序平均分摊累计净收益差，得到：A约+71.69个百分点、双窗口约−41.16个百分点、倾斜约+44.66个百分点，总和+75.19个百分点，对到最终214.58%。这是一种明确约定的顺序平均分摊（Shapley），随起点和样本改变，不是三个模块独立的因果收益，也不是年化贡献。

## 2. 在什么市场状态下有效

以下先在每个信号日为每种排序构造五行业目标，计算下一实际月度持仓期的理想权重毛收益，再作同月配对。即使低广度，也计算“假如追强”的反事实，才能比较两种方式。这些数字不含佣金和整手影响；上表才是实际约束下的净收益。低广度时八个正式切换版本均持有同样目标，表中低广度差异不是正式策略真的产生了该交易。

{table(condition)}

区间使用整个82个月历按6个月循环区块抽样5000次，市场状态与收益共同抽样；保留部分时间依赖，不把24个高广度月份当作完全独立。区间为本次固定零假设下的95%百分位区间，未作全部历史研究的多重筛选校正，不能当成策略置信认证。

高广度的A追强比低波每期平均高3.267个百分点；低广度平均低0.667个百分点，但低广度差异区间跨零。证据支持“高广度时追强较有利”，对“低广度一定低波更好”的证据较弱。低广度只是在本历史样本中总体较差，不能解释为市场完全没有机会。

A对原始涨幅的高广度优势：2020—2022共11期，平均+1.791个百分点；2023—2026共13期，平均+1.643个百分点，分段区间均跨零。24期中仅13期严格胜出，均值+1.711个百分点而中位数约+0.140个百分点，说明收益优势不是每期稳定出现。去掉最有利3期后均值仍约+0.727个百分点，但这个事后删样本诊断不等于独立验证。

倾斜对均配的高广度优势：前段约+0.742、后段约+0.995个百分点；24期中16期严格胜出，去掉最有利3期均值约+0.498个百分点。它在当前样本比双窗口门槛更有支持，但这不能证明5个百分点就是最优配权间隔。

## 3. 双窗口门槛可能挡住新领涨者

24个高广度持仓期中，双窗口门槛在20期改变了至少一个持仓；合格行业平均仅5.04个，最少2个。其中{int(fallback.sum())}期不足五个，需要从不合格行业中补低波ETF。它不是一直在五个纯粹的持续强势行业之间排序。

将高广度期按之前一个信号是否也高广度分组：

- 从低广度进入高广度（含样本第一期）：13期，双窗口相对当前A直接排名平均−0.849个百分点，区块区间约[-2.443,+0.669]个百分点。
- 连续高广度：11期，双窗口相对当前排名平均+0.546个百分点，区块区间约[-0.283,+1.556]个百分点。

一种可检验解释是：刚开始普涨时，新领涨行业上一窗口未必强，双窗口可能仍选入更旧的领导者；趋势连续时，持续性筛选才较有价值。但两组都少、区间都跨零，只能列为机制假说，不能据此增加新的切换规则。

也不能把拖累直接归咎于低波补位：需要补位的9期，门槛相对当前排序平均反而多约0.455个百分点；不需要补位的15期，平均少约0.608个百分点。这也是小样本描述，说明“补位导致拖累”的解释没有被本轮数据支持，筛选与排序的交互还需继续辨别。

门槛拖累最大的四期为2022-06、2025-06、2021-06、2026-05，均为此分组的“首次高广度”期；并非首次高广度都拖累，例如2023-02门槛仍有正贡献。对应删选行业代码已保存在gate_cases.csv，便于逐只复查。

## 4. 为什么A选出来的组合仍有市场暴露

A扣除两项参照是为了给行业评分，不是实际卖空两项参照。对高广度24期原策略五行业目标权重加总其信号日β：市场因子β平均1.032，500−300价差β平均0.742。这里是信号日估计的目标组合敏感度，不是全账户事后回归β0.83，两者口径不同。

对下一持仓期简单累计收益，按以下恒等式作诊断：

`组合毛收益 = 目标加权β_m × 下一期300收益 + 目标加权β_s × 下一期(500−300收益) + 未解释部分`。

用同一期、同一行业收益与同一信号日系数，各项严格相加。高广度时A策略相对原始涨幅策略，平均每期：

| 项目 | A减原始涨幅，百分点 |
| --- | --- |
| 市场项 | −0.089 |
| 500−300价差项 | −0.219 |
| 两因子未解释部分 | +2.019 |
| 合计毛收益差 | +1.711 |

这排除了一个较简单的解释：A的优势并非只因持有更高市场β或价差β。它尚未排除其他风格、行业特有风险、模型误差和研究选择偏差。用信号日β乘未来累计收益也不是日回归残差的精确复利归因，更不是完整Barra归因。

## 5. 广度与行情的关系还没有被讲透

本轮进一步对82期连续广度回归“追强减低波的下一期收益差”，并控制信号日前20日300收益、500−300累计收益差、20日市场波动，采用HAC(3)标准误。广度系数的t值约−0.23；对“A减原始涨幅”的增益回归，广度系数t值约−0.96。未经控制时同样未达到通常显著水平。

因此，“原规则下高广度组收益较好”不能被升级成“广度越高增益必然越强”，更不能声称广度已经证明独立于市场趋势。线性模型未发现证据也不等于所有非线性关系都不存在；当前小样本不足以支持再拟合复杂状态模型。阈值70%保留作固定历史经验规则，理由不是本轮证明了其理论正确性。

## 对当前策略的处理

保持广度、A、双窗口与30/25/20/15/10配权全部不变，继续冻结版本的前向登记。当前证据较支持A和倾斜配权，双窗口作为待验证设计保留。单窗口227.04%只是这段历史的一个较好对照，不自动升级成新实盘策略。

这轮更清楚的收益画像是：有利市场中挑选相对强势行业并向前排集中；广度帮助避免长期无条件追强。它不是市场中性套利，也不能防止低广度下持续亏损。行业动量有既有研究基础，但海外股票市场研究并不能替本策略的中国ETF样本背书，参见[Moskowitz与Grinblatt的原始研究](https://www.aqr.com/Insights/Research/Journal-Article/Do-Industries-Explain-Momentum)。关于趋势策略在状态转变时的风险，可参照[Daniel与Moskowitz的Momentum Crashes](https://www.nber.org/papers/w20439)；其多空动量组合与本策略的只做多ETF并不等同，不能直接移植其结论。

## 核验及文件

- protocol.json：先登记实验、分组与抽样方法；本轮无新实盘参数。
- account_metrics.csv：11个实际账户全部约定指标；daily_nav.parquet、plans.npz、holdings.parquet可复核路径。
- monthly.parquet：每个方案下一期毛收益、两因子诊断和持仓门槛信息。
- conditional_differences.csv：全部配对均值、删最佳3期、区块区间；breadth_regressions.csv为连续广度回归。
- two_factor_decomposition.csv：各状态两因子分解；shapley.csv为所有模块顺序平均分摊。
- checks.json：原策略逐日净值与前轮一致、原始动量对照复现、两因子与模块分摊加总一致。

![收益模块与市场状态](module_mechanisms.png)
'''
 (OUT/'收益模块与市场状态研究.md').write_text(text,encoding='utf-8')
 if 'Microsoft YaHei' in {f.name for f in font_manager.fontManager.ttflist}:plt.rcParams['font.family']='Microsoft YaHei'
 plt.rcParams['axes.unicode_minus']=False
 fig,axes=plt.subplots(2,2,figsize=(16,11));fig.patch.set_facecolor('#f5f7fb')
 nav=pd.read_parquet(OUT/'daily_nav.parquet').loc[:'2026-11-02']
 for c in ['A_dual_tilt','A_single_tilt','raw_dual_tilt','A_always_strength','always_low']:
  axes[0,0].plot(nav.index,nav[c]/10000,label=LABEL[c],lw=1.5)
 axes[0,0].legend(fontsize=8);axes[0,0].set(title='同池、同费用的实际1万元账户',ylabel='账户金额 / 初始资金')
 names=['A_vs_raw','gate_A','tilt_A','strength_vs_low']
 s=stats[stats.condition.eq('high')].set_index('comparison').loc[names]
 y=np.arange(len(s));axes[0,1].errorbar(s['mean']*100,y,xerr=np.vstack([(s['mean']-s.ci_low)*100,(s.ci_high-s['mean'])*100]),fmt='o',color='#227c9d',capsize=5)
 axes[0,1].set_yticks(y,[meanings[c] for c in names]);axes[0,1].axvline(0,color='gray',lw=.8);axes[0,1].set(title='高广度24期：同月毛收益差与区块区间',xlabel='每持仓期平均差（百分点）')
 h=m[m.high]
 colors=np.where(h.first_high,'#d28a2e','#227c9d')
 axes[1,0].bar(np.arange(len(h)),h.gate_A*100,color=colors)
 axes[1,0].set_xticks(np.arange(len(h)),h.index.strftime('%y-%m'),rotation=70,fontsize=8)
 axes[1,0].axhline(0,color='gray',lw=.8);axes[1,0].set(title='双窗口减当前排序：橙色为首次高广度',ylabel='当期毛收益差（百分点）',xlabel='高广度持仓起始月')
 pie=pieces[(pieces.condition=='high')&(pieces.kind=='difference')].iloc[0]
 vals=[pie.market_piece*100,pie.spread_piece*100,pie.unexplained*100,pie.strength_gross*100]
 axes[1,1].bar(['市场项','500−300项','未解释部分','合计'],vals,color=['#9cb1be','#9cb1be','#227c9d','#d28a2e'])
 for i,v in enumerate(vals):axes[1,1].text(i,v+(.05 if v>=0 else -.12),f'{v:+.3f}',ha='center',fontsize=11)
 axes[1,1].axhline(0,color='gray',lw=.8);axes[1,1].set(title='A减原始涨幅：两因子无法解释全部增益',ylabel='高广度每期平均毛收益差（百分点）')
 for ax in axes.flat:ax.grid(alpha=.18);ax.set_facecolor('white')
 fig.suptitle('广度择势ETF｜拆开A、双窗口与倾斜配权\n2020-01—2026-11｜只做研究对照，冻结实盘规则不变',fontsize=16)
 fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(OUT/'module_mechanisms.png',dpi=145);plt.close(fig)
 print('REPORT',OUT/'收益模块与市场状态研究.md',flush=True)
 print('FALLBACK',fallback_summary.to_string(),flush=True)

if __name__=='__main__':main()
