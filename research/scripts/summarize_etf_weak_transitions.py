"""Cross-era mechanisms, actual accounts, and limitations of weak-state signals."""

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

import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from research_etf_weak_transitions import OUT,BASE,EXTRA

def table(df,cols,pct=()):
 d=df[cols].copy()
 for c in pct:d[c]=d[c].map(lambda x:f'{100*x:.2f}%')
 for c in ['sharpe','beta','turnover']:
  if c in d:d[c]=d[c].map(lambda x:f'{x:.3f}')
 return d.to_markdown(index=False)

def main():
 f=pd.read_parquet(OUT/'feature_panel.parquet');m=pd.read_csv(OUT/'metrics.csv');s=pd.read_csv(OUT/'supplement_metrics.csv');p=pd.read_csv(OUT/'chronological_forecasts.csv');random=pd.read_csv(OUT/'random_exposure_metrics.csv')
 rng=np.random.default_rng(2026111222);phases=[];contrasts=[];regressions=[]
 for sample,allrows in f.groupby('sample'):
  allrows=allrows.reset_index(drop=True);n=len(allrows);idx=((rng.integers(0,n,(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
  y=allrows.forward_lowvol.to_numpy()
  for phase in ['down20_up60','down20_down60','up20_down60','up20_up60']:
   mask=(allrows.low&allrows.phase.eq(phase)).to_numpy();den=mask[idx].sum(axis=1);take=den>0
   v=(y[idx]*mask[idx]).sum(axis=1)/np.maximum(den,1);lo,hi=np.quantile(v[take],[.025,.975])
   phases.append(dict(sample=sample,phase=phase,n=int(mask.sum()),mean=float(y[mask].mean()),ci_low=lo,ci_high=hi))
  for flag in ['repair5','contract5','leader_contract5','sync_contract5','repair10','contract10']:
   yes=(allrows.low&allrows[flag]).to_numpy();no=(allrows.low&~allrows[flag]).to_numpy()
   dy=yes[idx].sum(axis=1);dn=no[idx].sum(axis=1);take=(dy>0)&(dn>0)
   v=(y[idx]*yes[idx]).sum(axis=1)/np.maximum(dy,1)-(y[idx]*no[idx]).sum(axis=1)/np.maximum(dn,1)
   lo,hi=np.quantile(v[take],[.025,.975]);contrasts.append(dict(sample=sample,flag=flag,n_yes=int(yes.sum()),n_no=int(no.sum()),yes_mean=float(y[yes].mean()),no_mean=float(y[no].mean()),difference=float(y[yes].mean()-y[no].mean()),ci_low=lo,ci_high=hi))
  low=allrows[allrows.low]
  for feature in EXTRA:
   cols=BASE+[feature];z=low[cols].astype(float);z=(z-z.mean())/z.std(ddof=0)
   fit=sm.OLS(low.forward_lowvol,sm.add_constant(z)).fit(cov_type='HAC',cov_kwds={'maxlags':3})
   lo,hi=fit.conf_int().loc[feature]
   regressions.append(dict(sample=sample,feature=feature,n=len(low),coefficient_per_sd=fit.params[feature],t=fit.tvalues[feature],ci_low=lo,ci_high=hi,r2=fit.rsquared))
 phases=pd.DataFrame(phases);contrasts=pd.DataFrame(contrasts);regressions=pd.DataFrame(regressions)
 phases.to_csv(OUT/'phase_replication.csv',index=False,encoding='utf-8-sig');contrasts.to_csv(OUT/'participation_contrasts.csv',index=False,encoding='utf-8-sig');regressions.to_csv(OUT/'controlled_associations.csv',index=False,encoding='utf-8-sig')
 forecast=[]
 for model,g in p.groupby('model'):
  forecast.append(dict(model=model,n=len(g),first=g.entry.min(),last=g.entry.max(),mse=float(np.mean((g.forecast-g.realized)**2)),mean_only_mse=float(np.mean((g.training_mean-g.realized)**2)),direction_accuracy=float(((g.forecast>0)==(g.realized>0)).mean()),negative_forecasts=int((g.forecast<0).sum())))
 forecast=pd.DataFrame(forecast);forecast.to_csv(OUT/'forecast_evaluation.csv',index=False,encoding='utf-8-sig')
 rolling=[]
 for cost,g in m[m.test.str.startswith('rolling_')].groupby('cost'):
  d=g.pivot(index='test',columns='rule',values='net_return').sort_index();n=len(d);idx=((rng.integers(0,n,(5000,int(np.ceil(n/12))))[:,:,None]+np.arange(12))%n).reshape(5000,-1)[:,:n]
  for rule in d.columns.drop('passive500'):
   delta=(d[rule]-d.passive500).to_numpy();lo,hi=np.quantile(delta[idx].mean(axis=1),[.025,.975])
   rolling.append(dict(cost=cost,rule=rule,n=n,wins=int((delta>0).sum()),mean_delta=delta.mean(),ci_low=lo,ci_high=hi))
 rolling=pd.DataFrame(rolling);rolling.to_csv(OUT/'rolling_inference.csv',index=False,encoding='utf-8-sig')
 rollover=pd.read_csv(OUT/'rollover_control/metrics.csv');rollover_stats=[]
 for cost,g in rollover[rollover.test.str.startswith('rolling_')].groupby('cost'):
  d=g.pivot(index='test',columns='rule',values='net_return').sort_index();n=len(d);idx=((rng.integers(0,n,(5000,int(np.ceil(n/12))))[:,:,None]+np.arange(12))%n).reshape(5000,-1)[:,:n]
  for rule in ['rollover_half','rollover_cash']:
   delta=(d[rule]-d.passive500).to_numpy();lo,hi=np.quantile(delta[idx].mean(axis=1),[.025,.975])
   rollover_stats.append(dict(cost=cost,rule=rule,n=n,wins=int((delta>0).sum()),mean_delta=delta.mean(),ci_low=lo,ci_high=hi))
 rollover_stats=pd.DataFrame(rollover_stats);rollover_stats.to_csv(OUT/'rollover_control/rolling_inference.csv',index=False,encoding='utf-8-sig')
 null=[]
 for cost,g in random.groupby('cost'):
  observed=s[(s.test=='full')&(s.cost==cost)&(s.rule=='no_repair5_half')].iloc[0]
  null.append(dict(cost=cost,n=len(g),observed_return=observed.net_return,random_median=g.net_return.median(),random_025=g.net_return.quantile(.025),random_975=g.net_return.quantile(.975),percentile=float((g.net_return<observed.net_return).mean())))
 null=pd.DataFrame(null);null.to_csv(OUT/'random_summary.csv',index=False,encoding='utf-8-sig')
 leave=s[s.test.str.startswith('omit_')].pivot(index=['cost','test'],columns='rule',values='net_return').reset_index();leave['delta']=leave.no_repair5_half-leave.passive500;leave.to_csv(OUT/'leave_year_deltas.csv',index=False,encoding='utf-8-sig')
 # Small regime group and single big event checks are deliberately descriptive.
 recent=f[(f['sample']=='ETF_2020_2026')&f.low];repair=recent[recent.repair5]
 drop=repair[repair.entry.ne(pd.Timestamp('2024-09-02'))]
 note=dict(repair_months=len(repair),repair_mean=repair.forward_lowvol.mean(),repair_mean_excluding_2024_09=drop.forward_lowvol.mean(),nonrepair_mean=recent[~recent.repair5].forward_lowvol.mean())
 (OUT/'event_sensitivity.json').write_text(json.dumps(note,indent=2),encoding='utf-8')
 checks=json.loads((OUT/'checks.json').read_text());assert checks['all_forecasts_use_available_outcomes'] and checks['live_files_unchanged']
 for cost in ['standard','combined']:
  for rule in ['passive500','no_repair5_half']:
   a=m[(m.cost==cost)&(m.test=='full')&(m.rule==rule)].iloc[0];b=s[(s.cost==cost)&(s.test=='full')&(s.rule==rule)].iloc[0]
   for col in ['net_return','sharpe','alpha','beta','max_drawdown']:assert np.isclose(a[col],b[col],atol=1e-10)
 checks['supplement_common_dates_and_metrics_parity']=True;(OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
 full=m[(m.cost=='standard')&(m.test=='full')]
 annual=m[(m.cost=='standard')&m.test.str.fullmatch(r'202\d')&m.rule.isin(['passive500','no_repair5_half'])]
 text=['# 弱市转折：上涨衰退与下跌修复的进一步验证',
 '研究日期2026-11-12。第三种小额调仓方案继续保留为共同执行基础；原冻结代码与看板未改。本轮新增行业参与面、原领涨群体、同步性和严格时间顺序回归的检验。',
 '## 核心结论',
 '“短期已跌、较长期仍涨”比单纯“已经跌了很久”更值得作为风险阶段研究：该现象在2010—2016行业指数和2020—2026行业ETF样本中都出现。短期广度修复有近期价值线索，但跨时期、参数与年份稳健性仍不足；本轮不替换弱市规则。',
 '## 一、跨时期先验证行情阶段',
 table(phases,['sample','phase','n','mean','ci_low','ci_high'],['mean','ci_low','ci_high']),
 'phase表示信号日沪深300过去20/60交易日涨跌符号。只统计低广度月份；收益是下一持有窗口低波五行业目标组合毛收益。近期短跌长涨12个月均值−2.06%，早期同类12个月−3.32%；20/60日均跌之后两期均值分别+1.57%、+0.46%。这支持区分涨势初期受损与深跌后的修复，但不保证任何一次下跌都能反弹。',
 '早期样本是77个月、9个固定宽行业价格指数，2010-01至2016-06；近期是82个月、历史可用行业ETF代表池。行业粒度、时期、分红口径不同，不能直接合并或称作同一ETF策略的2010以来净收益。早期不使用2009前的重建数据，不模拟不存在的ETF交易。',
 '## 二、参与面与原领涨群体怎样定义',
 r'信号日t固定当前可用行业代表集合$I_t$，$r_i^{(h)}(t)=P_i(t)/P_i(t-h)-1$，$B_h(t)=|I_t|^{-1}\sum_{i\in I_t}1\{r_i^{(h)}(t)>0\}$。',
 r'变化量$\Delta_s B_{20}(t)=B_{20}(t)-|I_t|^{-1}\sum_{i\in I_t}1\{P_i(t-s)/P_i(t-s-20)-1>0\}$。两端使用同一集合，避免代表ETF更换造成虚假的广度升降。',
 r'收缩标记$C_s=1\{B_s<B_{20},\ \Delta_sB_{20}<0\}$；修复标记$E_s=1\{B_s>B_{20},\ \Delta_sB_{20}>0\}$，s取5，10日为固定敏感性对照，不挑最佳窗口。相等时不触发。',
 '原领涨群体为当前集合中，前一非重叠20日收益最高的五行业；观察它们最近5日平均收益是否为负。同步性用当前20日日收益两两相关系数平均值减去前一个20日的平均值。它们是市场参与结构代理，没有使用订单簿，不能据此证明主力出货或流动性冲击的因果。',
 table(contrasts[contrasts.flag.isin(['repair5','contract5','repair10'])],['sample','flag','n_yes','n_no','yes_mean','no_mean','difference','ci_low','ci_high'],['yes_mean','no_mean','difference','ci_low','ci_high']),
 '近年低广度中，5日修复标记16个月下一月均值+2.30%，未修复42个月−0.32%；但早期修复仅5个月，均值−0.21%，未修复42个月−0.13%，并未复现。早期9行业的广度更粗、触发更少，不能把差异全部归因于市场规律改变。',
 '剔除2024年9月修复组中的大涨月份后，近期修复均值降到约+0.81%；仍高于未修复组，但幅度明显缩小。这个留一观察是看过结果后的描述，不是新的验证集。',
 '收缩同时相关性上升在近期仅触发3个月，之后低波组合均值约−4.07%；早期触发7个月，之后均值却约+2.63%，方向相反。即使近期区块区间看起来有利，也不能把3个事件解释为稳健的弱市避险信号。',
 '控制B20、市场R20与R60后，每个新增特征单独加入回归，系数按该样本1个标准差报告，完整结果见controlled_associations.csv。采用HAC滞后3个低广度观测，观测并非连续自然月；这些是关联诊断，不能据显著项挑策略。',
 '## 三、同一执行口径的候选回测',
 '保留原行业选择和普涨权重，只在低广度调整原低波五只总权重；所有方案保留“目标比例未变才过滤不足500元”的执行规则。半仓/现金为固定风险情景，不声称为最优仓位。',
 'contract5_half/cash：参与面收缩时半仓/现金；leader_contract5_half：收缩且原领涨群体最近5日下跌时半仓；sync_contract5_half：收缩且相关性上升时半仓；no_repair5_half：没有参与面修复时半仓，出现修复保持原满仓；其余普涨分支不变。',
 table(full,['rule','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','fees','turnover'],['net_return','cagr','volatility','alpha','max_drawdown']),
 '初始1万元，标准佣金万五、每笔最低5元，ETF印花税0，买入100份整手，现金不计息；分红、拆并与中国一年期国债无风险基准口径不变。完整文件包括最大回撤两种修复天数和调仓次数。',
 'no_repair5_half在近期全期回测中较好：收益250.53%，基准221.78%；最大回撤−15.32%，基准−23.04%。但其佣金2865.33元高于基准2650元，改善来自仓位路径，而不是降低手续费。此候选是在多项研究试验中出现，不能忽略挑选偏差。',
 table(annual,['test','rule','net_return','sharpe','beta','max_drawdown'],['net_return','max_drawdown']),
 '它把2022年约−10.75%改善至−1.43%，但2023年收益由+0.81%降至+0.41%，2024由+28.75%降至+23.80%。不能称为每年全面改善。',
 table(rolling[rolling.rule.isin(['no_repair5_half','contract5_cash','contract10_half'])],['cost','rule','wins','n','mean_delta','ci_low','ci_high'],['mean_delta','ci_low','ci_high']),
 '滚动一年70个起点，差值相对保留方案；5000次、12个月连续起点成块抽样。高度重叠、未经多重比较校正，只有历史起点敏感性意义。',
 '## 四、看见较好结果后追加的反证',
 table(s[s.test.eq('full')],['cost','rule','net_return','sharpe','beta','max_drawdown','fees'],['net_return','max_drawdown']),
 'matched_equity在每个低广度月持相同的约63.79%权益，以匹配5日修复方案的历史平均目标仓位；该比例由整段历史计算，只是事后风险对照，不能冒充事前策略。平均目标仓位匹配不等于实际Beta相同。',
 '把修复窗口改为10日，标准费用收益约221.86%，几乎回到保留方案221.78%；联合压力下最大回撤约−26.03%，还略差于保留方案−24.68%。因此5日方案较高的收益优势尚不稳健。',
 table(leave[leave.cost.eq('standard')],['test','passive500','no_repair5_half','delta'],['passive500','no_repair5_half','delta']),
 '逐年剔除用该年所有持有月共同持现金，其他年份信号保留历史数据；不是未见留出集。剔除2022年后，5日修复方案约249.54%，低于基准254.84%，累计收益优势消失；说明对2022减损是全期收益改善的重要来源。剔除2024年仍有改善，也说明不能只说靠2024年9月的一次反弹。',
 table(null,['cost','n','observed_return','random_median','random_025','random_975','percentile'],['observed_return','random_median','random_025','random_975','percentile']),
 '随机对照在58个低广度月中随机安排同样42个月半仓、16个月满仓，普涨分支不变。各1000次，5日方案处于约94.1%和93.5%分位，仍在随机分布95%区间内。随机方案只匹配仓位月数，未精确匹配Beta、换手和时序；分位不是严格p值，更未校正本轮多规则选择。',
 '## 五、回到最简单的“涨势转弱”阶段',
 '在看到两段历史的阶段均值之后，追加固定对照：仅当原B<0.7、沪深300ETF20日收益<0、60日收益>=0时，将原低波目标权重减半或清至现金。普涨分支和其他月份均不变。没有添加新的广度、相关性或领涨确认条件。追加方案和时点记录在rollover_control/protocol.json；这是事后机制对照，不能当成新样本外验证。',
 table(rollover[rollover.test.eq('full')],['cost','rule','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','fees'],['net_return','cagr','volatility','alpha','max_drawdown']),
 table(rollover[(rollover.cost=='standard')&rollover.test.isin(['2021','2022','2023','2024','2025','2026'])],['test','rule','net_return','beta','max_drawdown'],['net_return','max_drawdown']),
 table(rollover_stats,['cost','rule','wins','n','mean_delta','ci_low','ci_high'],['mean_delta','ci_low','ci_high']),
 '标准费用全期，转弱阶段现金方案累计收益337.09%，保留方案221.78%；但最大回撤约−23.42%，并未改善保留方案的−23.04%。2021改善明显至+25.05%，2023约+4.53%；2022仍约−10.12%，因为该年的主要损失发生在20/60日都已下跌的阶段，条件没有触发。2024收益约27.29%，也略低于保留方案28.75%。',
 '这说明“上涨开始受损”与“持续下跌中的风险”需要分开研究。该规则只有12个近年触发月，收益较高并不意味着解决了熊市损耗。它更适合作为下一轮固定候选，需检验跨时期实际交易、留年、窗口扰动与新行情；本轮不将它与修复半仓规则拼接，不据最高回测收益替换保留方案。',
 '![转弱阶段的执行对照](rollover_control/rollover.png)',
 '## 六、严格按时间可用数据预测是否有帮助',
 table(forecast,['model','n','first','last','mse','mean_only_mse','direction_accuracy','negative_forecasts'],['direction_accuracy']),
 '采用含截距岭回归。base使用B20、市场R20/R60；extended再加入广度变化、短长广度差、原领涨群体5日收益、相关性变化。标准化只用训练期数据；最小化平均平方误差加系数平方和，惩罚固定1，未搜索。负预测时低广度半仓。',
 '每次至少需要24个已经完整观察到的低广度月收益，且训练标签退出日必须不晚于当前信号日。上一持有月通常要到下月首个执行日才结束，月末不能提前使用这个尚未发生的退出价。检查已明确剔除此类标签。',
 '因此首个可用预测为2023年1月，只有33次低广度预测，不能宣称模型在2022年已经帮助避险。extended均方误差约0.003098，差于只用历史平均值约0.003014；base约0.002989，提升很小。实际账户中两种预测方案全期收益约200%，也低于保留方案。',
 '这些是历史逐步回放，不是真正未见行情的样本外；结果只否定本次低复杂度模型的明显增益，不能推广为所有机器学习都无效。',
 '## 阶段决定',
 '保留现有执行候选，不替换弱市模块。最值得继续研究的是行情从上涨转为损坏的过程：20日已跌、60日仍涨这一阶段在两段历史中有一致线索，简单减仓对照也优于本轮复杂预测。它尚未解决2022式持续下跌损耗。参与面修复可保留为风险情景，但它的更高收益依赖年份、短期窗口且尚未跨时期复现。',
 '后续若测试新的转弱规则，应先固定定义、限定试验数量，再检查古早指数与近年ETF、费用压力和真正新增行情；避免把“恰好避开2022”当成一般预测能力。',
 '## 审计文件',json.dumps(checks,ensure_ascii=False),
 'feature_panel.parquet：全部信号与未来观察标签；chronological_forecasts.csv：每次训练样本数及最后可用退出日期；metrics.csv：1458条账户结果；supplement_metrics.csv：80条仓位及逐年剔除对照；random_exposure_metrics.csv：2000条随机仓位路径；rollover_control/metrics.csv：486条简单转弱阶段对照；protocol.json及各补充protocol记录原方案和看过结果后追加的对照。',
 '![弱市转折研究](weak_transitions.png)']
 (OUT/'弱市转折与参与面验证.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
 plot(phases,contrasts,annual,leave);plot_rollover(rollover)
 print('CONTRASTS',contrasts.round(5).to_string(index=False));print('ASSOCIATIONS',regressions.round(5).to_string(index=False));print('ROLLING',rolling.round(5).to_string(index=False));print('REPORT READY',flush=True)

def plot(phases,contrasts,annual,leave):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 fig,axes=plt.subplots(2,2,figsize=(14,10))
 p=phases.pivot(index='phase',columns='sample',values='mean').reindex(['down20_up60','down20_down60','up20_down60','up20_up60'])
 p.rename(columns={'ETF_2020_2026':'2020–2026行业ETF','INDEX_2010_2016':'2010–2016行业指数'}).mul(100).plot.bar(ax=axes[0,0]);axes[0,0].set_xticklabels(['短跌长涨','短跌长跌','短涨长跌','短涨长涨'],rotation=0);axes[0,0].set(title='低广度下：行情阶段的跨时期观察',ylabel='下一持有月低波目标组合毛收益 %',xlabel='短=20日；长=60日');axes[0,0].legend(fontsize=8)
 c=contrasts[contrasts.flag.eq('repair5')].set_index('sample')[['yes_mean','no_mean']].rename(index={'ETF_2020_2026':'2020–2026 ETF','INDEX_2010_2016':'2010–2016 指数'},columns={'yes_mean':'参与面修复','no_mean':'未修复'})
 c.mul(100).plot.bar(ax=axes[0,1]);axes[0,1].set(title='5日修复：近年优势尚未跨时期复现',ylabel='下一持有月毛收益 %',xlabel='');axes[0,1].tick_params(axis='x',rotation=0)
 annual.pivot(index='test',columns='rule',values='net_return').rename(columns={'passive500':'保留方案','no_repair5_half':'未修复半仓、修复满仓'}).mul(100).plot.bar(ax=axes[1,0]);axes[1,0].set(title='独立年度1万元：改善与机会成本',ylabel='收益率 %',xlabel='2026为年内');axes[1,0].legend(fontsize=8)
 d=leave[leave.cost.eq('standard')];axes[1,1].bar(d.test.str.replace('omit_',''),d.delta*100);axes[1,1].axhline(0,color='gray');axes[1,1].set(title='两方案共同剔除一年：收益优势依赖2022',ylabel='5日修复方案减保留方案（百分点）',xlabel='剔除的持有月所属年份')
 for ax in axes.flat:ax.grid(alpha=.15)
 fig.tight_layout();fig.savefig(OUT/'weak_transitions.png',dpi=160);plt.close(fig)

def plot_rollover(metrics):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 labels={'passive500':'保留方案','rollover_half':'转弱阶段半仓','rollover_cash':'转弱阶段现金'}
 nav=pd.read_parquet(OUT/'rollover_control/daily_nav.parquet');fig,axes=plt.subplots(1,2,figsize=(14,5))
 for rule,label in labels.items():axes[0].plot(nav.index,nav['standard_'+rule]/10000,label=label)
 axes[0].set(title='2020–2026连续净值：简单阶段对照',ylabel='初始净值=1');axes[0].legend(fontsize=8)
 a=metrics[(metrics.cost=='standard')&metrics.test.str.fullmatch(r'202\d')].pivot(index='test',columns='rule',values='net_return')
 a.reindex(columns=list(labels)).rename(columns=labels).mul(100).plot.bar(ax=axes[1]);axes[1].set(title='独立1万元年度：2022仍未解决',ylabel='收益率 %',xlabel='2026为年内');axes[1].legend(fontsize=8)
 for ax in axes:ax.grid(alpha=.15)
 fig.tight_layout();fig.savefig(OUT/'rollover_control/rollover.png',dpi=160);plt.close(fig)

if __name__=='__main__':main()
