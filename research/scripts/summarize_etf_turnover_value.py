"""Review turnover experiments without selecting a best historical threshold."""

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

from datetime import datetime
import json
import numpy as np
import pandas as pd
from research_etf_turnover_value import OUT

def inference(m):
 rows=[];rng=np.random.default_rng(2026111218)
 for cost in ['standard','combined']:
  d=m[(m.cost==cost)&(m.capital==10000)&m.test.str.startswith('rolling_')].pivot(index='test',columns='name',values='net_return').sort_index()
  n=len(d);idx=((rng.integers(0,n,(5000,int(np.ceil(n/12))))[:,:,None]+np.arange(12))%n).reshape(5000,-1)[:,:n]
  for name in d.columns.drop('band_0'):
   delta=(d[name]-d.band_0).to_numpy();lo,hi=np.quantile(delta[idx].mean(axis=1),[.025,.975])
   rows.append(dict(cost=cost,name=name,n=n,wins=int((delta>0).sum()),mean_delta=delta.mean(),median_delta=np.median(delta),ci_low=lo,ci_high=hi))
 result=pd.DataFrame(rows);result.to_csv(OUT/'rolling_inference.csv',index=False,encoding='utf-8-sig')
 return result

def display(df,columns,percent=(),currency=()):
 d=df[columns].copy()
 for c in percent:d[c]=d[c].map(lambda x:f'{x*100:.2f}%')
 for c in currency:d[c]=d[c].map(lambda x:f'{x:.2f}')
 for c in ['beta','sharpe','turnover']:
  if c in d:d[c]=d[c].map(lambda x:f'{x:.3f}')
 return d.to_markdown(index=False)

def figures(m,rolling):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 fig,axes=plt.subplots(3,2,figsize=(14,14))
 full=m[(m.test=='full')&(m.capital==10000)&m.name.str.startswith('band_')]
 for cost,label in [('standard','标准费用'),('combined','联合压力')]:
  d=full[full.cost.eq(cost)].sort_values('threshold');b=d.iloc[0].net_return
  axes[0,0].plot(d.threshold,(d.net_return-b)*100,'o-',label=label)
 axes[0,0].axvline(500,color='gray',ls=':');axes[0,0].axhline(0,color='black',lw=.6);axes[0,0].set(xlabel='固定过滤金额（元）',ylabel='全期收益改善（百分点）',title='门槛敏感性：不是越少交易越好');axes[0,0].legend()
 a=m[(m.capital==10000)&m.test.str.fullmatch(r'202\d')&(m.cost=='standard')].pivot(index='test',columns='name',values='net_return')
 pd.DataFrame({'全部持仓内小额调整':(a.band_500-a.band_0)*100,'仅目标权重不变':(a.passive_500-a.band_0)*100}).plot.bar(ax=axes[0,1]);axes[0,1].set(title='年度独立1万元：相对原版收益差',ylabel='百分点',xlabel='2026为年内')
 d=full[(full.name=='band_500')].set_index('cost')
 b=full[full.name.eq('band_0')].set_index('cost')
 cc=['standard','no_minimum','zero_cost','fee_x2','next_open','combined']
 axes[1,0].bar(['标准','无最低费','零费用','费用双倍','次日开盘','联合压力'],(d.net_return-b.net_return).reindex(cc)*100);axes[1,0].set(title='成本对照：500元门槛保持不变',ylabel='收益改善（百分点）')
 cap=m[(m.test=='full')&(m.cost=='standard')].pivot(index='capital',columns='name',values='net_return')
 axes[1,1].bar(['1万','3万','10万','100万'],(cap.band_500-cap.band_0)*100);axes[1,1].set(title='资金规模：固定500元过滤的作用衰减',ylabel='全期收益改善（百分点）')
 for shift,cost,label,color in [(-.06,'standard','标准费用','C0'),(.06,'combined','联合压力','C1')]:
  d=rolling[rolling.cost.eq(cost)].copy();x=d.name.str.replace('band_','').astype(int).to_numpy()+shift*500
  axes[2,0].errorbar(x,d.mean_delta*100,yerr=np.vstack([d.mean_delta-d.ci_low,d.ci_high-d.mean_delta])*100,fmt='o',capsize=3,label=label,color=color)
 axes[2,0].axhline(0,color='gray',lw=.7);axes[2,0].set(title='70个滚动一年：均值与区块95%区间',xlabel='固定过滤金额（元）',ylabel='年窗口收益差（百分点）');axes[2,0].legend()
 nav=pd.read_parquet(OUT/'full_period_nav.parquet')
 for name,label in [('band_0','原版'),('band_500','持仓内500元过滤'),('passive_500','仅目标权重不变')]:
  s=nav[f'10000_standard_full_{name}'].dropna();axes[2,1].plot(s.index,s/10000,label=label)
 axes[2,1].set_title('2020–2026连续账户净值');axes[2,1].legend()
 for ax in axes.flat:ax.grid(alpha=.15)
 fig.tight_layout();fig.savefig(OUT/'turnover_value.png',dpi=150);plt.close(fig)

def main():
 m=pd.read_csv(OUT/'metrics.csv');attr=pd.read_csv(OUT/'pnl_attribution.csv');random=pd.read_csv(OUT/'random_controls.csv');actions=pd.read_csv(OUT/'suppressed_actions.csv')
 rolling=inference(m);figures(m,rolling)
 summaries=[]
 for cost,g in random.groupby('cost'):
  c=m[(m.capital==10000)&(m.cost==cost)&(m.test=='full')&m.name.eq('band_500')].iloc[0]
  close=g[(g.skips-c.skips).abs().le(5)]
  summaries.append(dict(cost=cost,draws=len(g),candidate_return=c.net_return,random_median=g.net_return.median(),random_025=g.net_return.quantile(.025),random_975=g.net_return.quantile(.975),candidate_percentile=float((g.net_return<c.net_return).mean()),candidate_skips=int(c.skips),random_mean_skips=g.skips.mean(),candidate_max_weight_gap=c.max_single_weight_gap,random_mean_max_weight_gap=g.max_single_weight_gap.mean(),within5_draws=len(close),within5_percentile=float((close.net_return<c.net_return).mean())))
 random_summary=pd.DataFrame(summaries);random_summary.to_csv(OUT/'random_summary.csv',index=False,encoding='utf-8-sig')
 f=m[(m.capital==10000)&(m.cost=='standard')&(m.test=='full')]
 core=f[f.name.isin(['band_0','band_500','passive_500'])]
 cost=m[(m.capital==10000)&(m.test=='full')&m.name.isin(['band_0','band_500'])].pivot(index='cost',columns='name',values='net_return').reset_index();cost['delta']=cost.band_500-cost.band_0
 cap=m[(m.cost=='standard')&(m.test=='full')&m.name.isin(['band_0','band_500'])].pivot(index='capital',columns='name',values='net_return').reset_index();cap['delta']=cap.band_500-cap.band_0
 annual=m[(m.capital==10000)&(m.cost=='standard')&m.test.str.fullmatch(r'202\d')&m.name.isin(['band_0','band_500','passive_500'])]
 recent=m[(m.capital==10000)&(m.cost=='standard')&m.test.str.startswith('recent_')&m.name.isin(['band_0','band_500','passive_500'])]
 decomp=attr[(attr.capital==10000)&(attr.cost=='standard')&(attr.test=='full')&attr.name.isin(['band_500','passive_500'])]
 checks=json.loads((OUT/'checks.json').read_text());assert all(checks[k] for k in ['original_full_nav_parity','prior_500_filter_parity','pnl_attribution_exact','live_hashes_unchanged'])
 a=actions[actions.name.eq('band_500')];assert len(a)==int(f[f.name.eq('band_500')].iloc[0].skips)
 actions.groupby(['name','passive','side']).agg(events=('code','size'),proxy_pnl=('skip_pnl_proxy','sum')).to_csv(OUT/'suppressed_actions_summary.csv',encoding='utf-8-sig')
 amendment=dict(added_at=datetime.now().astimezone().isoformat(),after_results_seen=True,extra_diagnostic='Suppressed target-adjustment requests marked to next monthly entry with adjusted total-return proxy; descriptive only, no causal P&L claim or new optimized rule.',formula='-signed_target_gap_shares * raw_entry_close * (adjusted_exit/adjusted_entry-1)',warning='Ignores other simultaneous orders, actual fillability/cash, dividends reinvestment distinction and intervening path. Not exact attribution.')
 p=OUT/'diagnostic_amendment.json'
 if not p.exists():p.write_text(json.dumps(amendment,indent=2),encoding='utf-8')
 paragraphs=['# 减少小额调仓是否有价值：进一步验证',
 '研究日期2026-11-12。研究关注：降低无效换手、改善2021—2023弱市损耗、约束2025高Beta尾部风险、解释2026高Alpha。本轮只验证第一项；不修改冻结策略或看板。',
 '## 结论',
 '**有价值，但更准确的名称是“减少不经济的小额再平衡”，而不是“识别无价值的买卖”。** 目前证据主要支持1万元、最低佣金5元时的执行改良，并未发现一条通用的收益预测因子。门槛不能无限放大，资金越多，固定500元门槛的重要性越低。',
 '保持500元为固定候选，不依据本轮最高收益重新挑选参数。仅过滤目标权重没变的调整，是一个更贴近执行目的的并列候选：历史收益改善大部分保留，且避免阻碍主动权重变化；但还不能直接宣布优于原候选。',
 '## 研究范围和预先定义',
 '原ETF选择、行业池、A、广度状态、排名和目标权重全部固定。仅改变继续持有的同一ETF是否做小额份额调整。新买入、完全退出、最后清仓照常执行。ETF印花税0；标准佣金双边万五、每笔最低5元；现金不计息，保留100份整手、现金限制、核验分红和拆并。',
 '原历史行业代表池70只代码，2020年起至2026-11-02；联合压力延至11月3日。不是2010以来的全市场扩容验证，也不构成新样本外。按年度、近5/3/1年和滚动起点复核时独立投入初始资金；年度终点为下一年首个执行日清仓，2026为年内。最近区间起点对齐首个可执行月，精确日期保存在metrics.csv。',
 '共1296个账户区间和2000条随机执行对照。主网格固定金额0、100、250、375、500、625、750、1000、1500、2000元；初始资金1万、3万、10万、100万元；七种成本/成交条件。参数是研究情景，未推导为最优解。',
 '## 规则定义',
 r'设当前份额N、原目标份额N*、执行价格P、门槛D。当N>0、N*>0且$0<|N^*-N|P<D$时保留当前份额。N*沿用原策略在当期实际资金下、按100份向下取整的目标。等于门槛时仍执行。',
 '500元来自最低费5元/费用容忍度1%。这只说明500元调整的最低佣金占比为1%，不是数学上证明1%最优。买卖200元最低费约2.5%，买卖1000元约0.5%。是否值得付这笔钱，还取决于调整的风险和收益价值。',
 '**仅目标权重不变（passive_500）**：还要求该ETF本月规定权重与上月规定权重完全相同。排名或状态导致规定权重改变时，不阻挡调整。已有持仓因涨跌产生的权重漂移与主动配置改变由此分开。它不改变目标选择，但会改变实际权重。',
 '## 1. 改善究竟来自哪里',
 display(core,['name','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','fees','orders','turnover'],['net_return','cagr','volatility','alpha','max_drawdown'],['fees']),
 display(decomp,['name','net_pnl_delta','commission_saved','slippage_saved','other_pnl_delta'],currency=['net_pnl_delta','commission_saved','slippage_saved','other_pnl_delta']),
 '对500元过滤，全期终值增加827.8元，直接佣金节省390元（约47.1%），其余437.8元。恒等式为：净利润差=佣金节省+滑点节省+其余价格/分红/资金路径差。其余项包括省下费用再投入、可买整数手和实际权重变化，不能称为纯择时Alpha，也不能将390元佣金再重复算入437.8元。',
 '83次目标调整请求被抑制，其中79次目标比例未变、4次比例改变；最终真实订单减少78笔。请求数量不等于原来一定能成交的订单数，因为现金约束和后续路径也会变化。',
 '## 2. 取消最低佣金后的反证对照',
 display(cost,['cost','band_0','band_500','delta'],['band_0','band_500','delta']),
 '所有费用对照都固定500元门槛，包括无最低佣金及零费用；这样才能判断原成本条件是否关键。无最低费仍按万五比例收费，改善仅约0.44个百分点；完全零费用下改善约1.60个百分点。与标准条件8.28个百分点相比，最低佣金是主要适用背景。',
 '以上是重新模拟、允许现金和交易份额随成本变化的反事实；与上一节“沿各自实际路径的会计分解”不同。不能把8.28减0.44直接称为精确成本贡献。',
 '次日开盘成交改善约8.62个百分点，说明并非只在收盘成交时成立。联合压力为费用及最低费加倍、额外延后一个交易日开盘、买卖各15bp不利滑点；固定500元过滤改善约16.42个百分点。上轮费用预算会自动将压力门槛调到1000元，因此压力结果不同，两者不能混用。',
 '压力情景下滑点总额可能反而增加：费用节省后账户更大，大额轮换成交额上升。这并不违反小订单减少，说明不能只凭订单少就断言总成交额和滑点必然更少。',
 '## 3. 资金规模是否影响结论',
 display(cap,['capital','band_0','band_500','delta'],['band_0','band_500','delta']),
 '固定500元门槛，1万元全期改善8.28个百分点，3万元约3.85个百分点，10万元约0.38个百分点，100万元几乎为零。不能把1万元的改善率直接外推到大账户；较大资金中最低佣金影响减弱，500元又只是很小的组合变化。本文不针对不同资金另找一个收益最高的比例。',
 '## 4. 门槛是平台还是尖峰',
 display(f[f.name.str.startswith('band_')],['threshold','net_return','fees','orders','max_single_weight_gap'],['net_return','max_single_weight_gap'],['fees']),
 '250—1000元的一组门槛在标准成本下都改善收益，500元不是单点尖峰；但收益并不单调，2000元门槛反而低于原版，说明过度不调仓会损伤配置。大门槛还会挡住排名权重变化，实际单只持仓偏离目标可明显扩大。',
 display(rolling,['cost','name','wins','n','mean_delta','ci_low','ci_high'],['mean_delta','ci_low','ci_high']),
 '滚动一年账户相互重叠；区间为连续12个月起点成块、5000次循环区块抽样的均值95%区间，未作多重比较校正。它检验历史起点敏感性，不是独立样本胜率。仍固定500元，不因625或750在某个统计量中更好就更换。',
 '## 5. 年份与近期区间',
 display(annual,['test','name','net_return','volatility','sharpe','alpha','beta','max_drawdown'],['net_return','volatility','alpha','max_drawdown']),
 display(recent,['test','name','net_return','sharpe','max_drawdown'],['net_return','max_drawdown']),
 '1万元标准费用下，500元过滤在七个年度独立账户中收益都略有改善，2025改善最大；2022仅约0.06个百分点，不能解决系统性下跌损耗。近5、3、1年均保留改善。年度重置、连续全期和滚动区间的收益差不能直接相加。',
 '完整metrics.csv逐账户同时列出年化、最大回撤及谷底到修复时间、峰值到修复时间、未修复观察天数、换手率和实际调仓次数。无风险基准沿用滞后可知的一年期中国国债收益率。',
 '## 6. 随便少交易是否也一样',
 display(random_summary,['cost','draws','candidate_return','random_median','random_025','random_975','candidate_percentile','candidate_skips','random_mean_skips'],['candidate_return','random_median','random_025','random_975','candidate_percentile']),
 '每种费用情景1000条随机路径，随机忽略继续持有ETF的调整，概率按500元过滤路径被抑制请求/可抑制请求校准。该校准使用整段历史，仅作为事后执行对照，不是可部署规则，也不是检验A因子的信息含量。随机路径平均略过数量接近候选，但没有匹配金额、权重偏离和风险，因此候选分位不是严格显著性p值。',
 '随机少交易常阻挡较大的主动权重变化，实际权重偏离明显大于小额过滤。这个对照支持“应按费用和调整性质节制交易”，不支持“越少交易越好”。',
 '## 7. 被过滤的交易是否本身没价值',
 f'将500元规则抑制的{len(a)}个目标调整请求，按各自下一次调仓日的ETF复权收益作单独近似标记，忽略交易成本时，跳过动作的机会收益代理合计为{a.skip_pnl_proxy.sum():.1f}元。负数表示这些调整并非全部有害，跳过其中一些会损失收益。',
 '此处只是描述性单月机会成本代理：−拟调整份额×当日原始收盘价×下月ETF复权收益；忽略同时订单、实际可成交性、分红再投入差异和跨月连锁反馈。不能代替精确净值归因，也不能与前面437.8元其余路径差直接比较。它提醒我们，“费用不划算”与“交易方向错误”是两回事。',
 '## 8. 更稳妥的候选',
 '仅过滤目标权重未变的500元以下调整，全期收益221.78%，原规则214.58%，保留原500元过滤改善的约87%；订单530笔、佣金2650元。它不拦截主动权重改变，更适合解释为执行层的容忍区间。',
 '全期执行后单只持仓对目标权重的最大绝对偏离：原版约1.80个百分点、全部持仓内500元过滤约5.58个百分点、仅目标权重不变过滤约3.99个百分点。这里包含整手、最低费用和未调仓漂移，不能全部归因于过滤本身；也不是月中漂移上限。',
 '当前保留两条并列候选：原500元过滤与仅目标权重不变的500元过滤。下一轮应继续看后者的滚动起点、扩大行业池的稳定性，以及是否需要明确的实际权重偏离上限。原版作为基准保留，不修改冻结执行规则。没有新增未来样本之前，不把回顾性结果叫作已经完成实盘确认。',
 '## 核验及复现',
 json.dumps(checks,ensure_ascii=False),
 '新研究内核零过滤路径与原版净值一致，500元路径复现上一轮；全体逐账户会计归因通过恒等式检查。旧引擎、权重文件、冻结跟踪文件哈希保持不变。',
 '结果文件：metrics.csv、pnl_attribution.csv、rolling_inference.csv、random_controls.csv、random_summary.csv、suppressed_actions.csv、full_period_nav.parquet、protocol.json和checks.json。研究脚本为上层目录research_etf_turnover_value.py，汇总脚本为summarize_etf_turnover_value.py。',
 '![研究图](turnover_value.png)']
 (OUT/'降低小额调仓的价值验证.md').write_text('\n\n'.join(paragraphs)+'\n',encoding='utf-8')
 print('ROLLING',rolling.round(5).to_string(index=False));print('RANDOM',random_summary.round(5).to_string(index=False));print('REPORT READY',flush=True)

if __name__=='__main__':main()
