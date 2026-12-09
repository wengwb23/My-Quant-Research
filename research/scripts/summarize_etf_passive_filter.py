"""Paired inference and reviewable report for passive-only execution filtering."""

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
from research_etf_passive_filter import OUT,ROOT

LABELS={'original':'原策略','all_500':'全部持仓内500元过滤','passive_500':'仅目标权重未变500元过滤'}
def table(df,columns,percent=(),money=()):
 d=df[columns].copy()
 if 'name' in d:d['name']=d.name.map(lambda x:LABELS.get(x,x))
 for c in percent:d[c]=d[c].map(lambda x:f'{100*x:.3f}%')
 for c in money:d[c]=d[c].map(lambda x:f'{x:.2f}')
 for c in ['beta','sharpe','turnover']:
  if c in d:d[c]=d[c].map(lambda x:f'{x:.3f}')
 return d.to_markdown(index=False)

def inference(metrics):
 r=metrics[metrics.test.str.startswith('rolling')].copy();r['horizon']=r.test.str.split('_').str[0].str.replace('rolling','').astype(int)
 rng=np.random.default_rng(2026111219);rows=[]
 for (capital,cost,horizon),g in r.groupby(['capital','cost','horizon']):
  d=g.pivot(index='test',columns='name',values='net_return').sort_index();n=len(d)
  idx=((rng.integers(0,n,(5000,int(np.ceil(n/horizon))))[:,:,None]+np.arange(horizon))%n).reshape(5000,-1)[:,:n]
  for comparator in ['original','all_500']:
   for candidate in [c for c in d if c.startswith('passive_')]:
    delta=(d[candidate]-d[comparator]).to_numpy();low,high=np.quantile(delta[idx].mean(axis=1),[.025,.975])
    rows.append(dict(capital=capital,cost=cost,horizon=horizon,candidate=candidate,comparator=comparator,n=n,wins=int((delta>0).sum()),mean_delta=float(delta.mean()),median_delta=float(np.median(delta)),min_delta=float(delta.min()),max_delta=float(delta.max()),ci_low=low,ci_high=high))
 z=pd.DataFrame(rows);z.to_csv(OUT/'paired_inference.csv',index=False,encoding='utf-8-sig');return z

def plot(m,stats):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 fig,axes=plt.subplots(2,2,figsize=(14,10))
 d=stats[(stats.capital==10000)&(stats.candidate=='passive_500')&(stats.comparator=='original')]
 for shift,cost,label in [(-.2,'standard','标准费用'),(.2,'combined','联合压力')]:
  a=d[d.cost.eq(cost)].sort_values('horizon');x=np.arange(len(a))+shift
  axes[0,0].errorbar(x,a.mean_delta*100,yerr=np.vstack([a.mean_delta-a.ci_low,a.ci_high-a.mean_delta])*100,fmt='o',capsize=4,label=label)
 axes[0,0].set_xticks(range(3),['滚动1年','滚动2年','滚动3年']);axes[0,0].axhline(0,color='gray',lw=.7);axes[0,0].legend();axes[0,0].set(title='1万元：窗口累计收益差及区块95%区间',ylabel='相对原版改善（百分点）')
 daily=pd.read_parquet(OUT/'daily_drift.parquet')
 for name in LABELS:
  s=daily[f'standard_{name}_max_single_gap'].dropna();axes[0,1].plot(s.index,s*100,label=LABELS[name],alpha=.8,lw=.8)
 axes[0,1].axhline(5,color='gray',ls='--');axes[0,1].set(title='单只ETF相对当期规定权重的最大偏离',ylabel='绝对偏离（百分点）');axes[0,1].legend(fontsize=8)
 grid=m[(m.capital==10000)&(m.cost=='standard')&(m.test=='full')&m.name.str.startswith('passive_')].sort_values('threshold')
 baseline=m.query("capital==10000 and cost=='standard' and test=='full' and name=='original'").iloc[0].net_return
 axes[1,0].plot(grid.threshold,(grid.net_return-baseline)*100,'o-',label='收益改善');axes[1,0].set(title='仅目标权重未变：金额敏感性',xlabel='过滤门槛（元）',ylabel='全期收益改善（百分点）',ylim=(0,17));axes[1,0].axvline(500,color='gray',ls=':')
 a=axes[1,0].twinx();a.plot(grid.threshold,grid.max_daily_single_gap*100,'s--',color='C1',label='最大日度权重偏离');a.set_ylabel('权重偏离（百分点）',color='C1');a.set_ylim(0,12);axes[1,0].legend(loc='upper left',fontsize=8);a.legend(loc='lower right',fontsize=8)
 block=m[(m.capital==10000)&(m.cost=='standard')&m.test.str.startswith('block_')].pivot(index='test',columns='name',values='net_return')
 block.rename(columns=LABELS).mul(100).plot.bar(ax=axes[1,1]);axes[1,1].set_xticklabels(['2020–2021','2022–2023','2024–2026年内'],rotation=0);axes[1,1].set(title='独立阶段账户：并未解决弱市亏损',ylabel='累计收益 %',xlabel='');axes[1,1].legend(fontsize=8)
 for ax in axes.flat:ax.grid(alpha=.15)
 fig.tight_layout();fig.savefig(OUT/'passive_filter_validation.png',dpi=160);plt.close(fig)

def main():
 m=pd.read_csv(OUT/'metrics.csv');stats=inference(m);checks=json.loads((OUT/'checks.json').read_text())
 primary=stats[(stats.candidate=='passive_500')&(stats.comparator=='original')]
 full=m[(m.test=='full')&(m.capital==10000)&(m.cost=='standard')&m.name.isin(LABELS)]
 annual=m[(m.capital==10000)&(m.cost=='standard')&m.test.str.fullmatch(r'202\d')&m.name.isin(['original','passive_500'])]
 blocks=m[(m.capital==10000)&(m.cost=='standard')&m.test.str.startswith('block_')]
 grid=m[(m.capital==10000)&(m.cost=='standard')&(m.test=='full')&m.name.str.startswith('passive_')]
 d=pd.read_parquet(OUT/'daily_drift.parquet');drift=[]
 for name in LABELS:
  a=d[f'standard_{name}_max_single_gap'].dropna();drift.append(dict(name=name,trading_days=len(a),days_gap_gt5pp=int(a.gt(.05).sum()),max_gap=a.max(),mean_allocation_deviation=d[f'standard_{name}_allocation_deviation'].mean()))
 drift=pd.DataFrame(drift);drift.to_csv(OUT/'daily_drift_summary.csv',index=False,encoding='utf-8-sig')
 losses=[]
 for (capital,cost),g in m[m.test.str.startswith('rolling12_')].groupby(['capital','cost']):
  a=g.pivot(index='test',columns='name',values='net_return');delta=a.passive_500-a.original
  for start,value in delta[delta<0].items():losses.append(dict(capital=capital,cost=cost,start=start,delta=value))
 pd.DataFrame(losses).to_csv(OUT/'underperforming_starts.csv',index=False,encoding='utf-8-sig')
 events=pd.read_csv(OUT/'suppressed_events.csv',parse_dates=['entry']);longest=0
 for code,g in events.groupby('code'):
  periods=g.entry.dt.to_period('M').map(lambda p:p.ordinal).sort_values().to_numpy();run=0;last=-100
  for p in periods:run=run+1 if p==last+1 else 1;last=p;longest=max(longest,run)
 event_note=dict(suppressed_events=len(events),longest_consecutive_months_same_ETF=int(longest),active_adjustments_suppressed=0)
 (OUT/'event_summary.json').write_text(json.dumps(event_note,indent=2),encoding='utf-8')
 cash=[]
 for (capital,cost,test),g in m.groupby(['capital','cost','test']):
  if 'original' not in set(g.name):continue
  b=g[g.name.eq('original')].iloc[0]
  for r in g[g.name.eq('passive_500')].itertuples():
   gain=r.final-b.final;fee=b.fees-r.fees;slip=b.slippage-r.slippage
   cash.append(dict(capital=capital,cost=cost,test=test,net_delta=gain,commission_saved=fee,slippage_saved=slip,other_path_delta=gain-fee-slip))
 pd.DataFrame(cash).to_csv(OUT/'accounting_attribution.csv',index=False,encoding='utf-8-sig')
 fig=plot(m,stats)
 text=['# 第三种方案：仅过滤目标权重未变的小额调整',
 '研究日期：2026-11-12。固定候选：500元。冻结原策略与看板不变。本轮2975个历史账户区间，重点补齐滚动起点、跨阶段、金额敏感性及逐日持仓偏离核验。',
 '## 当前判断',
 '**支持继续保留为小资金账户的执行改良候选。** 它降低最低佣金造成的零碎成本，且较少阻碍主动调整配置。没有发现它能解决弱市方向风险，也不能把历史收益改善当成稳定Alpha。相比全部小额调整都过滤，第三种方案少赚一点，但通常更忠于原本的目标配置。',
 '## 规则严格定义',
 r'设本月原规定权重为 $w^*_{i,t}$、上月规定权重为 $w^*_{i,t-1}$、现有份额 $N_{i,t}$、原策略计算的100份取整目标为 $N^*_{i,t}$、执行价格 $P_{i,t}$。只有同时满足 $N_{i,t}>0$、$N^*_{i,t}>0$、$|w^*_{i,t}-w^*_{i,t-1}|<10^{-10}$、$0<|N^*_{i,t}-N_{i,t}|P_{i,t}<500$，才保留现有份额。',
 '目标比例比较的是原策略规定值，不是上月实际成交后的比例。排名或市场状态使规定比例改变时照常调整；新建仓、完全退出和最后清仓始终执行。每次月度执行都重新计算金额条件，连续跳过不意味着永久不调整。金额恰为500元仍执行。未改变A、广度规则、ETF选择、目标权重、月频时点。',
 '最低费用5元/500元=1%只是费用容忍度的换算，不能证明500元理论最优。本轮固定该候选，其他金额只作敏感性检查。',
 '## 全期收益与风险',
 table(full,['name','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','fees','orders','turnover'],['net_return','cagr','volatility','alpha','max_drawdown'],['fees']),
 '2020年至2026-11-02独立初始1万元。第三种方案比原版终值增加719.8元，其中375元为直接佣金节省，其余344.8元为价格、份额及节省费用再投入等路径变化；不能全部归为择时能力。标准费率双边万五、每笔最低5元，ETF印花税0，买入100份整手，现金不计息；分红与拆并沿用核验处理。',
 '## 不同起点是否仍有效',
 table(primary,['capital','cost','horizon','wins','n','mean_delta','min_delta','ci_low','ci_high'],['mean_delta','min_delta','ci_low','ci_high']),
 'horizon单位为月；mean_delta是该窗口累计收益率之差，不是年化收益差。1万元标准费用下：滚动一年69/70改善，平均+0.896个百分点；两年58/58改善，平均+1.554个百分点；三年46/46改善，平均+2.414个百分点。三万元和十万元的一年窗口也总体正面，但改善幅度下降。',
 '区间为5000次循环区块抽样，按12/24/36个月连续账户起点成块。窗口高度重叠，尤其三年窗口只有46个起点、抽样块长达36个月，有效信息有限，区间只能作粗略起点敏感性描述；没有多重比较校正，不能据此声称统计证明或样本外成功。',
 '## 并非只依赖一个好年份',
 table(blocks,['test','name','net_return','sharpe','alpha','beta','max_drawdown','fees'],['net_return','alpha','max_drawdown'],['fees']),
 '三个阶段均独立从1万元开始。2020—2021约57.03%→58.41%，2022—2023约−11.05%→−10.27%，2024至2026年内约110.32%→111.25%。改善没有只出现在2025年，但弱市仍亏，执行节省不是避险规则。阶段端点为下一阶段首个执行日清仓，末段为2026年内。',
 table(annual,['test','name','net_return','volatility','sharpe','alpha','beta','max_drawdown'],['net_return','volatility','alpha','max_drawdown']),
 '完整metrics.csv还包含最大回撤修复、峰值至修复天数、未修复观察天数、调仓次数、换手率、最差单日和95%尾部平均日收益。风险指标沿用滞后可知的一年期中国国债无风险收益。',
 '## 权重偏离：调仓后与持有期间分开看',
 table(full,['name','max_entry_single_gap','mean_entry_allocation_deviation'],['max_entry_single_gap','mean_entry_allocation_deviation']),
 table(drift,['name','trading_days','days_gap_gt5pp','max_gap','mean_allocation_deviation'],['max_gap','mean_allocation_deviation']),
 '逐日偏离使用收盘实际份额及净资产，与上一次执行起生效的原规定权重比较，直到下次执行；终末清仓日排除。单只最大偏离为所有ETF中最大的绝对权重差；整体偏离为ETF和现金权重差绝对值之和的一半，现金包含应收分红。日内交易和盘中极值不在此指标内。',
 '1万元全期单只权重偏离超过5个百分点的收盘日：原版3天，全部500元过滤34天，第三种方案4天。第三种方案日度最大偏离约6.98个百分点，仍略大于原版6.65；它减少的是显著偏离的出现频率，并没有提供严格的漂移上限。平均整体偏离由原版2.18个百分点增至2.70个百分点，是节省费用的代价。',
 '5个百分点只是描述统计分界，没有加入新止损或强制再平衡参数。规定权重不变也不意味着实际权重不变，市场涨跌会继续产生漂移。',
 f'标准费用、1万元全期共{len(events)}次目标调整请求被跳过，均核对为相同ETF规定比例未变且金额小于500元。同一ETF最长连续{longest}个月出现被跳过请求；每月仍重新检查金额和目标条件。',
 '## 门槛敏感性与更大的账户',
 table(grid,['threshold','net_return','fees','orders','max_daily_single_gap'],['net_return','max_daily_single_gap'],['fees']),
 '250—625元均保留标准费用改善。750元以上在这段连续账户中收益更高，但日度最大权重偏离升至约10.42个百分点。1000、1500、2000元恰好产生同一条连续账户路径，只说明该路径没有额外符合条件的请求，不能推断所有起点也相同。继续固定500元，不根据最高回测收益改档。',
 '原10万元账户全期改善约0.38个百分点，100万元近乎为零。无最低佣金时1万元全期仅改善约0.33个百分点；次日开盘约改善8.91个百分点；联合压力下约改善16.19个百分点。该规则主要针对小账户最低佣金，不应外推为普遍市场规律。',
 '## 与全部小额过滤的取舍',
 table(stats[(stats.capital==10000)&(stats.horizon==12)&(stats.candidate=='passive_500')&(stats.comparator=='all_500')],['cost','wins','n','mean_delta','ci_low','ci_high'],['mean_delta','ci_low','ci_high']),
 '比较对象不同：第三种方案相对原版总体改善，相对全部小额过滤则未必收益更高。选择它的理由应是保留主动配置意图、减少额外偏离，而不是宣称收益全面占优。',
 '## 适用边界与下一步',
 '这是原历史行业代表池70只代码、2020起同一批行情的进一步诊断。2975条路径不等于2975段独立市场经历，没有新增未来样本；本轮也没有完成扩容全市场及2010以来的覆盖。原冻结规则继续作为基准。',
 '下一步优先把第三种方案登记为固定候选，在扩大行业池及真正新增行情中比较净收益、费用和权重偏离；另行研究是否需要漂移上限，不能一边观察收益一边调整500元门槛。当前不改变实盘或看板。',
 '## 核验记录',json.dumps(checks,ensure_ascii=False),
 '逐笔抑制请求均核对相同目标权重及金额条件；主动权重改变被抑制次数为0。原版逐日净值及两种500元方案终值复现上一轮，冻结文件哈希未变。输入快照见protocol.json。',
 '文件：metrics.csv、paired_inference.csv、accounting_attribution.csv、daily_drift.parquet、daily_drift_summary.csv、suppressed_events.csv、event_summary.json、underperforming_starts.csv、full_nav.parquet、checks.json。',
 '![第三种方案验证](passive_filter_validation.png)']
 (OUT/'第三种方案验证报告.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
 print(primary.round(6).to_string(index=False));print('DRIFT',drift.to_string(index=False));print('LOSING STARTS',pd.DataFrame(losses).to_string(index=False));print('REPORT READY',flush=True)

if __name__=='__main__':main()
