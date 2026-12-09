"""Expanded driver and announcement-timing report, separate from the daily dashboard."""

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

import sys,json,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from research_etf_three_drivers_v2 import ROOT,OUT,INDEX

LABEL={'earnings':'盈利增速改善','revenue_confirmed':'盈利改善且营收增长','price_expansion':'价格扩散、盈利未确认','repair':'前跌后涨修复','first_confirmation':'首次盈利改善确认'}
PAIR={'earnings':'盈利改善有减无','revenue_confirmed':'利润营收确认有减无','repair':'修复减非修复','internal_majority':'内部上涨过半减未过半','expanding_breadth':'内部上涨扩散增加减未增加'}
def table(df):
 return '| '+' | '.join(map(str,df.columns))+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in df.itertuples(index=False,name=None))
def pct(frame,cols):
 z=frame.copy()
 for c in cols:z[c]=z[c].map(lambda x:'—' if pd.isna(x) else f'{x:.2%}')
 return z
def main():
 sys.stdout.reconfigure(encoding='utf-8');m=pd.read_parquet(OUT/'driver_panel.parquet');h=pd.read_csv(OUT/'horizon_summary.csv');p=pd.read_csv(OUT/'paired_summary.csv')
 events=pd.read_parquet(OUT/'announcement_events.parquet');es=pd.read_csv(OUT/'announcement_summary.csv');er=pd.read_csv(OUT/'announcement_regressions.csv');timing=pd.read_csv(OUT/'confirmation_timing.csv')
 view=h[h.scope.eq('low')].pivot(index='flag',columns='horizon',values='mean').rename(index=LABEL)
 counts=h[h.scope.eq('low')&h.horizon.eq(1)].set_index('flag').months.rename(index=LABEL);view.insert(0,'有效月份',counts)
 for c in [1,2,3]:view[c]=view[c].map(lambda x:f'{x:.2%}')
 view=view.rename(columns={1:'未来1期',2:'未来2期累计',3:'未来3期累计'}).reset_index().rename(columns={'flag':'证据'})
 pv=p[p.scope.eq('low')][['feature','months','mean','ci_low','ci_high']].copy();pv.feature=pv.feature.map(PAIR)
 pv=pct(pv,['mean','ci_low','ci_high']);pv.columns=['同月同候选池差异','月份','平均收益差','区间下限','区间上限']
 ef=es.copy();ef.improving=ef.improving.map({True:'盈利增速改善公告',False:'其他公告'})
 ef=pct(ef,['pre20','post20','pre_excess','post_excess']);ef.columns=['公告组','公告前20日','可成交后20日','前期减300','后期减300','事件数']
 rv=pct(er,['coefficient','ci_low','ci_high']);rv.controls=rv.controls.map({False:'未加控制',True:'股票、月份及前期超额收益控制'});rv['t']=rv.t.map(lambda x:f'{x:.2f}')
 rv.columns=['模型','事件数','公告月份数','改善组增量','t值','区间下限','区间上限']
 # Registered leave-one-sector diagnostic, without selecting a winning subset.
 c=m[m.low&m.common_candidate&m.financial_coverage.ge(.6)&m.price_coverage.ge(.6)].copy();leave=[]
 for removed in INDEX:
  z=c[c.etf.ne(removed)].copy()
  for flag in ['earnings','expanding_breadth']:
   z['flag']=z.breadth_change.gt(0) if flag=='expanding_breadth' else z.earnings
   diffs=[g[g.flag].next1.mean()-g[~g.flag].next1.mean() for _,g in z.groupby('entry') if g.flag.any() and (~g.flag).any()]
   leave.append(dict(omitted_etf=removed,feature=flag,months=len(diffs),mean=np.mean(diffs) if diffs else np.nan))
 pd.DataFrame(leave).to_csv(OUT/'leave_one_etf.csv',index=False)
 # Pre/post stock-price comparisons are matched to each event, but not causal estimates.
 events['post_minus_pre_excess']=events.post_excess-events.pre_excess
 changes=events.groupby('improving').post_minus_pre_excess.agg(['count','mean']);changes.to_csv(OUT/'event_pre_post_change.csv')
 monthly=events.assign(month=events.ann_date.dt.to_period('M').astype(str)).groupby(['month','improving']).post_excess.mean().unstack()
 monthly['difference']=monthly[True]-monthly[False];monthly.to_csv(OUT/'announcement_monthly_pairs.csv')
 text=f'''# 三类行情驱动：扩大样本与公告时序

2026-11-12。继续研究行情机制，不修改每日看板、原策略或实盘参数。观察扩展至2020年初—2026年11月2日，保持原研究的已完成月度区间，六个固定ETF涉及381只历史成分股。

## 本轮重点发现

- 盈利改善公告组，公告前20日相对沪深300ETF平均+1.75个百分点；从公告后首个可成交收盘起算，后20日平均+0.60个百分点。价格可能先于财报确认，但这些均值不证明因果或已完整定价。
- 控制股票、公告月份及此前价格表现后，盈利改善标记的后续收益增量约-0.60个百分点，区间约[-2.01,+0.81]个百分点，未找到“等好财报再追”的额外优势。不能因此反向推出应当做空好消息。
- 同样已上涨的行业中，内部上涨比例继续增加的组合下一期平均更好约2.12个百分点，但只有16个可配对低广度月份，区间跨零，尚不能作为交易规则。
- 修复类全部行情样本中，2020—2021下期均值约+2.46%、2022—2024约-0.37%、2025—2026约+2.16%。同一种价格结构的结果随市场阶段变化，不能一概认为反弹都该追或都该回避。

## 本轮新增了什么

从上一轮2022—2024的三年试点扩展到近七年，得到{len(m)}个ETF—月观察、{m.entry.nunique()}个月份。较晚上市ETF只从有报价时开始，没有补造历史。新增历史权重以季度快照为主，滞后31天使用；财务记录严格按公告日期匹配，原始历史更正回填的局限仍存在。

固定代表ETF的A按原60/252日双因子模型逐只估计，不再因为当月另一只ETF成为行业代表，就把该固定ETF的A记缺失。因此扩展结果与旧216行试点不能直接当作纯增加年份后的相同样本；original_representative字段保留原代表标记，可做桥接复核。

## 一、三类证据与后续持续性

盈利改善沿用“历史成分股已披露利润同比中位数>0，且同比增速较上一报告期改善”，有效权重覆盖至少60%。增加营收同比中位数>0的交叉核对。

价格扩散沿用“20日上涨、A>0、内部上涨权重过半，但没有盈利改善确认”。修复沿用“最近20日上涨、此前不重叠40日下跌”。三类是可重叠的证据，不是确定的因果分类。

下面先同月等权平均行业收益，再按月份平均。未来2、3期是累计收益，不能直接当作每月收益；样本末尾没有足够未来数据的标签记缺失。

{table(view)}

完整描述区间和前后阶段见horizon_summary.csv。不同证据覆盖不同月份，不可仅凭表中均值直接比较优劣。

## 二、相同上涨候选池内，哪些证据增加信息

统一要求20日上涨、A>0、财务与价格覆盖≥60%。每个信号月内同时有两组时比较下一期平均毛收益差，才纳入配对。新增“内部扩散增加”：同一组当时已知成分，当前20日上涨权重占比减前一不重叠20日占比>0。比较分界采用零或过半的自然含义，没有搜索收益最优阈值。

{table(pv)}

区间按82个月历6个月循环区块抽样5000次；不同指数成分重叠，不能把ETF—月数当作独立试验数。留一ETF的全部结果保存leave_one_etf.csv，没有从中挑出最佳组合或调整原规则。

## 三、先涨后确认：月度证据的时间顺序

本月使用同一组已知历史成分，分别读取上次信号与本次信号时已披露的财报；由未确认转为盈利改善、且确有新公告出现时，记作首次确认。这避免仅因指数调入调出而误认为新财报改善。

共{len(timing)}个首次确认观察：确认信号前20日ETF平均涨幅{timing.return20.mean():.2%}，其后首交易日收盘至下一持仓边界平均收益{timing.next1.mean():.2%}。这里“确认”发生在月末统计时点，前20日可能已经包含财报公告后的反应；不能称作严格公告前后事件收益，更不能由均值差直接证明市场提前定价。

## 四、进一步按财报真实公告日检验

对每只股票每个报告期取第一条日期合法、利润同比非空的公告。只纳入在公告时已经属于六个基准之一的股票（仍用滞后历史快照），重复属于两个指数的同一股票公告只计一次。改善定义为披露利润同比>0，且高于此前已知上一季度报告的同比增速。

公告前收益：截至公告日期之前最后一个交易日的20交易日收益。公告后收益：公告日期之后首个市场交易日收盘买入，到20个交易日后收盘的收益；没有把公告当日、次日开盘前无法保证捕获的跳空收益算成可赚收益。若端点停牌缺报价或未来不够20日，则不造值。

共{len(events)}个事件，集中在{events.ann_date.dt.to_period('M').nunique()}个公告月份。事件数量不等于独立月份数量。

{table(ef)}

“减300”为同区间股票收益减沪深300ETF收益，不是回归α。上述个股收益是机制诊断，不是扣手续费后的组合收益，也未声称可直接用作股票策略。

进一步用公告后20日超额收益回归改善标记，第二个模型控制公告前超额收益、股票固定差异与公告月份差异，标准误按公告月份聚类：

{table(rv)}

这个模型检验的是关联，不是财报的因果效应。这里没有分析师预期数据，不能把“比上一报告期同比增长更快”称为真正超预期。公告前后口径、未披露预期、价格反应的先后均需要区分。

## 如何理解这一步

本轮把问题从“基本面好不好”细化为“价格上涨时，盈利证据是否已经出现；确认后是否还留有收益；内部上涨是在扩散还是收缩”。只有同池比较、跨阶段和公告检验同时支持，才值得形成新的交易规则。

新的证据仍属于历史探索：六个行业不是全市场，公告更正存在数据版本风险，行业重叠与反复研究会影响统计解释。没有把本轮类别、门槛或均值最高的子样本加入实盘。正式策略回测及费用、夏普、α/β等指标应在明确交易组合后另做，本轮不将诊断收益冒充可交易净收益。

原始下载在raw；driver_panel.parquet有每月证据和1/2/3期标签；asof_audit.parquet保存日期核验；horizon_summary.csv、paired_summary.csv、leave_one_etf.csv为月度检验；announcement_events.parquet、announcement_regressions.csv等为公告事件检验。

![扩展研究图](three_drivers_v2.png)
'''
 (OUT/'三类驱动扩展与公告时序.md').write_text(text,encoding='utf-8')
 if 'Microsoft YaHei' in {f.name for f in font_manager.fontManager.ttflist}:plt.rcParams['font.family']='Microsoft YaHei'
 plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(2,2,figsize=(16,10));fig.patch.set_facecolor('#f5f7fb')
 for flag in ['earnings','price_expansion','repair']:
  z=h[h.scope.eq('low')&h.flag.eq(flag)];ax[0,0].plot(z.horizon,z['mean']*100,marker='o',label=LABEL[flag])
 ax[0,0].axhline(0,color='gray',lw=.7);ax[0,0].set_xticks([1,2,3]);ax[0,0].legend(fontsize=8);ax[0,0].set(title='低广度：证据出现后的累计收益',xlabel='后续持仓期数',ylabel='平均累计毛收益（%）')
 z=p[p.scope.eq('low')];y=np.arange(len(z));valid=z['mean'].notna()&z.ci_low.notna()
 ax[0,1].errorbar(z.loc[valid,'mean']*100,y[valid],xerr=np.vstack([(z.loc[valid,'mean']-z.loc[valid,'ci_low'])*100,(z.loc[valid,'ci_high']-z.loc[valid,'mean'])*100]),fmt='o',capsize=4)
 ax[0,1].set_yticks(y,[PAIR[k] for k in z.feature]);ax[0,1].axvline(0,color='gray');ax[0,1].set(title='同月同上涨候选池比较',xlabel='下一期毛收益差（百分点）')
 for i,flag in enumerate([True,False]):
  g=events[events.improving.eq(flag)];ax[1,0].bar(np.array([0,1])+(i-.5)*.32,[g.pre_excess.mean()*100,g.post_excess.mean()*100],width=.32,label='盈利改善公告' if flag else '其他公告')
 ax[1,0].set_xticks([0,1],['公告前20日','可成交后20日']);ax[1,0].legend();ax[1,0].axhline(0,color='gray');ax[1,0].set(title='历史成分股公告事件｜相对300',ylabel='平均超额收益（百分点）')
 for flag in ['earnings','price_expansion','repair']:
  z=m[m[flag]].groupby(m.entry.dt.year).next1.mean();ax[1,1].plot(z.index,z*100,marker='o',label=LABEL[flag])
 ax[1,1].legend(fontsize=8);ax[1,1].axhline(0,color='gray');ax[1,1].set(title='按年份检查方向是否一致',ylabel='下一持仓期平均毛收益（%）')
 for a in ax.flat:a.grid(alpha=.18);a.set_facecolor('white')
 fig.suptitle('三类行情驱动｜扩大历史样本与公告时序\n机制研究，未修改看板和实盘',fontsize=16);fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(OUT/'three_drivers_v2.png',dpi=145);plt.close(fig)
 manifest=json.loads((ROOT/'etf_frozen_forward/manifest.json').read_text());assert hashlib.sha256((source_path('etf_frozen_tracking.py')).read_bytes()).hexdigest()==manifest['accounting_sha256']
 audit=pd.read_parquet(OUT/'asof_audit.parquet');assert (audit.ann_date<audit.signal).all()
 assert (events.entry>events.ann_date).all() and not events.duplicated(['code','end_date']).any()
 (OUT/'checks.json').write_text(json.dumps(dict(financial_ann_before_signal=True,trade_strictly_after_announcement=True,unique_stock_report_events=True,frozen_accounting_unchanged=True),indent=2),encoding='utf-8')
 print('REPORT',OUT/'三类驱动扩展与公告时序.md',flush=True)

if __name__=='__main__':main()
