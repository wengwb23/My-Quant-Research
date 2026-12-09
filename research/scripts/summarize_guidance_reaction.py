from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_guidance_reaction import OUT,SOURCE

def main():
 z=pd.read_parquet(OUT/'events.parquet');s=pd.read_csv(OUT/'summary.csv');reg=pd.read_csv(OUT/'regressions.csv')
 # Independent group aggregation and session-distance audit.
 paired=pd.read_csv(OUT/'paired_months.csv');g=z[z.good.eq(1)]
 values=[]
 for _,q in g.groupby('announcement_month'):
  if set(q.positive)=={0,1}:values.append(q.loc[q.positive.eq(1),'post20'].mean()-q.loc[q.positive.eq(0),'post20'].mean())
 primary=s[(s.scope=='all')&(s.good==1)&(s.outcome=='post20')].iloc[0]
 assert len(values)==primary.paired_months and np.isclose(np.mean(values),primary['mean'])
 prices=pd.read_parquet(SOURCE/'stock_prices.parquet');dates=pd.DatetimeIndex(sorted(prices.date.unique()))
 for r in z.itertuples():
  assert dates.get_loc(r.post20_entry)==dates.get_loc(r.response_date)+1
  assert dates.get_loc(r.post20_exit)==dates.get_loc(r.post20_entry)+19
  assert r.response_date>r.announcement
 # Recheck archive filters/classification independently from original per-stock files.
 for year,gg in z.groupby('year'):
  r=gg.iloc[0];raw=pd.read_parquet(ROOT/f'data/earnings_guidance/{r.code}.parquet')
  period=pd.to_datetime(raw.end_date);q=raw[period.eq(r.period)].copy();q['ann']=pd.to_datetime(q.ann_date)
  assert q.ann.min()==r.announcement
  q=q[q.ann.eq(r.announcement)].iloc[0]
  assert pd.Timestamp(q.first_ann_date)==r.announcement and str(q.update_flag) in ['0','0.0']
  if r.good:assert q.type in ['预增','略增'] and q.net_profit_min>0
 checks=json.loads((OUT/'checks.json').read_text());checks.update(independent_primary_mean=True,holding_session_distances=True,annual_source_sample_checks=True)
 (OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
 (OUT/'implementation_notes.json').write_text(json.dumps(dict(scope='Explicitly restricted to announcements>=2020-01-01; three2019 rows excluded before final output.',interval_display='After observing sparse groups, suppress intervals for fewer than6 paired calendar months; this is a reporting guard, not significance certification for8 months.',update_flag='Public forecast documentation does not define update_flag. Value0 retained as inherited conservative archive restriction, not proof of unrevised vintage.',no_new_download=True),ensure_ascii=False,indent=2),encoding='utf-8')
 counts=z.groupby('year').size().reindex(range(2020,2027),fill_value=0);counts.to_csv(OUT/'year_coverage.csv')
 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
 ax[0].bar(counts.index.astype(str),counts.values);ax[0].set(title='筛选后的年度覆盖不均衡',ylabel='年度预告事件数')
 for i,(label,outcome) in enumerate([('下一开盘起5日','post5'),('下一开盘起20日','post20'),('延迟至第5日开盘起20日','delay20')]):
  r=s[(s.scope=='all')&(s.good==1)&(s.outcome==outcome)].iloc[0]
  ax[1].errorbar(i,r['mean']*100,yerr=[[(r['mean']-r.ci_low)*100],[(r.ci_high-r['mean'])*100]],fmt='o',capsize=5)
 ax[1].set_xticks(range(3),['随后5日','随后20日\n主检验','延迟入场20日\n敏感性']);ax[1].axhline(0,color='grey',lw=1);ax[1].set(title='增长预告：正面反应组减非正面组',ylabel='相对300收益差（百分点）')
 fig.suptitle('业绩增长消息与价格反应｜仅8个可配对公告月份\n误差线为条件区块区间；非策略净收益，非独立样本外',fontsize=13)
 fig.savefig(OUT/'guidance_reaction.png',dpi=150);plt.close(fig)
 lines=['# 业绩消息与价格反应：是否存在随后延续？','','研究日期2026-11-15。使用已有缓存，无新增下载，原ETF策略与每日看板不变。',
 '','## 与此前研究的区别','',
 '已有财报研究检验的是盈利增速改善，已有券商预测研究只有3只高覆盖股票，严格年度预告对事前预测仅8个事件。本轮不重复把盈利增长叫作超预期，而是检验：在公司披露年度盈利增长后，市场正面反应是否对应更多后续收益。',
 '','## 定义与时序','',
 '正面业绩组：预告类型为预增或略增，且净利润区间下限大于0。负面比较组：预减、略减、首亏或续亏。其他类型排除。这是增长方向分类，不是相对于市场预期的意外；负面组也不是随机配对的因果控制。',
 '',r'令a为公告日期，b为严格早于a的最后交易日，q为严格晚于a的首个交易日。公告反应D_i=P^adj_{i,q}/P^adj_{i,b}−P^adj_{300,q}/P^adj_{300,b}；D_i>0称相对正面反应。公告在交易日时可能覆盖两个交易日，避免假定能知道具体盘中发布时间。',
 '',r'主入场e=q后的下一交易日开盘，退出f=e后第19个交易日收盘，包含20个交易时段。股票收益=(P^adj_{i,f}/P^adj_{i,e})×(close_{i,e}/open_{i,e})−1；同期300使用同样公式。Y_i为两者之差，已完成的公告反应不计入Y。缺任一持有日复权收盘则不给收益。',
 '',r'在增长预告内，对每个公告月m计算d_m=mean(Y|D>0,m)−mean(Y|D≤0,m)，要求两组都存在，主估计为这些月份d_m的等权平均。不是把所有股票当成独立样本。次级5日与延迟至q后第5个交易日开盘的20日窗口均事先固定。',
 '','## 数据和历史版本限制','',
 f'原库4352条预告、1678个年度股票报告期，来源为六类指数的381只历史成分股。只保留2020年以后、公告时已属于滞后31天且不超过180天快照的成员；每公司年度取归档最早记录，要求ann_date=first_ann_date及update_flag=0。最终{len(z)}个事件、{z.code.nunique()}家公司、{z.announcement_month.nunique()}个公告月份，增长组153个，负面组235个。',
 '', '这些筛选不能证明原始版本不可改写。公开接口说明明确了公告日、首次公告日和利润区间，但未说明本地额外字段update_flag；本轮沿用值0作为档案限制，不能将其表述为已验证“未修订”。没有为扩样而把后改数字回填首次日期。[Tushare业绩预告字段说明](https://tushare.pro/document/2?doc_id=45)。',
 '', '按2020至2026年分别留下'+ '、'.join(str(v) for v in counts.values)+'个事件。2022为0，2023仅2个；多数事件集中在一月。没有留下事件不等于当年没有业绩公告或投资机会。历史版本筛选、成员限制和预告选择共同造成样本偏差，不能代表全部A股或完整弱市。',
 '','## 主检验结果','','| 增长预告：正面反应减非正面反应 | 配对月份 | 均值 | 95%条件区间 |','|---|---:|---:|---|']
 for outcome,label in [('post20','随后20日（主检验）'),('post5','随后5日'),('delay20','延迟入场后20日')]:
  r=s[(s.scope=='all')&(s.good==1)&(s.outcome==outcome)].iloc[0]
  lines.append(f'| {label} | {r.paired_months} | {r["mean"]*100:+.2f}个百分点 | [{r.ci_low*100:+.2f},{r.ci_high*100:+.2f}] |')
 lines+=['','主检验没有确认正向延续。去掉入场日一字报价，均值约−2.29个百分点，区间仍跨零。2020—2022的配对均值约+1.35个百分点，2023—2026约−5.62个百分点，但分别只有4个配对月，不能据此断言市场结构发生变化。',
 '', '延迟入场的负差区间没有跨零，作为敏感性结果如实保留；它不证明可做空或该反向交易：只有8个配对月份、多个检验、不同公司组成及重复历史探索，且没有交易费用与可成交账本。该窗口还重叠主窗口，不能当作第二次独立发现。',
 '', '负面业绩组主窗口均值约−1.08个百分点，仅5个可配对月，不报告容易造成精确错觉的区间。所有小于6个配对月的区间在展示上留空，这是观察到稀疏性后的报告保护规则，不意味着8个月就足够可靠。',
 '','## 控制此前价格与公告月份','',
 '全388个事件回归Y~增长标记×正面反应+此前20日相对收益+公告月效应+一级行业效应，按16个公告月聚类。交互系数约+2.24个百分点，近似区间[−4.59,+9.06]个百分点；换成连续反应幅度，交互也不明确。有限聚类数使常规区间仍不稳健。这不是把同月配对结果翻成正收益：样本、控制与估计对象不同。',
 '', '回归中此前20日涨幅的系数为负，提示需警惕公告前已上涨的价格反转；仍属于同一批数据中的次级关联，不额外生成反转策略。',
 '','## 研究判断','',
 '**本轮不能支持“盈利增长公告＋价格正面确认”作为持续行情过滤器。** 三类价格确认（旧领导者稳定、行业共同上涨、公告后上涨）目前都未给出稳定增量。这削弱的是这些简单确认规则，不能据此证明所有收益都来自情绪，也不能否定真实预期差的作用。',
 '', '关键缺口仍是公告前市场究竟预期多少。盈利增长只是结果，市场可能早已预期甚至预期更多；价格正面反应只是发生后的表现，也不保证还有持续买盘。下一阶段若继续预期差方向，应先补可靠的事前预测及原公告版本，而非扩展更多反应天数。年度预告样本无法回答2022弱市，不应包装成弱市解决方案。',
 '', '这轮没有直接验证A或ETF行业配置，没有形成可执行策略；净收益、年化、夏普、α/β、回撤、修复期和换手率不适用于这些稀疏事件差值。原策略保持不变。区块抽样5000次、块长6个日历月，区间不包含全部历史探索的选择偏差。',
 '', '[图表](guidance_reaction.png) · [事件明细](events.parquet) · [主结果](summary.csv) · [核验](checks.json) · [口径补充](implementation_notes.json)']
 (OUT/'验证结论.md').write_text('\n'.join(lines),encoding='utf-8');print('AUDIT AND REPORT PASSED')

if __name__=='__main__':main()
