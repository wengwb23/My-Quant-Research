"""Attribute existing basket-retention outcomes without fitting another rule."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_etf_frozen_validation import context
from research_leadership_participation import hashes
OUT=ROOT/'research/results/research_rotation_opportunity_results'
SOURCE=ROOT/'research/results/research_etf_lowvol_rotation_results'

def main():
 OUT.mkdir(exist_ok=True);before=hashes();base,groups,px,_=context()
 trace=pd.read_csv(SOURCE/'selection_trace.csv',parse_dates=['account_start','entry','signal'])
 trace=trace[(trace.dataset=='history')&trace.account_start.eq(pd.Timestamp('2020-01-02'))&~trace.high]
 rows=[]
 for r in trace.itertuples():
  if r.rule in ['dashboard','passive500']:continue
  original=set(r.original.split(','));chosen=set(r.chosen.split(','));buy=sorted(original-chosen);keep=sorted(chosen-original)
  if not buy:continue
  assert len(buy)==len(keep)
  period=base[base.entry.eq(r.entry)].iloc[0];ret=px.loc[period.exit]/px.loc[r.entry]-1
  assert ret[buy+keep].notna().all()
  replacement=ret[buy].mean();retained=ret[keep].mean()
  rows.append(dict(entry=r.entry,rule=r.rule,n=len(buy),replace_codes=','.join(buy),retain_codes=','.join(keep),replacement_return=replacement,retained_return=retained,replacement_advantage=replacement-retained,basket_advantage=(replacement-retained)*len(buy)/5))
 z=pd.DataFrame(rows);z.to_csv(OUT/'replacement_events.csv',index=False)
 summaries=[]
 for rule,g in z.groupby('rule'):
  for scope,s in [('all',g),('2021_2023',g[g.entry.dt.year.between(2021,2023)]),('2026_Jun',g[g.entry.ge('2026-06-01')])]:
   if s.empty:continue
   v=s.basket_advantage
   summaries.append(dict(rule=rule,scope=scope,changed_months=len(s),mean_basket_advantage=v.mean(),median=v.median(),replacement_win_fraction=v.gt(0).mean(),mean_excluding_best3=v.sort_values().iloc[:-3].mean() if len(v)>3 else np.nan))
 s=pd.DataFrame(summaries);s.to_csv(OUT/'summary.csv',index=False)
 # Exact equal-weight basket identity, independent of the prior outcome file.
 outcomes=pd.read_csv(SOURCE/'holding_month_outcomes.csv',parse_dates=['entry'])
 joined=z.merge(outcomes,on=['entry','rule'],validate='one_to_one')
 assert np.allclose(joined.basket_advantage,joined.forward_return_original-joined.forward_return_chosen,atol=1e-12)
 assert hashes()==before
 lines=['# 整笔换仓的机会成本复核','','本轮只审计已完成的少换仓方案，不搜索新门槛。原执行文件未修改。',
 '', '对历史完整账户路径中每个低广度月份，将原方案有、留仓方案没有的行业称为换入组；留仓方案有、原方案没有的行业称为保留组。两组数量相同。使用相同月初收盘至下一边界的复权价格收益。',
 '', '原篮子减保留篮子的毛收益差 = (换入组平均收益−保留组平均收益)×不同持仓数/5。它精确隔离该月等权篮子选择，不等于扣费账户终值贡献，也不代表真实逐笔成交归因。路径由原先候选冷启动产生，候选本身已多次历史检验。',
 '', '| 方案 | 区间 | 不同篮子月份 | 原换仓优势均值 | 中位数 | 原换仓胜率 | 删去最有利3期后均值 |','|---|---|---:|---:|---:|---:|---:|']
 for r in s.itertuples():lines.append(f'| {r.rule} | {r.scope} | {r.changed_months} | {r.mean_basket_advantage:.2%} | {r.median:.2%} | {r.replacement_win_fraction:.1%} | {r.mean_excluding_best3:.2%} |')
 lines+=['','删去最好3期是事后集中度诊断，不能称为独立稳健性证明。近期样本只到原历史2026-11-02，不能与此前到11-12个人区间混用。这里逐行验证收益恒等式与旧holding_month_outcomes一致。',
 '', '## 决策边界','','保留已验证的小额再平衡过滤候选；不把“排名略降就保留旧行业”升级成规则。整笔行业替换同时改变收益与风险，不应只看节省的佣金。完整账户费用归因仍以原accounting_attribution.csv为准；本轮没有重新模拟账户，因此不重复生成夏普、α或换手指标。',
 '', '[逐月名单与差额](replacement_events.csv) · [统计摘要](summary.csv)']
 (OUT/'换仓机会成本复核.md').write_text('\n'.join(lines),encoding='utf-8')
 (OUT/'checks.json').write_text(json.dumps(dict(events=len(z),matched_checks=len(joined),identity_passed=True,live_unchanged=True),indent=2),encoding='utf-8')
 print(s.to_string(index=False))
if __name__=='__main__':main()
