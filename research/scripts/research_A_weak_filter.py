"""Frozen bottom-third filter with matched random exclusions; no strategy edits."""
from pathlib import Path
import json
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_A_weak_filter_results'

def main():
 OUT.mkdir(exist_ok=True)
 protocol=dict(primary='Exclude lowest floor(N/3) S_unique names, then original A20 top5 equal.126/21/5 fixed. Exact same monthly pools/outcomes. No threshold optimization.',controls='Unfiltered A20; exclude highest floor(N/3); random exclude same count5000 independent draws per signal, keep A20 order. Evaluate whole-sample equal-month mean. Random conditional reference not multiple-testing-corrected p-value.',inference='Calendar6month circular blocks5000, paired deltas; yearly and breadth descriptive. Old sample no new OOS. Gross diagnostics, not frozen live monthly strategy account.')
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
 p=pd.read_parquet(ROOT/'research/results/research_A_time_components_results/component_panel.parquet');meta=pd.read_csv(ROOT/'research/results/research_A_failure_states_results/monthly_diagnostics.csv');rng=np.random.default_rng(202611179);rows=[];randoms={};audits=[]
 for (scope,period),g in p.groupby(['scope','period']):
  g=g.set_index('code').sort_index();n=len(g);count=n//3;assert n-count>=5
  order=g.A20.sort_values(ascending=False,kind='stable').index;weak=g.S_unique.sort_values(kind='stable').head(count).index;strong=g.S_unique.sort_values(ascending=False,kind='stable').head(count).index;future=g.future;pool=future.mean();base=future[order[:5]].mean()-pool
  breadth=meta[meta.scope.eq(scope)&meta.period.eq(period)].iloc[0].breadth
  for name,exclude in [('A20',[]),('exclude_weak',weak),('exclude_strong',strong)]:
   chosen=order[~order.isin(exclude)][:5];value=future[chosen].mean()-pool;added=chosen.difference(order[:5]);removed=order[:5].difference(chosen);delta=value-base;assert np.isclose(delta,(future[added].sum()-future[removed].sum())/5)
   rows.append(dict(scope=scope,period=period,year=int(period[:4]),breadth=breadth,variant=name,n=n,excluded=count if len(exclude) else 0,excess=value,delta=delta,replacements=len(added),selected=','.join(chosen),added=','.join(added),removed=','.join(removed)))
  # Random exclusion uniformly among all subsets of same size, then original A ranking.
  u=rng.random((5000,n));excluded=np.zeros((5000,n),dtype=bool);excluded[np.arange(5000)[:,None],np.argsort(u,axis=1)[:,:count]]=True
  selected=np.argsort(np.where(excluded,n+np.arange(n),np.arange(n)),axis=1)[:,:5];values=future.loc[order].to_numpy()[selected].mean(axis=1)-pool-base;randoms[(scope,period)]=values
  audits.append(dict(scope=scope,period=period,count=count,eligible=n-count,random_mean_delta=values.mean()))
 z=pd.DataFrame(rows);z.to_csv(OUT/'paired_filters.csv',index=False);pd.DataFrame(audits).to_csv(OUT/'exclusion_audit.csv',index=False)
 calendar=pd.period_range('2020-01','2026-11',freq='M').astype(str);n=len(calendar);ids=((rng.integers(n,size=(5000,14))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def ci(g,col):
  a=g.groupby('period')[col].agg(['sum','count']).reindex(calendar,fill_value=0);den=a['count'].to_numpy()[ids].sum(1);v=a['sum'].to_numpy()[ids].sum(1)/np.maximum(den,1);return np.quantile(v[den>0],[.025,.975])
 summary=[]
 for (scope,name),g in z.groupby(['scope','variant']):
  for state,v in [('all',g),('breadth_majority',g[g.breadth>.5]),('breadth_minority',g[g.breadth<=.5])]:
   lo,hi=ci(v,'delta');summary.append(dict(scope=scope,variant=name,state=state,n=len(v),excess=v.excess.mean(),delta=v.delta.mean(),ci_low=lo,ci_high=hi,mean_replacements=v.replacements.mean(),changed_months=int(v.replacements.gt(0).sum())))
 summary=pd.DataFrame(summary);summary.to_csv(OUT/'summary.csv',index=False);z.groupby(['scope','variant','year']).agg(n=('delta','size'),delta=('delta','mean'),excess=('excess','mean'),replacements=('replacements','mean')).to_csv(OUT/'yearly.csv')
 placebo=[]
 for scope,g in z[z.variant.eq('exclude_weak')].groupby('scope'):
  draws=np.stack([randoms[(scope,q)] for q in g.period]).mean(axis=0);observed=g.delta.mean();lo,hi=np.quantile(draws,[.025,.975]);placebo.append(dict(scope=scope,observed_delta=observed,random_mean_delta=draws.mean(),random_low=lo,random_high=hi,observed_percentile=float(np.mean(draws<=observed)),fraction_random_at_least_observed=float(np.mean(draws>=observed))))
 placebo=pd.DataFrame(placebo);placebo.to_csv(OUT/'random_reference.csv',index=False)
 lines=['# 原A排序加近期弱者排除','','冻结规则：原A20排序前，剔除近期独立分量S_unique最低floor(N/3)只，再取前五等权；分量边界126/21/5不变。并排报告原A20、反向剔除最高分组、每月随机剔除相同数量5000次。没有寻找最佳排除比例。', '', '注意前轮三分组采用百分位分界，本轮用固定floor(N/3)数量并以代码稳定处理同分；只有分组数量舍入差异，明确保留。每种候选相同池、相同下一月开盘至末收盘。', '', '| 池 | 候选 | 月数 | 下月相对同行 | 相对原A增量 | 95%区间 | 平均换入只数 |','|---|---|---:|---:|---:|---|---:|']
 for q in summary[summary.state.eq('all')].itertuples():lines.append(f'| {q.scope} | {q.variant} | {q.n} | {q.excess:+.2%} | {q.delta:+.2%} | [{q.ci_low:+.2%},{q.ci_high:+.2%}] | {q.mean_replacements:.2f} |')
 lines+=['','## 相同数量随机排除','','随机参考固定历史收益及A排序，仅随机排除，每月独立抽样后计算75个月均值。它检验剔除对象是否比随机对象好，不是未来收益的抽样分布，也不是全研究路径校正后的显著性检验。', '', '| 池 | 实际增量 | 随机平均增量 | 实际位于随机分布分位 |','|---|---:|---:|---:|']
 for q in placebo.itertuples():lines.append(f'| {q.scope} | {q.observed_delta:+.2%} | {q.random_mean_delta:+.2%} | {q.observed_percentile:.1%} |')
 lines+=['','分组、逐年、逐月替换全部保留。95%区间按6日历月循环块5000次，未经全研究路径多重校正。75个月旧样本，不是新增样本外。前五换入数量是候选相对基准的持仓差异，不是实际账户换手率。', '', '本轮为未扣成本排序诊断，没有正式策略广度切换、倾斜配权、完整现金账户和整手路径，不报告账户年化/夏普/alpha/beta/最大回撤/换手等指标；实盘和看板不变。', '', '[完整统计](summary.csv) · [逐年结果](yearly.csv) · [随机对照](random_reference.csv) · [逐月持仓差异](paired_filters.csv)']
 (OUT/'低分排除检验.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(month_pools=len(audits),random_draws=5000,all_pools_retain_five_or_more=True,swap_accounting_verified=True,live_changed=False),indent=2));print(summary.to_string(index=False));print(placebo.to_string(index=False))

if __name__=='__main__':
 import sys
 sys.stdout.reconfigure(encoding='utf-8');main()
