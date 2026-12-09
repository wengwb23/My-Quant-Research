"""Ex ante A efficacy and persistence diagnostics; no live strategy changes."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/research_A_meta_factors_results'

def main():
 OUT.mkdir(exist_ok=True)
 d=pd.read_csv(ROOT/'research/results/research_A_failure_states_results/industry_details.csv')
 p=pd.read_csv(ROOT/'research/results/research_A_failure_states_results/monthly_diagnostics.csv',parse_dates=['signal','entry','exit'])
 allrows=[]
 for scope,g in p.groupby('scope'):
  g=g.sort_values('signal').copy();g['target_ic']=np.nan;g['P']=np.nan
  for ix,q in g.iterrows():
   cur=d[(d.scope==scope)&d.period.eq(q.period)].set_index('code')
   g.loc[ix,'target_ic']=cur.A.corr(cur.future_return,method='spearman')
   prior_period=str(pd.Period(q.period,freq='M')-1)
   prev=d[(d.scope==scope)&d.period.eq(prior_period)].set_index('code')
   common=cur.index.intersection(prev.index)
   if len(common)>=8:g.loc[ix,'P']=cur.loc[common,'A'].corr(prev.loc[common,'A'],method='spearman')
  for ix,q in g.iterrows():
   h=g[(g.exit<=q.signal)&(g.signal<q.signal)].sort_values('exit')
   for k in [3,6,12]:
    if len(h)>=k:
     g.loc[ix,f'E{k}']=h.tail(k).target_ic.mean()
     assert h.tail(k).exit.max()<=q.signal
   prev=g[(g.signal<q.signal)&g.P.notna()]
   if len(prev)>=12:g.loc[ix,'P_history_median']=prev.P.median()
  allrows.append(g)
 z=pd.concat(allrows).sort_values(['scope','signal']);z.to_csv(OUT/'factor_series.csv',index=False)
 # Calendar-block resampling preserves time adjacency and missing calendar windows.
 months=pd.period_range('2020-01','2026-11',freq='M').astype(str);n=len(months)
 rng=np.random.default_rng(202611172);ids=((rng.integers(n,size=(3000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(3000,-1)[:,:n]
 rows=[];groups=[];yearrows=[]
 for scope,g in z.groupby('scope'):
  for f in ['E3','E6','E12','P']:
   for target in ['target_ic','A_excess']:
    v=g.dropna(subset=[f,target]).copy();rho=v[f].corr(v[target],method='spearman')
    lookup={str(q):i for i,q in enumerate(months)};pos=v.signal.dt.to_period('M').astype(str).map(lookup).to_numpy()
    x=np.full(n,np.nan);y=x.copy();x[pos]=v[f];y[pos]=v[target];bs=[]
    for ii in ids:
     a=x[ii];b=y[ii];mask=np.isfinite(a)&np.isfinite(b)
     if mask.sum()>10:bs.append(pd.Series(a[mask]).corr(pd.Series(b[mask]),method='spearman'))
    lo,hi=np.nanquantile(bs,[.025,.975]);rows.append(dict(scope=scope,factor=f,target=target,n=len(v),rho=rho,ci_low=lo,ci_high=hi))
   for year,v in g.dropna(subset=[f]).groupby(g.signal.dt.year):
    yearrows.append(dict(scope=scope,factor=f,year=year,n=len(v),rho_ic=v[f].corr(v.target_ic,method='spearman'),rho_excess=v[f].corr(v.A_excess,method='spearman')))
  conditions=[('all',pd.Series(True,index=g.index)),('E6_positive',g.E6>0),('E6_nonpositive',g.E6<=0),('P_high',g.P>g.P_history_median),('P_low',g.P<=g.P_history_median)]
  for e in [True,False]:
   for high in [True,False]:
    valid=g[['E6','P','P_history_median']].notna().all(axis=1)
    conditions.append((f'E6_{"positive" if e else "nonpositive"}_P_{"high" if high else "low"}',valid&((g.E6>0)==e)&((g.P>g.P_history_median)==high)))
  for label,mask in conditions:
   v=g[mask];groups.append(dict(scope=scope,state=label,n=len(v),mean_future_ic=v.target_ic.mean(),mean_A_excess=v.A_excess.mean(),relative_win_rate=v.A_excess.gt(0).mean(),mean_A_return=v.A_return.mean()))
 summary=pd.DataFrame(rows);summary.to_csv(OUT/'predictive_correlations.csv',index=False)
 state=pd.DataFrame(groups);state.to_csv(OUT/'conditional_results.csv',index=False);pd.DataFrame(yearrows).to_csv(OUT/'yearly.csv',index=False)
 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
 fig,axes=plt.subplots(2,1,figsize=(12,7),constrained_layout=True)
 v=z[z.scope.eq('annual_pool')];axes[0].plot(v.signal,v.E6,label='E6：已实现IC过去6期均值');axes[0].plot(v.signal,v.P,label='P：相邻月A排名相关',alpha=.7);axes[0].axhline(0,color='grey');axes[0].legend()
 for scope,col in [('annual_pool','tab:blue'),('common10','tab:orange')]:
  s=summary[summary.scope.eq(scope)&summary.target.eq('A_excess')].set_index('factor').reindex(['E3','E6','E12','P']);xx=np.arange(4)+(0 if scope=='annual_pool' else .1);axes[1].errorbar(xx,s.rho,yerr=[s.rho-s.ci_low,s.ci_high-s.rho],fmt='o',capsize=3,label=scope,color=col)
 axes[1].set_xticks(np.arange(4),['E3','E6','E12','P']);axes[1].axhline(0,color='grey');axes[1].set_ylabel('与下一期A超额的秩相关');axes[1].legend();fig.savefig(OUT/'A_meta_factors.png',dpi=150);plt.close(fig)
 lines=['# A近期有效性与排名稳定性检验','','沿用2020—2026-11-17月度A排序诊断。所有未来收益从下一月首日开盘起算。本轮不修改实盘。',
 '', '定义 IC_s=Spearman_i(A_i,s，下一月行业收益)。E_K,t为信号t之前，下一月收益已完整实现的最近K个IC的算术平均，K=3/6/12，主描述为6。允许exit=t，因为收盘后生成信号、下一期开盘观察。不能使用尚未结束的收益。',
 '', 'P_t=Spearman_i(A_i,t，A_i,t-1)，t-1须为相邻自然月，按共同ETF代码计算且至少8只。不跨缺月。原诊断排除跨年持仓配对，12月信号缺失；因此本轮E使用最近K个完整配对，并非严格连续K个月，P在缺月后不计算。此限制保留、未填补。',
 '', 'P高低使用当前信号之前至少12个有效P的扩展历史中位数；E以0划分。阈值不是对着收益搜索。下表区间为6日历月循环区块3000次的探索区间，未作多重检验校正，不是新增样本外。',
 '', '| 池 | 因子 | 目标 | 样本 | 秩相关 | 95%区间 |','|---|---|---|---:|---:|---|']
 for q in summary.itertuples():lines.append(f'| {q.scope} | {q.factor} | {q.target} | {q.n} | {q.rho:+.3f} | [{q.ci_low:+.3f},{q.ci_high:+.3f}] |')
 lines+=['','## 事前分组与随后表现','','| 池 | 事前状态 | 样本 | 下一期平均IC | A前五相对同池 | 跑赢比例 |','|---|---|---:|---:|---:|---:|']
 for q in state.itertuples():lines.append(f'| {q.scope} | {q.state} | {q.n} | {q.mean_future_ic:+.3f} | {q.mean_A_excess:+.2%} | {q.relative_win_rate:.1%} |')
 lines+=['','E与P都可以及时计算，但是否有前瞻信息取决于其与随后表现的关系。E高不保证趋势持续，P高只代表排名稳定。年度行业池变化、共同10行业对照与多个K结果都要一起看，不能只选择好看的分组。','', '这是排序信息诊断，无现金账户、费用或动态切换，不将这些条件均值称为净账户收益，也不报告不适用的账户夏普、alpha/beta、最大回撤、换手率。若改为可执行策略，需另做含成本的完整回测。', '', '[图表](A_meta_factors.png) · [因子逐期明细](factor_series.csv) · [逐年关系](yearly.csv) · [分组结果](conditional_results.csv)']
 (OUT/'A的有效性与稳定性.md').write_text('\n'.join(lines),encoding='utf-8')
 (OUT/'checks.json').write_text(json.dumps(dict(rows=len(z),efficacy_completed_outcomes_only=True,persistence_adjacent_calendar_months_only=True,live_strategy_changed=False),indent=2))
 print(summary.to_string(index=False));print(state.to_string(index=False))

if __name__=='__main__':main()
