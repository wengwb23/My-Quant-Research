"""Factorial ablation of original A20 adjustments, fixed ex ante states."""
from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_A_adjustment_mechanism_results'

def main():
 OUT.mkdir(exist_ok=True)
 protocol=dict(scores='raw R20; raw-beta_m*R300; raw-beta_s*(R500-R300); original A20. Beta from same original60/252joint regression, NOT refit univariate. Same75monthlypairs/pools.',states='All; breadth>0.5 vs<=0.5; R300_20>0 vs<=0; spread20>0 vs<=0; breadth x market four states. All known at signal, thresholds fixed not optimized.',decomposition='Shapley2fixedmodules applied to IC and top5 gross excess. Average addition in both orders; sums exactly to A20-minus-raw on each observation. Accounting of chosen interventions, not causal/economic attribution.',inference='5000 circular6calendarmonth blocks, paired deltas and explicit state contrasts. No multiple-research-path adjustment, old sample not OOS. No live edits or account backtest.')
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
 src=ROOT/'research/results/research_etf_A_time_scales_results';p=pd.read_parquet(src/'input_prices.parquet');px=p.pivot(index='date',columns='ts_code',values='adj_close').sort_index();beta=pd.read_parquet(src/'beta_audit.parquet').set_index(['signal','code']);panel=pd.read_parquet(ROOT/'research/results/research_A_time_components_results/component_panel.parquet');meta=pd.read_csv(ROOT/'research/results/research_A_failure_states_results/monthly_diagnostics.csv');rows=[];allocation=[];scorepanel=[]
 for (scope,period),g in panel.groupby(['scope','period']):
  g=g.set_index('code').sort_index();t=px.index.get_loc(g.signal.iloc[0]);r=px.iloc[t]/px.iloc[t-20]-1;b=beta.loc[g.signal.iloc[0]].loc[g.index];market=r['510300.SH'];spread=r['510500.SH']-market;raw=r[g.index];cm=-b.beta_m*market;cs=-b.beta_s*spread
  scores={'raw':raw,'market_only':raw+cm,'spread_only':raw+cs,'A20':raw+cm+cs};assert np.allclose(scores['A20'],g.A20)
  breadth=meta[meta.scope.eq(scope)&meta.period.eq(period)].iloc[0].breadth;state=dict(scope=scope,period=period,year=int(period[:4]),breadth=breadth,market20=market,spread20=spread,n=len(g));values={};f=g.future
  for name,s in scores.items():
   chosen=s.sort_values(ascending=False,kind='stable').head(5).index;values[name]=dict(excess=f[chosen].mean()-f.mean(),ic=s.corr(f,method='spearman'),selected=','.join(chosen))
  for name,v in values.items():rows.append(dict(**state,score=name,**v,delta=v['excess']-values['raw']['excess'],delta_ic=v['ic']-values['raw']['ic']))
  for metric in ['excess','ic']:
   v={k:q[metric] for k,q in values.items()};market_share=.5*(v['market_only']-v['raw']+v['A20']-v['spread_only']);spread_share=.5*(v['spread_only']-v['raw']+v['A20']-v['market_only']);assert np.isclose(market_share+spread_share,v['A20']-v['raw']);allocation.append(dict(**state,metric=metric,market_contribution=market_share,spread_contribution=spread_share,total=v['A20']-v['raw']))
  for code in g.index:scorepanel.append(dict(**state,code=code,raw20=raw[code],market_correction=cm[code],spread_correction=cs[code],A20=g.loc[code,'A20']))
 z=pd.DataFrame(rows);a=pd.DataFrame(allocation);z.to_csv(OUT/'paired_scores.csv',index=False);a.to_csv(OUT/'module_allocations.csv',index=False);pd.DataFrame(scorepanel).to_parquet(OUT/'score_components.parquet',index=False)
 calendar=pd.period_range('2020-01','2026-11',freq='M').astype(str);n=len(calendar);rng=np.random.default_rng(202611182);ids=((rng.integers(n,size=(5000,14))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def draw(g,col):
  v=g.groupby('period')[col].agg(['sum','count']).reindex(calendar,fill_value=0);den=v['count'].to_numpy()[ids].sum(1);return v['sum'].to_numpy()[ids].sum(1)/np.maximum(den,1),den
 def ci(g,col):
  v,den=draw(g,col);return np.quantile(v[den>0],[.025,.975]) if len(g)>=12 else [np.nan,np.nan]
 def states(g):
  out=[('all',pd.Series(True,index=g.index)),('breadth_high',g.breadth>.5),('breadth_low',g.breadth<=.5),('market_up',g.market20>0),('market_nonup',g.market20<=0),('spread_up',g.spread20>0),('spread_nonup',g.spread20<=0)]
  for b in [True,False]:
   for m in [True,False]:out.append((f'B{int(b)}_M{int(m)}',((g.breadth>.5)==b)&((g.market20>0)==m)))
  return out
 summaries=[]
 for (scope,score),g in z.groupby(['scope','score']):
  for state,mask in states(g):
   v=g[mask]
   for metric in ['excess','ic','delta','delta_ic']:
    lo,hi=ci(v,metric);summaries.append(dict(scope=scope,score=score,state=state,metric=metric,n=len(v),mean=v[metric].mean(),ci_low=lo,ci_high=hi))
 summary=pd.DataFrame(summaries);summary.to_csv(OUT/'summary.csv',index=False);alloc=[]
 for (scope,metric),g in a.groupby(['scope','metric']):
  for state,mask in states(g):
   v=g[mask]
   for col in ['market_contribution','spread_contribution','total']:
    lo,hi=ci(v,col);alloc.append(dict(scope=scope,metric=metric,state=state,module=col,n=len(v),mean=v[col].mean(),ci_low=lo,ci_high=hi))
 al=pd.DataFrame(alloc);al.to_csv(OUT/'allocation_summary.csv',index=False)
 contrasts=[]
 for scope,g in z[z.score.eq('A20')].groupby('scope'):
  for label,mask in [('breadth',g.breadth>.5),('market',g.market20>0),('spread',g.spread20>0)]:
   for metric in ['delta','delta_ic']:
    hi,nh=draw(g[mask],metric);lo,nl=draw(g[~mask],metric);valid=(nh>0)&(nl>0);l,h=np.quantile((hi-lo)[valid],[.025,.975]);contrasts.append(dict(scope=scope,state=label,metric=metric,difference=g[mask][metric].mean()-g[~mask][metric].mean(),ci_low=l,ci_high=h))
 pd.DataFrame(contrasts).to_csv(OUT/'state_contrasts.csv',index=False);z.groupby(['scope','score','year']).agg(n=('delta','size'),excess=('excess','mean'),delta=('delta','mean'),ic=('ic','mean'),delta_ic=('delta_ic','mean')).to_csv(OUT/'yearly.csv')
 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
 fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
 for ax,scope in zip(axes,['annual_pool','common10']):
  for j,module in enumerate(['market_contribution','spread_contribution']):
   v=al[al.scope.eq(scope)&al.metric.eq('excess')&al.module.eq(module)].set_index('state').reindex(['all','market_up','market_nonup']);ax.errorbar(np.arange(3)+j*.1,v['mean']*100,yerr=[(v['mean']-v.ci_low)*100,(v.ci_high-v['mean'])*100],fmt='o',capsize=3,label=module)
  ax.set_xticks(np.arange(3),['全部','市场上涨','市场未上涨']);ax.axhline(0,color='grey');ax.set_title(scope);ax.set_ylabel('A减原涨幅的模块分摊（每月百分点）');ax.legend()
 fig.suptitle('固定原β的两个调整项消融｜非因果归因，未扣成本');fig.savefig(OUT/'adjustments.png',dpi=150);plt.close(fig)
 lines=['# A相对原始强势：究竟哪个调整项有用？','','固定原A20：R_i−βm_i R300−βs_i(R500−R300)。所有β均来自原来的双因子联合回归，沿用252/60日平均斜率。只扣某项时不重新拟合单因子模型，确保只改变调整项。', '', '同一75个月度配对、ETF池及下一期开盘至月末收盘，前五等权减同池均值。raw为原始20日收益，market_only只减市场项，spread_only只减500−300项，A20两项都减。', '', '## 全期配对结果','','| 池 | 分数 | 相对同行 | 相对原涨幅增量 | 增量95%区间 | 平均IC |','|---|---|---:|---:|---|---:|']
 for (scope,score),g in summary[summary.state.eq('all')].groupby(['scope','score']):
  e=g[g.metric.eq('excess')].iloc[0];v=g[g.metric.eq('delta')].iloc[0];ic=g[g.metric.eq('ic')].iloc[0];lines.append(f'| {scope} | {score} | {e["mean"]:+.2%} | {v["mean"]:+.2%} | [{v.ci_low:+.2%},{v.ci_high:+.2%}] | {ic["mean"]:+.3f} |')
 lines+=['','## 模块分摊不是经济因果','','设某一观察下的前五超额收益（或IC）为F(调整项集合)。市场项分摊=0.5{F(M)−F(空)+F(M,S)−F(S)}；另一项对称定义，两者逐期精确加总为F(A)−F(raw)。这是两个固定算法模块在两种加入顺序下的平均边际效果，不代表两种经济风险相互独立。排序非线性，不能用分数直接线性分摊收益。', '', '## 状态口径及限制','','广度>50%为多数行业上涨，市场状态用300过去20日收益正负，风格代理状态用500−300过去20日累计收益差正负；另存四交叉状态。广度继承自然月口径，与20日市场窗口略不同。状态均信号日已知，不优化阈值。某组显著另一组不显著不代表组间差异，state_contrasts.csv直接检验差异。', '', '区间按6日历月循环块5000次，少于12个月不报区间；旧历史探索、未作全研究路径多重校正，无新增样本外。代理差不是纯规模，结果不能解释为资金身份或因果收益来源。这里没有正式策略广度切换、双窗口、倾斜配权、账户/费用/整手，不报告账户年化、夏普、alpha/beta、回撤、换手；实盘不变。', '', '[全部统计](summary.csv) · [模块分摊](allocation_summary.csv) · [状态差异](state_contrasts.csv) · [逐年](yearly.csv) · [图表](adjustments.png)']
 (OUT/'A调整项机制检验.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(month_pools=150,A_exactly_reproduced=True,module_allocations_add_up=True,no_refit_beta=True,no_live_change=True),indent=2));print(summary[summary.state.eq('all')&summary.metric.isin(['delta','delta_ic'])].to_string(index=False));print(al[al.metric.eq('excess')&al.state.isin(['all','market_up','market_nonup'])].to_string(index=False));print(pd.DataFrame(contrasts).to_string(index=False))

if __name__=='__main__':
 import sys
 sys.stdout.reconfigure(encoding='utf-8');main()
