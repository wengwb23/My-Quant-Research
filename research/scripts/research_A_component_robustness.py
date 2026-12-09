"""Boundary perturbation and projection order, without picking a winning strategy."""
from pathlib import Path
from itertools import product,permutations
import json
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_A_component_robustness_results'

def main():
 OUT.mkdir(exist_ok=True)
 grids=list(product([105,126,147],[18,21,24],[3,5,7]))
 (OUT/'protocol.json').write_text(json.dumps(dict(grid=grids,base=[126,21,5],orders=list(permutations('MSJ')),rules='All27boundary settings reported; no best setting selected. Same75monthlypairs and historical pools. Same signal-date beta, top5 equal nextopen. Six orders at base; S residual on both M,J is order-independent conditional score, not causal factor.',inference='5000 circular6calendar month blocks. No full research multiplicity correction; reused history not OOS; gross diagnostics no live change.'),indent=2))
 src=ROOT/'research/results/research_etf_A_time_scales_results';p=pd.read_parquet(src/'input_prices.parquet');px=p.pivot(index='date',columns='ts_code',values='adj_close').sort_index();op=p.pivot(index='date',columns='ts_code',values='open').reindex_like(px);cl=p.pivot(index='date',columns='ts_code',values='close').reindex_like(px);beta=pd.read_parquet(src/'beta_audit.parquet').set_index(['signal','code']);meta=pd.read_csv(ROOT/'research/results/research_A_failure_states_results/monthly_diagnostics.csv',parse_dates=['signal','entry','exit']);detail=pd.read_csv(ROOT/'research/results/research_A_failure_states_results/industry_details.csv');rows=[];audit=[]
 for q in meta.itertuples():
  codes=sorted(detail[detail.scope.eq(q.scope)&detail.period.eq(q.period)].code);t=px.index.get_loc(q.signal);b=beta.loc[q.signal].loc[codes]
  def score(a,c):
   r=px.iloc[t-c]/px.iloc[t-a]-1;return (r[codes]-b.beta_m*r['510300.SH']-b.beta_s*(r['510500.SH']-r['510300.SH'])).to_numpy()
  f=(px.loc[q.exit,codes]/px.loc[q.entry,codes]*cl.loc[q.entry,codes]/op.loc[q.entry,codes]-1).to_numpy();base=score(20,0)
  def outcome(x):
   selected=np.argsort(-x,kind='stable')[:5];return float(f[selected].mean()-f.mean()),float(pd.Series(x).corr(pd.Series(f),method='spearman'))
  base_excess,base_ic=outcome(base)
  def record(label,setting,name,x):
   assert np.isfinite(x).all();e,i=outcome(x);rows.append(dict(scope=q.scope,period=q.period,year=int(q.period[:4]),breadth=q.breadth,experiment=label,setting=setting,score=name,excess=e,delta=e-base_excess,ic=i,delta_ic=i-base_ic))
  def residual(y,x):
   return y-x@np.linalg.lstsq(x,y,rcond=None)[0]
  for long,month,short in grids:
   x=pd.DataFrame({'M':score(long,month),'S':score(month,short),'J':score(short,0)});x=x-x.mean();m=x.M.to_numpy();s=x.S.to_numpy();j=x.J.to_numpy();su=residual(s,m[:,None]);sa=residual(s,np.column_stack([m,j]));ju=residual(j,np.column_stack([m,s]));setting=f'{long}_{month}_{short}'
   for name,value in [('S_unique',su),('S_all_unique',sa),('J_all_unique',ju)]:record('grid',setting,name,value)
   if (long,month,short)==(126,21,5):
    for order in permutations('MSJ'):
     vs=[]
     for name in order:
      y=x[name].to_numpy();v=residual(y,np.column_stack(vs)) if vs else y;vs.append(v);record('order',''.join(order),name,v)
     mat=np.column_stack(vs);g=mat.T@mat;np.fill_diagonal(g,0);audit.append(abs(g).max());assert abs(g).max()<1e-10
 z=pd.DataFrame(rows);z.to_csv(OUT/'paired_results.csv',index=False)
 months=pd.period_range('2020-01','2026-11',freq='M').astype(str);n=len(months);rng=np.random.default_rng(202611177);ids=((rng.integers(n,size=(5000,14))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def ci(v,col):
  a=v.groupby('period')[col].agg(['sum','count']).reindex(months,fill_value=0);den=a['count'].to_numpy()[ids].sum(1);x=a['sum'].to_numpy()[ids].sum(1)/np.maximum(den,1);return np.quantile(x[den>0],[.025,.975])
 summaries=[]
 for keys,g in z.groupby(['scope','experiment','setting','score']):
  lo,hi=ci(g,'delta');il,ih=ci(g,'ic');summaries.append(dict(scope=keys[0],experiment=keys[1],setting=keys[2],score=keys[3],n=len(g),excess=g.excess.mean(),delta=g.delta.mean(),ci_low=lo,ci_high=hi,ic=g.ic.mean(),ic_low=il,ic_high=ih))
 summary=pd.DataFrame(summaries);summary.to_csv(OUT/'summary.csv',index=False)
 grid=summary[summary.experiment.eq('grid')];overview=grid.groupby(['scope','score']).agg(settings=('ic','size'),positive_IC=('ic',lambda s:(s>0).sum()),IC_interval_above0=('ic_low',lambda s:(s>0).sum()),ic_min=('ic','min'),ic_median=('ic','median'),ic_max=('ic','max'),delta_min=('delta','min'),delta_median=('delta','median'),delta_max=('delta','max'),positive_delta=('delta',lambda s:(s>0).sum()));overview.to_csv(OUT/'grid_overview.csv')
 z.groupby(['scope','experiment','setting','score','year']).agg(n=('ic','size'),ic=('ic','mean'),excess=('excess','mean'),delta=('delta','mean')).to_csv(OUT/'yearly.csv')
 # Equal setting average per month: correlated robustness envelope, not27 independent signals.
 envelope=z[z.experiment.eq('grid')].groupby(['scope','period','score']).agg(ic=('ic','mean'),excess=('excess','mean'),delta=('delta','mean')).reset_index();envelope.to_csv(OUT/'grid_monthly_average.csv',index=False)
 lines=['# A时间分量：边界与正交化顺序稳健性','','沿用2020—2026年75个月度配对，两种历史行业池，β、ETF池、未来开盘口径保持不变。', '', '中期M=Q(t−L,t−W)，近期S=Q(t−W,t−H)，冲击J=Q(t−H,t)，L∈{105,126,147}，W∈{18,21,24}，H∈{3,5,7}，共27种全部报告，不选收益最高参数。Q仍为累计简单收益扣原双代理，非精确加法分解。', '', '每个信号日横截面中心化。S_unique为S对M投影后的残差；S_all_unique为S对M和J投影后的残差；J_all_unique为J对M和S投影后的残差。对同一控制空间做最小二乘投影，结果不受控制列顺序影响，但仍依赖控制变量定义。', '', '基础边界126/21/5另做MSJ所有6种顺序的Gram-Schmidt，每步保留已去重分量；同一个变量排第1/2/3可能含义不同。每步仅用截至信号日已知价格，不使用未来收益。', '', '## 边界检验概览','','| 池 | 分量 | 正IC设置数/27 | IC范围 | 相对A20增量范围 |','|---|---|---:|---|---|']
 for (scope,name),q in overview.iterrows():lines.append(f'| {scope} | {name} | {int(q.positive_IC)}/27 | [{q.ic_min:+.3f},{q.ic_max:+.3f}] | [{q.delta_min:+.2%},{q.delta_max:+.2%}] |')
 lines+=['','## 基础边界的顺序检验','','| 池 | 顺序 | 分量 | 平均IC | 下月相对同行 | 相对A20增量 |','|---|---|---|---:|---:|---:|']
 for q in summary[summary.experiment.eq('order')&summary.score.eq('S')].itertuples():lines.append(f'| {q.scope} | {q.setting} | {q.score} | {q.ic:+.3f} | {q.excess:+.2%} | {q.delta:+.2%} |')
 lines+=['', '区间采用6日历月循环块5000次；27设置共享同一历史，不是27次独立证据，区间没有全研究路径多重校正。当前有限截面正交不保证经济机制独立或未来稳定，也不能把分量组合收益当成原策略收益归因。', '', '缺乏新样本外，诊断未含现金账户/成本/整手，不报告账户夏普、年化、alpha/beta、回撤与换手；原实盘不变。不能从网格选最好设置立即实盘。', '', '[全部统计及区间](summary.csv) · [网格概览](grid_overview.csv) · [逐年结果](yearly.csv) · [逐期结果](paired_results.csv)']
 (OUT/'时间分量稳健性.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(month_pools=150,grid_settings=27,orders=6,orthogonality_checks=len(audit),max_cross_product=float(max(audit)),finite_scores=True,live_changed=False),indent=2));print(overview.to_string());print(summary[summary.experiment.eq('order')&summary.score.eq('S')].to_string(index=False))

if __name__=='__main__':
 import sys
 sys.stdout.reconfigure(encoding='utf-8');main()
