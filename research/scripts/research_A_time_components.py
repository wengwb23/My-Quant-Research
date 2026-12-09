"""Economic time components and signal-date cross-sectional orthogonalization."""
from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_A_time_components_results'

def main():
 OUT.mkdir(exist_ok=True)
 protocol={'windows':'M=t-126 to t-21; S=t-21 to t-5; J=t-5 to t. Nonoverlapping simple cumulative proxy-adjusted returns, same signal-date beta. A20 retained baseline; A21 additional. Not original A exact additive decomposition, not paper replication.',
 'orthogonalization':'At each signal within same scope center M,S,J. Gram Schmidt M first, S residual on M, J residual on M and S. Uses only current scores, no future outcome. Coefficients vary and order matters; no universal economic basis.',
 'outcome':'Same prior75monthly paired windows2020-2026, nextmonth first open to last close, top5 equal vs pool. No live edits. Breadth>0.5 descriptive.',
 'inference':'5000 circular6calendar month blocks, exploratory no multiple adjustment, not OOS.'}
 (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 src=ROOT/'research/results/research_etf_A_time_scales_results';p=pd.read_parquet(src/'input_prices.parquet');px=p.pivot(index='date',columns='ts_code',values='adj_close').sort_index();op=p.pivot(index='date',columns='ts_code',values='open').reindex_like(px);cl=p.pivot(index='date',columns='ts_code',values='close').reindex_like(px)
 beta=pd.read_parquet(src/'beta_audit.parquet').set_index(['signal','code']);meta=pd.read_csv(ROOT/'research/results/research_A_failure_states_results/monthly_diagnostics.csv',parse_dates=['signal','entry','exit']);d=pd.read_csv(ROOT/'research/results/research_A_failure_states_results/industry_details.csv');old=pd.read_parquet(src/'paired_scores.parquet');rows=[];panel=[];audits=[];corr=[]
 for q in meta.itertuples():
  codes=sorted(d[d.scope.eq(q.scope)&d.period.eq(q.period)].code);t=px.index.get_loc(q.signal);b=beta.loc[q.signal].loc[codes]
  def score(left,right):
   r=px.iloc[t-right]/px.iloc[t-left]-1;return r[codes]-b.beta_m*r['510300.SH']-b.beta_s*(r['510500.SH']-r['510300.SH'])
  x=pd.DataFrame({'M':score(126,21),'S':score(21,5),'J':score(5,0),'A20':score(20,0),'A21':score(21,0)})
  assert np.isfinite(x).all().all()
  center=x[['M','S','J']]-x[['M','S','J']].mean();m=center.M.to_numpy();s=center.S.to_numpy();j=center.J.to_numpy()
  bs=np.linalg.lstsq(m[:,None],s,rcond=None)[0];sr=s-m*bs[0];xx=np.column_stack([m,sr]);bj=np.linalg.lstsq(xx,j,rcond=None)[0];jr=j-xx@bj
  x['M_basis']=m;x['S_unique']=sr;x['J_unique']=jr
  gram=x[['M_basis','S_unique','J_unique']].to_numpy();off=gram.T@gram;np.fill_diagonal(off,0);assert abs(off).max()<1e-10
  audits.append(dict(scope=q.scope,period=q.period,S_on_M=bs[0],J_on_M=bj[0],J_on_S_unique=bj[1],max_cross_product=abs(off).max()))
  for a,c in [('M','S'),('M','J'),('S','J')]:corr.append(dict(scope=q.scope,period=q.period,pair=a+'_'+c,correlation=x[a].corr(x[c])))
  future=px.loc[q.exit,codes]/px.loc[q.entry,codes]*cl.loc[q.entry,codes]/op.loc[q.entry,codes]-1;pool=future.mean()
  baseline=future[x.A20.sort_values(ascending=False,kind='stable').head(5).index].mean()-pool
  saved=old[old.scope.eq(q.scope)&old.scale.eq('month')&old.period.eq(q.period)&old.score.eq('A20')].iloc[0];assert np.isclose(saved.top_excess,baseline)
  for name in ['A20','A21','M','S','J','S_unique','J_unique']:
   chosen=x[name].sort_values(ascending=False,kind='stable').head(5).index;excess=future[chosen].mean()-pool
   rows.append(dict(scope=q.scope,period=q.period,year=int(q.period[:4]),breadth=q.breadth,score=name,excess=excess,delta=excess-baseline,ic=x[name].corr(future,method='spearman'),selected=','.join(chosen)))
  x['future']=future;x['scope']=q.scope;x['period']=q.period;x['signal']=q.signal;panel.append(x.reset_index(names='code'))
 z=pd.DataFrame(rows);z.to_csv(OUT/'paired_scores.csv',index=False);pd.concat(panel).to_parquet(OUT/'component_panel.parquet',index=False);pd.DataFrame(audits).to_csv(OUT/'projection_audit.csv',index=False);pd.DataFrame(corr).to_csv(OUT/'raw_component_correlations.csv',index=False)
 months=pd.period_range('2020-01','2026-11',freq='M').astype(str);n=len(months);rng=np.random.default_rng(202611176);ids=((rng.integers(n,size=(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def ci(g,col):
  a=g.groupby('period')[col].agg(['sum','count']).reindex(months,fill_value=0);den=a['count'].to_numpy()[ids].sum(1);v=a['sum'].to_numpy()[ids].sum(1)/np.maximum(den,1);return np.quantile(v[den>0],[.025,.975])
 summaries=[]
 for (scope,score),g in z.groupby(['scope','score']):
  for state,v in [('all',g),('majority_up',g[g.breadth>.5]),('not_majority_up',g[g.breadth<=.5])]:
   lo,hi=ci(v,'delta');il,ih=ci(v,'ic');summaries.append(dict(scope=scope,score=score,state=state,n=len(v),excess=v.excess.mean(),delta=v.delta.mean(),ci_low=lo,ci_high=hi,ic=v.ic.mean(),ic_low=il,ic_high=ih))
 summary=pd.DataFrame(summaries);summary.to_csv(OUT/'summary.csv',index=False);z.groupby(['scope','score','year']).agg(n=('excess','size'),excess=('excess','mean'),delta=('delta','mean'),ic=('ic','mean')).to_csv(OUT/'yearly.csv')
 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(figsize=(11,5),constrained_layout=True);names=['A21','M','S','J','S_unique','J_unique']
 for j,scope in enumerate(['annual_pool','common10']):
  s=summary[summary.scope.eq(scope)&summary.state.eq('all')].set_index('score').reindex(names);ax.errorbar(np.arange(6)+j*.1,s.delta*100,yerr=[(s.delta-s.ci_low)*100,(s.ci_high-s.delta)*100],fmt='o',capsize=3,label=scope)
 ax.set_xticks(np.arange(6),names);ax.axhline(0,color='grey');ax.set_ylabel('每月相对A20增量（百分点）');ax.set_title('时间分量与正交化｜未扣成本，非完整策略');ax.legend();fig.savefig(OUT/'components.png',dpi=150);plt.close(fig)
 lines=['# A的时间分量与信号日正交化','','2020—2026年75个月度配对，两种既有行业池；均使用原β和下一月开盘至月末收盘口径。',
 '', '## 定义','','Q_i(a,b)=P_i,b/P_i,a−1−βm,i,t(P300,b/P300,a−1)−βs,i,t[(P500,b/P500,a−1)−(P300,b/P300,a−1)]。β为截至t的原60/252日拟合斜率均值，不重新优化。',
 '', 'M=Q(t−126,t−21)，S=Q(t−21,t−5)，J=Q(t−5,t)。均为交易日，不重叠；A20=Q(t−20,t)、A21=Q(t−21,t)为对照。M约5个月且跳过最近1个月，不是严格6自然月，更不是论文FF三因子36月残差标准化的复刻。',
 '', '累计简单收益含复利项，因此M+S+J不等于长窗原A；本轮是时间分量候选，不宣称精确收益归因。各窗口长度不同、原始幅度不可直接比较。',
 '', '当期横截面中心化得到m,s,j；b=argmin||s−bm||²，S_unique=s−bm；(c,d)=argmin||j−cm−dS_unique||²，J_unique=j−cm−dS_unique。只使用截至t已知分数，不使用未来收益。每期重新计算；顺序M→S→J，样本内正交不等于经济独立。排序不会因为单独中心化改变。',
 '', '## 固定排序诊断','','每个候选前五等权减同池收益；相对A20增量配对，6日历月块5000次。原A20逐期复现前轮结果。',
 '', '| 池 | 分量 | 月数 | 下月相对同行 | 相对A20增量 | 增量95%区间 | 平均IC |','|---|---|---:|---:|---:|---|---:|']
 for q in summary[summary.state.eq('all')].itertuples():lines.append(f'| {q.scope} | {q.score} | {q.n} | {q.excess:+.2%} | {q.delta:+.2%} | [{q.ci_low:+.2%},{q.ci_high:+.2%}] | {q.ic:+.3f} |')
 lines+=['', '广度分组完整保存在summary.csv，逐年保存在yearly.csv。多候选未经全研究路径多重校正，旧历史非独立样本外。用当期截面剥离的是线性重复分数，不能凭正交性宣称机制已分离，也不能将某分量收益当作原策略收益贡献。', '', '未交易对冲、无现金账户/整手/成本/动态仓位，不报告账户年化、夏普、alpha/beta、回撤或换手；正式策略及看板未改。', '', '[分量对照图](components.png) · [逐年检验](yearly.csv) · [投影系数审计](projection_audit.csv) · [完整统计](summary.csv)']
 (OUT/'A的时间分量研究.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(paired_month_pools=len(audits),A20_baseline_reproduced=True,cross_products_below_1e_minus_10=True,all_inputs_finite=True,no_live_change=True),indent=2));print(summary[summary.state.eq('all')].to_string(index=False))

if __name__=='__main__':
 import sys
 sys.stdout.reconfigure(encoding='utf-8');main()
