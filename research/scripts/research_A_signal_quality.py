"""Price trend and path quality of A; fixed, unoptimized paired diagnostics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/research_A_signal_quality_results'

def main():
 OUT.mkdir(exist_ok=True)
 src=ROOT/'research/results/research_etf_A_time_scales_results'
 p=pd.read_parquet(src/'input_prices.parquet').pivot(index='date',columns='ts_code',values='adj_close').sort_index();dr=p.pct_change(fill_method=None)
 b=pd.read_parquet(src/'beta_audit.parquet').set_index(['signal','code'])
 periods=pd.read_csv(ROOT/'research/results/research_etf_time_scales_results/periods.csv',parse_dates=['prior'])
 detail=pd.read_csv(ROOT/'research/results/research_A_failure_states_results/industry_details.csv')
 meta=pd.read_csv(ROOT/'research/results/research_A_failure_states_results/monthly_diagnostics.csv',parse_dates=['signal','entry','exit'])
 observations=[];trials=[];slices=[];missing=0
 for q in meta.itertuples():
  g=detail[(detail.scope==q.scope)&detail.period.eq(q.period)].set_index('code').copy();codes=g.index
  prior=periods[(periods.scope==q.scope)&periods.scale.eq('month')&periods.period.eq(q.period)].iloc[0].prior
  v=dr.loc[(dr.index>prior)&(dr.index<=q.signal),codes];bb=b.loc[q.signal].loc[codes]
  u=v.sub(dr.loc[v.index,'510300.SH'].to_numpy()[:,None]*bb.beta_m.to_numpy(),axis=0).sub((dr.loc[v.index,'510500.SH']-dr.loc[v.index,'510300.SH']).to_numpy()[:,None]*bb.beta_s.to_numpy(),axis=0)
  if u.isna().any().any():missing+=1;continue
  pos=u.clip(lower=0);g['efficiency']=u.sum()/u.abs().sum().replace(0,np.nan)
  g['positive_days']=u.gt(0).mean();g['concentration']=pos.apply(lambda x:x.nlargest(2).sum())/pos.sum().replace(0,np.nan)
  g['signed_snr']=u.mean()/u.std(ddof=1).replace(0,np.nan)*np.sqrt(len(u))
  assert np.isfinite(g[['efficiency','positive_days','concentration','signed_snr']]).all().all()
  g['scope']=q.scope;g['period']=q.period;g['signal']=q.signal;g['path_sum']=u.sum();observations.append(g.reset_index())
  future=g.future_return;baseline=future[g.selected].mean()-future.mean()
  assert np.isclose(baseline,q.A_excess)
  scores={'A':g.A,'A_plus_efficiency':g.A.rank(pct=True)+g.efficiency.rank(pct=True),'A_plus_diffusion':g.A.rank(pct=True)+(-g.concentration).rank(pct=True),'A_plus_snr':g.A.rank(pct=True)+g.signed_snr.rank(pct=True)}
  # Absolute-up preference preserves 5 names and exposure; never invent cash returns.
  price_codes=g.sort_values(['past_return'],kind='stable').index
  ordered=g.assign(up=g.past_return.gt(0)).sort_values(['up','A'],ascending=[False,False],kind='stable').head(5).index
  for name,score in scores.items():
   chosen=score.sort_values(ascending=False,kind='stable').head(5).index
   value=future[chosen].mean()-future.mean();trials.append(dict(scope=q.scope,period=q.period,signal=q.signal,year=q.signal.year,variant=name,excess=value,delta=value-baseline,selected=','.join(chosen)))
  val=future[ordered].mean()-future.mean();trials.append(dict(scope=q.scope,period=q.period,signal=q.signal,year=q.signal.year,variant='positive_price_first',excess=val,delta=val-baseline,selected=','.join(ordered)))
  selected=g[g.selected]
  for label,mask in [('price_up',selected.past_return>0),('price_nonpositive',selected.past_return<=0),('positive_A_price_down',(selected.A>0)&(selected.past_return<=0))]:
   s=selected[mask]
   if len(s):slices.append(dict(scope=q.scope,period=q.period,property=label,n=len(s),future_mean=s.future_return.mean(),excess=s.future_return.mean()-future.mean()))
  for quality,ascending in [('efficiency',False),('concentration',True),('signed_snr',False)]:
   ordered=selected.sort_values(quality,ascending=ascending,kind='stable');hi=ordered.iloc[:2];lo=ordered.iloc[-2:]
   slices.append(dict(scope=q.scope,period=q.period,property=quality+'_high_minus_low',n=4,future_mean=hi.future_return.mean()-lo.future_return.mean(),excess=hi.future_return.mean()-lo.future_return.mean()))
 z=pd.DataFrame(trials);o=pd.concat(observations);s=pd.DataFrame(slices)
 z.to_csv(OUT/'paired_variants.csv',index=False);o.to_parquet(OUT/'quality_observations.parquet',index=False);s.to_csv(OUT/'within_top5_properties.csv',index=False)
 months=pd.period_range('2020-01','2026-11',freq='M').astype(str);n=len(months);rng=np.random.default_rng(202611173);ix=((rng.integers(n,size=(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def ci(g,col):
  a=g.assign(month=g.period).groupby('month')[col].agg(['sum','count']).reindex(months,fill_value=0);den=a['count'].to_numpy()[ix].sum(1);x=a['sum'].to_numpy()[ix].sum(1)/np.maximum(den,1);return np.quantile(x[den>0],[.025,.975])
 rows=[]
 for (scope,variant),g in z.groupby(['scope','variant']):
  lo,hi=ci(g,'delta');rows.append(dict(scope=scope,variant=variant,n=len(g),excess=g.excess.mean(),delta=g.delta.mean(),ci_low=lo,ci_high=hi))
 summary=pd.DataFrame(rows);summary.to_csv(OUT/'summary.csv',index=False)
 ss=[]
 for (scope,prop),g in s.groupby(['scope','property']):
  lo,hi=ci(g,'excess');ss.append(dict(scope=scope,property=prop,months=len(g),stock_observations=g.n.sum(),mean_excess=g.excess.mean(),ci_low=lo,ci_high=hi))
 prop=pd.DataFrame(ss);prop.to_csv(OUT/'property_summary.csv',index=False)
 z.groupby(['scope','variant','year']).agg(n=('delta','size'),delta=('delta','mean'),excess=('excess','mean')).to_csv(OUT/'yearly.csv')
 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(figsize=(11,5),constrained_layout=True)
 names=['positive_price_first','A_plus_efficiency','A_plus_diffusion','A_plus_snr']
 for j,scope in enumerate(['annual_pool','common10']):
  a=summary[summary.scope.eq(scope)].set_index('variant').loc[names];ax.errorbar(np.arange(4)+j*.1,a.delta*100,yerr=[(a.delta-a.ci_low)*100,(a.ci_high-a.delta)*100],fmt='o',capsize=4,label=scope)
 ax.set_xticks(np.arange(4),['优先价格上涨','A+路径效率','A+分散积累','A+信噪比']);ax.axhline(0,color='grey');ax.set_ylabel('相对原A每月增量（百分点）');ax.set_title('A质量诊断｜同池同月份，未扣成本，非实盘策略');ax.legend();fig.savefig(OUT/'A_quality.png',dpi=150);plt.close(fig)
 lines=['# A本身的质量：绝对趋势与积累路径','','沿用2020—2026-11-17的月度A_period行业诊断，前五等权，下一月首日开盘至月末收盘。未加入正式策略双窗口筛选、广度切换或倾斜配权。保持原A定义，不重新拟合系数。',
 '', '## 事前性质定义','','以信号日t已估计的原β固定回看当月，定义 u_i,d=r_i,d−β_m,i,t r_300,d−β_s,i,t(r_500,d−r_300,d)。不扣截距，全部价格≤t。u是日度模型调整收益，不是严格OLS残差；Σu也不等于由累计简单收益定义的原A，原A保持不变。',
 '', '路径效率Q=Σu/Σ|u|，取值[-1,1]；正向贡献集中度C=最大的两个正u之和/Σmax(u,0)，越低越分散；信噪比T=mean(u)/sd(u)×√n，标准差为样本标准差。T不作为统计t检验，忽略自相关时才有常见t统计量解释。',
 '', '## 固定对照设计','','价格上涨优先：先选当月价格收益>0者并按原A排序，不足5只用其余原A补足，始终五只，非现金止损。其余三个对照分别以原A百分位排名加Q排名、加−C排名、加T排名进行排序，等系数1:1，无参数搜索。这只是独立候选，不叠加选择收益最高者。共同10行业池同步重复。',
 '', '缺任何日度质量输入时整个月池排除，不填日价格；保留A与候选在完全相同月份配对。区间按6日历月循环分块5000次；多候选多轮探索未作全研究路径多重校正，不能当独立样本外。',
 '', '| 池 | 候选 | 月数 | 相对同行收益 | 相对原A增量 | 增量95%区间 |','|---|---|---:|---:|---:|---|']
 for q in summary.itertuples():lines.append(f'| {q.scope} | {q.variant} | {q.n} | {q.excess:+.2%} | {q.delta:+.2%} | [{q.ci_low:+.2%},{q.ci_high:+.2%}] |')
 lines+=['','## 原A前五内部的性质对照','','前三种price分组为每月有该组时计算组平均相对同行收益，分组月份不完全一致，不能直接相减作因果效果；quality高低组每月在原A前五内取质量最高2只与最低2只做差，不控制A数值大小、行业或风险暴露。', '', '| 池 | 性质 | 月数 | 均值 | 95%区间 |','|---|---|---:|---:|---|']
 for q in prop.itertuples():lines.append(f'| {q.scope} | {q.property} | {q.months} | {q.mean_excess:+.2%} | [{q.ci_low:+.2%},{q.ci_high:+.2%}] |')
 lines+=['',f'完整配对缺失日输入而排除的月池数：{missing}。', '', '本轮无现金账户、整手、交易成本和完整仓位路径，因此不报告账户年化/夏普/alpha/beta/回撤/换手，不把诊断均值称为净收益。若候选进入下一轮，需要按约定成本与正式倾斜策略配对验证，并补充更广行业池和真正后续数据。原实盘未修改。', '', '[对比图](A_quality.png) · [逐月对照](paired_variants.csv) · [逐年结果](yearly.csv) · [性质分组](property_summary.csv)']
 (OUT/'A本身的质量检验.md').write_text('\n'.join(lines),encoding='utf-8')
 (OUT/'checks.json').write_text(json.dumps(dict(missing_month_pools=missing,paired_month_pools=len(z)//5,baseline_reproduced=True,all_quality_finite=True,no_live_change=True),indent=2))
 print(summary.to_string(index=False));print(prop.to_string(index=False))

if __name__=='__main__':
 import sys
 sys.stdout.reconfigure(encoding='utf-8');main()
