"""High A: persistent model surprises versus changing return relationships."""
from pathlib import Path
import json
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_A_relationship_change_results'

def main():
 OUT.mkdir(exist_ok=True)
 (OUT/'protocol.json').write_text(json.dumps(dict(protocol='Freeze two-factor intercept/slopes on120rows ending t-20; >=100valid. Recent20 requires20valid; previous20 for persistence. No future outcomes in diagnostics.',change='Refit recent20 with intercept. Drift=sqrt(mean((demeaned recent factor X * (beta_recent-beta_frozen))^2))/frozen residual std. Measures slope instability, not proven structural break. Recentfit20 noisy.',persistence='Previous20 and recent20 sums of frozen-model residual / (sigma_frozen*sqrt(20)); positive day fraction; intercept explicitly removed unlike original A.',tests='OriginalA20top5; within original top5 two lowest drift minus two highest; two highest previous surprise minus two lowest. Fixed candidate ranks A+negative drift percentile, A+previous surprise percentile. Same monthly pool complete cases, no window/weight search.',limits='Same old2020-2026monthly observations; no causal statement or newOOS. Calendar6month blocks5000; unadjusted multiple tests; no live change.'),indent=2))
 src=ROOT/'research/results/research_etf_A_time_scales_results';p=pd.read_parquet(src/'input_prices.parquet');px=p.pivot(index='date',columns='ts_code',values='adj_close').sort_index();ret=px.pct_change(fill_method=None);panel=pd.read_parquet(ROOT/'research/results/research_A_time_components_results/component_panel.parquet');factor=pd.DataFrame({'m':ret['510300.SH'],'s':ret['510500.SH']-ret['510300.SH']});rows=[];trials=[];comparisons=[];exclusions=[]
 for (scope,period),g in panel.groupby(['scope','period']):
  g=g.set_index('code').sort_index();t=px.index.get_loc(g.signal.iloc[0]);features=[];valid=True
  for code in g.index:
   data=factor.assign(y=ret[code]);train=data.iloc[t-139:t-19].dropna();recent=data.iloc[t-19:t+1];prev=data.iloc[t-39:t-19]
   if len(train)<100 or recent.isna().any().any() or prev.isna().any().any():valid=False;break
   def x(z):return np.column_stack([np.ones(len(z)),z[['m','s']]])
   b=np.linalg.lstsq(x(train),train.y,rcond=None)[0];recentb=np.linalg.lstsq(x(recent),recent.y,rcond=None)[0];sigma=np.std(train.y-x(train)@b,ddof=3);assert sigma>0
   u=recent.y-x(recent)@b;old=prev.y-x(prev)@b;xx=recent[['m','s']]-recent[['m','s']].mean();drift=np.sqrt(np.square(xx.to_numpy()@(recentb[1:]-b[1:])).mean())/sigma
   features.append(dict(scope=scope,period=period,year=int(period[:4]),code=code,A=g.loc[code,'A20'],future=g.loc[code,'future'],drift=drift,prior_surprise=old.sum()/(sigma*np.sqrt(20)),recent_surprise=u.sum()/(sigma*np.sqrt(20)),positive_days=u.gt(0).mean(),frozen_alpha=b[0],frozen_beta_m=b[1],frozen_beta_s=b[2],recent_beta_m=recentb[1],recent_beta_s=recentb[2],sigma=sigma,train_first=str(train.index.min().date()),train_last=str(train.index.max().date()),recent_first=str(recent.index.min().date()),signal=str(g.signal.iloc[0].date())))
  if not valid:exclusions.append(dict(scope=scope,period=period,reason='missing_frozen_model_or_full20daily'));continue
  e=pd.DataFrame(features).set_index('code');rows.extend(features);top=e.A.sort_values(ascending=False,kind='stable').head(5).index;pool=e.future.mean();baseline=e.loc[top,'future'].mean()-pool
  for name,s in [('original_A',e.A),('A_plus_stability',e.A.rank(pct=True)+(-e.drift).rank(pct=True)),('A_plus_prior_surprise',e.A.rank(pct=True)+e.prior_surprise.rank(pct=True))]:
   chosen=s.sort_values(ascending=False,kind='stable').head(5).index;value=e.loc[chosen,'future'].mean()-pool;trials.append(dict(scope=scope,period=period,year=int(period[:4]),variant=name,excess=value,delta=value-baseline,selected=','.join(chosen)))
  selected=e.loc[top]
  for feature,asc in [('drift',True),('prior_surprise',False),('positive_days',False)]:
   ordered=selected.sort_values(feature,ascending=asc,kind='stable');hi=ordered.iloc[:2];lo=ordered.iloc[-2:];comparisons.append(dict(scope=scope,period=period,feature=feature,return_difference=hi.future.mean()-lo.future.mean(),A_difference=hi.A.mean()-lo.A.mean()))
 e=pd.DataFrame(rows);z=pd.DataFrame(trials);c=pd.DataFrame(comparisons);e.to_csv(OUT/'frozen_model_features.csv',index=False);z.to_csv(OUT/'paired_variants.csv',index=False);c.to_csv(OUT/'within_A_top5.csv',index=False);pd.DataFrame(exclusions).to_csv(OUT/'exclusions.csv',index=False)
 calendar=pd.period_range('2020-01','2026-11',freq='M').astype(str);n=len(calendar);rng=np.random.default_rng(202611185);ids=((rng.integers(n,size=(5000,14))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def ci(g,col):
  a=g.set_index('period')[col].reindex(calendar).to_numpy();den=np.isfinite(a)[ids].sum(1);b=np.nan_to_num(a)[ids].sum(1)/np.maximum(den,1);return np.quantile(b[den>0],[.025,.975])
 summary=[]
 for (scope,name),g in z.groupby(['scope','variant']):
  lo,hi=ci(g,'delta');summary.append(dict(scope=scope,variant=name,months=len(g),excess=g.excess.mean(),delta=g.delta.mean(),ci_low=lo,ci_high=hi))
 s=pd.DataFrame(summary);s.to_csv(OUT/'summary.csv',index=False);cs=[]
 for (scope,f),g in c.groupby(['scope','feature']):
  lo,hi=ci(g,'return_difference');cs.append(dict(scope=scope,feature=f,months=len(g),difference=g.return_difference.mean(),ci_low=lo,ci_high=hi,A_difference=g.A_difference.mean()))
 cs=pd.DataFrame(cs);cs.to_csv(OUT/'within_top5_summary.csv',index=False);z.groupby(['scope','variant','year']).agg(months=('delta','size'),delta=('delta','mean'),excess=('excess','mean')).to_csv(OUT/'yearly.csv')
 correlations=[]
 for (scope,period),g in e.groupby(['scope','period']):
  for f in ['drift','prior_surprise','recent_surprise','positive_days']:correlations.append(dict(scope=scope,period=period,feature=f,A_rank_correlation=g.A.corr(g[f],method='spearman')))
 cr=pd.DataFrame(correlations);cr.to_csv(OUT/'A_feature_correlations.csv',index=False);cr.groupby(['scope','feature']).A_rank_correlation.mean().to_csv(OUT/'A_feature_summary.csv')
 lines=['# 高A：持续超预期还是关系变化？','','沿用原A20信号与行业池，先以截至t−20的120交易日拟合含截距双因子模型，冻结系数，再观察信号前20日残差。原A不改变。训练需≥100条有效，近期及此前20日均需完整；任何行业缺失时整月池排除，避免缩小池提高表现。', '', '## 三类事前性质','','持续性：用同一冻结模型计算此前20日的残差和，除以训练残差标准差×√20；这只是标准化分数，不作独立同分布t检验。此前20日落在训练窗内，因此是已知历史特征，不是此前真实样本外预测。', '', '关系变化：最近20日重新拟合含截距模型，斜率相对冻结斜率之差，乘近期去均值的两个市场因子，取均方根再除训练残差标准差。截距变化不计入斜率漂移，以免把持续异常收益自动叫成模型破裂。20日短样本噪声大，该分数不是结构突变显著性检验。', '', '残差正日占比：最近20日冻结模型残差为正的比例。这些残差扣截距，与原A不扣截距、用累计简单收益的定义不同；不可混称同一个A。', '', '## 固定候选排序','','分别把原A百分位加稳定性（−drift）百分位、或加此前标准化残差百分位，等权相加，不调权。均取前五，下月开盘至末收盘，未扣成本。', '', '| 池 | 候选 | 月数 | 相对同行 | 相对原A增量 | 95%区间 |','|---|---|---:|---:|---:|---|']
 for q in s.itertuples():lines.append(f'| {q.scope} | {q.variant} | {q.months} | {q.excess:+.2%} | {q.delta:+.2%} | [{q.ci_low:+.2%},{q.ci_high:+.2%}] |')
 lines+=['','## 原A前五内部对照','','每月稳定性最高2只减最低2只、此前残差最高2只减最低2只、正日占比最高2只减最低2只，均比较随后收益。没有完全控制原A幅度、行业和风险暴露，A_difference留档。', '', '| 池 | 性质 | 月数 | 后续收益差 | 95%区间 |','|---|---|---:|---:|---|']
 for q in cs.itertuples():lines.append(f'| {q.scope} | {q.feature} | {q.months} | {q.difference:+.2%} | [{q.ci_low:+.2%},{q.ci_high:+.2%}] |')
 lines+=['',f'排除月池数：{len(exclusions)}。区间按6日历月循环块5000次；未作全研究路径多重校正，旧样本非新增样本外。不能由该检验断言某类资金进入或退出，不能将稳定性分数当作已识别机制。', '', '只做信息诊断，没有正式策略广度切换/双窗口/倾斜配权、费用整手现金账户，因此不报告账户年化、夏普、alpha/beta、回撤或换手。实盘不变。', '', '[固定模型明细](frozen_model_features.csv) · [逐年](yearly.csv) · [A性质相关](A_feature_summary.csv) · [候选统计](summary.csv)']
 (OUT/'高A的持续性与关系变化.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(included_month_pools=len(z)//3,excluded_month_pools=len(exclusions),frozen_before_recent_window=True,no_live_change=True),indent=2));print(s.to_string(index=False));print(cs.to_string(index=False));print(cr.groupby(['scope','feature']).A_rank_correlation.mean().to_string())

if __name__=='__main__':
 import sys
 sys.stdout.reconfigure(encoding='utf-8');main()
