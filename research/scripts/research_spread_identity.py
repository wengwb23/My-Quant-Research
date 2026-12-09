"""What500-300 measures and how its correction changes ETF rankings."""
from pathlib import Path
import json
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_spread_identity_results'

def main():
 OUT.mkdir(exist_ok=True)
 (OUT/'protocol.json').write_text(json.dumps(dict(spread='Daily simple500ETF minus300ETF return, not pureSize. Original interval uses cumulative500 minus cumulative300, not compound dailyspread.',proxies='Existing sampled stock industry-neutral large-minus-small, high-minus-low momentum, turnover, earningsyield. Not Barra/full market. Regress prior252 with intercept, >=200 valid rows; original β unchanged.',ranking='A20 versus market_only, same75monthlypairs. Percentile ranks high=strong; rankgain=rank(A)-rank(market_only). Trace sectors and top5 replacements.',limits='No causal identification, no OOS or live change. Full sample paired6month calendar blocks5000; exploratory no multiplicity correction.'),indent=2))
 src=ROOT/'research/results/research_etf_A_time_scales_results';raw=pd.read_parquet(src/'input_prices.parquet');px=raw.pivot(index='date',columns='ts_code',values='adj_close').sort_index();ret=px.pct_change(fill_method=None);styles=pd.read_parquet(ROOT/'research/results/research_etf_stock_style_proxy_results_coverage_0.8/factor_returns.parquet');f=pd.DataFrame({'market':ret['510300.SH'],'spread':ret['510500.SH']-ret['510300.SH']}).join(styles);cols=['market','Size','Momentum','Liquidity','EarningsYield'];panel=pd.read_parquet(ROOT/'research/results/research_A_time_components_results/component_panel.parquet');components=pd.read_parquet(ROOT/'research/results/research_A_adjustment_mechanism_results/score_components.parquet');cats=pd.read_csv(ROOT/'research/results/review_etf_history_regimes_results/etf_year_returns.csv');beta=pd.read_parquet(src/'beta_audit.parquet').set_index(['signal','code']);meta=pd.read_csv(ROOT/'research/results/research_A_failure_states_results/monthly_diagnostics.csv',parse_dates=['signal','entry','exit'])
 regress=[];fits=[];test=[]
 def estimate(z,columns):
  x=np.column_stack([np.ones(len(z)),z[columns]]);b=np.linalg.lstsq(x,z.spread,rcond=None)[0];err=z.spread-x@b;r2=1-np.square(err).sum()/np.square(z.spread-z.spread.mean()).sum();return b,r2
 for q in meta[meta.scope.eq('annual_pool')].itertuples():
  t=px.index.get_loc(q.signal);z=f.iloc[max(0,t-251):t+1].dropna()
  if len(z)<200:continue
  b,r2=estimate(z,cols);_,base=estimate(z,['market']);fits.append(dict(period=q.period,year=int(q.period[:4]),n=len(z),full_r2=r2,market_only_r2=base,styles_added_r2=r2-base,first=str(z.index.min().date()),last=str(z.index.max().date()),signal=str(q.signal.date())))
  for j,name in enumerate(cols):
   _,without=estimate(z,[c for c in cols if c!=name]);regress.append(dict(period=q.period,year=int(q.period[:4]),proxy=name,correlation=z.spread.corr(z[name]),coefficient=b[j+1],increment_r2=r2-without))
  future=f.loc[q.entry:q.exit];valid=future.dropna();expected=len(future)
  if len(valid)!=expected:continue
  predicted=np.column_stack([np.ones(len(valid)),valid[cols]])@b;err=valid.spread-predicted;benchmark=valid.spread-z.spread.mean();ratio=1-np.square(err).sum()/np.square(benchmark).sum();test.append(dict(period=q.period,n=len(valid),replication_r2=ratio))
 reg=pd.DataFrame(regress);fit=pd.DataFrame(fits);pd.DataFrame(test).to_csv(OUT/'nextmonth_replication.csv',index=False);fit.to_csv(OUT/'spread_regression_windows.csv',index=False);reg.to_csv(OUT/'spread_proxy_details.csv',index=False);rs=reg.groupby('proxy').agg(months=('period','size'),mean_corr=('correlation','mean'),mean_beta=('coefficient','mean'),increment_r2=('increment_r2','mean'),positive_corr_months=('correlation',lambda x:(x>0).mean()));rs.to_csv(OUT/'spread_proxy_summary.csv');reg.groupby(['proxy','year']).agg(correlation=('correlation','mean'),increment_r2=('increment_r2','mean')).to_csv(OUT/'spread_proxy_yearly.csv')
 ranks=[];swaps=[];checks=[]
 for (scope,period),g in components.groupby(['scope','period']):
  g=g.set_index('code').sort_index();m=meta[meta.scope.eq(scope)&meta.period.eq(period)].iloc[0];b=beta.loc[m.signal].loc[g.index];before=g.raw20+g.market_correction;after=g.A20;gain=after.rank(pct=True)-before.rank(pct=True);selected0=before.sort_values(ascending=False,kind='stable').head(5).index;selected1=after.sort_values(ascending=False,kind='stable').head(5).index;added=selected1.difference(selected0);removed=selected0.difference(selected1);future=panel[panel.scope.eq(scope)&panel.period.eq(period)].set_index('code').future
  delta=(future[added].sum()-future[removed].sum())/5;assert np.isclose(delta,future[selected1].mean()-future[selected0].mean());swaps.append(dict(scope=scope,period=period,year=int(period[:4]),spread20=g.spread20.iloc[0],spread_up=bool(g.spread20.iloc[0]>0),replacements=len(added),delta=delta,added=','.join(added),removed=','.join(removed)))
  for code in g.index:
   cat=cats[cats.year.eq(int(period[:4]))&cats.code.eq(code)].iloc[0].category;ranks.append(dict(scope=scope,period=period,year=int(period[:4]),code=code,category=cat,spread20=g.spread20.iloc[0],spread_up=bool(g.spread20.iloc[0]>0),beta_spread=b.loc[code,'beta_s'],correction=g.loc[code,'spread_correction'],rank_gain=gain[code],added=code in added,removed=code in removed))
  checks.append(np.max(abs(g.spread_correction+b.beta_s*g.spread20.iloc[0])))
 rank=pd.DataFrame(ranks);sw=pd.DataFrame(swaps);rank.to_csv(OUT/'rank_movements.csv',index=False);sw.to_csv(OUT/'top5_changes.csv',index=False);rank.groupby(['scope','category','spread_up']).agg(months=('period','size'),rank_gain=('rank_gain','mean'),beta_spread=('beta_spread','mean'),added=('added','sum'),removed=('removed','sum')).to_csv(OUT/'sector_ranking_summary.csv')
 # Cross-sectional beta-pattern mapping, not assume pureSize.
 style=pd.read_csv(ROOT/'research/results/research_A_economic_identity_results/A_style_exposures.csv');mapping=[]
 for (scope,period),g in rank.groupby(['scope','period']):
  e=g.merge(style[style.scope.eq(scope)&style.period.eq(period)],on='code',suffixes=('','_new'))
  for name in ['beta_Size','beta_Momentum','beta_Liquidity','beta_EarningsYield','vol20']:
   mapping.append(dict(scope=scope,period=period,feature=name,rho=e.beta_spread.corr(e[name],method='spearman')))
 mapping=pd.DataFrame(mapping);mapping.to_csv(OUT/'beta_mapping_monthly.csv',index=False)
 cal=pd.period_range('2020-01','2026-11',freq='M').astype(str);n=len(cal);rng=np.random.default_rng(202611183);ids=((rng.integers(n,size=(5000,14))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n];summaries=[]
 def ci(g,col):
  a=g.set_index('period')[col].reindex(cal).to_numpy();den=np.isfinite(a)[ids].sum(1);vals=np.nan_to_num(a)[ids].sum(1)/np.maximum(den,1);return np.quantile(vals[den>0],[.025,.975])
 for (scope,name),g in mapping.groupby(['scope','feature']):
  lo,hi=ci(g,'rho');summaries.append(dict(scope=scope,feature=name,mean=g.rho.mean(),ci_low=lo,ci_high=hi))
 ms=pd.DataFrame(summaries);ms.to_csv(OUT/'beta_mapping_summary.csv',index=False);ss=[]
 for scope,g in sw.groupby('scope'):
  for state,v in [('all',g),('spread_up',g[g.spread_up]),('spread_nonup',g[~g.spread_up])]:
   lo,hi=ci(v,'delta');ss.append(dict(scope=scope,state=state,months=len(v),delta=v.delta.mean(),ci_low=lo,ci_high=hi,replacements=v.replacements.mean()))
 ss=pd.DataFrame(ss);ss.to_csv(OUT/'second_adjustment_summary.csv',index=False)
 lines=['# 500−300究竟是什么？','','对既有自建代理做解释，并追踪原A第二项的排名影响。无实盘修改。', '', '## 数据边界','','风格代理来自历史有限股票样本行业内高减低：Size为大减小；Momentum为中期高动量减低；Liquidity为高换手减低；EarningsYield为高盈利收益率减低。不是纯Barra，样本、分类、缺失均可影响结论，不能推广为全A股定论。', '', '每个信号用过去252行有效日收益（至少200）回归日差价收益y=r500−r300，解释变量为300和四风格、含截距。相关不是因果，新增R²是样本内解释，不是经济归因。', '', '| 代理 | 日收益平均相关 | 平均删一R²损失 |','|---|---:|---:|']
 for name,q in rs.iterrows():lines.append(f'| {name} | {q.mean_corr:+.3f} | {q.increment_r2:.1%} |')
 lines+=['',f'平均市场单项R²={fit.market_only_r2.mean():.1%}；加入四风格后={fit.full_r2.mean():.1%}。随后月份使用当期真实代理收益、冻结过去系数进行复制，非事前收益预测；有效{len(test)}月，平均复制R²={pd.DataFrame(test).replication_r2.mean():.1%}。', '', '## βs对应什么暴露','','原βs与新六代理回归的各风格暴露做当月截面排名相关。注意原βs不是“新beta_spread”，比较的是原双代理模型的系数。', '', '| 池 | 暴露 | 平均相关 | 95%区间 |','|---|---|---:|---|']
 for q in ms.itertuples():lines.append(f'| {q.scope} | {q.feature} | {q.mean:+.3f} | [{q.ci_low:+.3f},{q.ci_high:+.3f}] |')
 lines+=['','## 第二调整项实际影响','','比较A20与只扣市场项：−βs_i(R500−R300)。价差为正时，相对惩罚更高βs；价差为负时相反。不是固定偏好大盘或小盘。rank_movements.csv逐行业记录排名升降和进出前五；beta本身也随时间变，不能把平均行业β当恒定属性。', '', '| 池 | 状态 | 月数 | 增量 | 95%区间 | 平均替换只数 |','|---|---|---:|---:|---|---:|']
 for q in ss.itertuples():lines.append(f'| {q.scope} | {q.state} | {q.months} | {q.delta:+.2%} | [{q.ci_low:+.2%},{q.ci_high:+.2%}] | {q.replacements:.2f} |')
 lines+=['','原A区间价差是两个累计收益之差，不是日价差复利，也不把日风格复制式硬称为区间恒等式。收益增量为模块算法消融，非风险溢价或因果归因。区间6日历月循环块5000次、未作全研究路径校正，旧样本非新增样本外。无完整账户或交易成本，不报告账户指标。', '', '[年度代理关系](spread_proxy_yearly.csv) · [行业排名变化](sector_ranking_summary.csv) · [逐月进出](top5_changes.csv) · [系数映射](beta_mapping_summary.csv)']
 (OUT/'第二代理的经济含义.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(regression_windows=len(fit),max_score_correction_error=float(max(checks)),swap_accounting_verified=True,past_fit_only=True,no_live_change=True),indent=2));print(rs.to_string());print('FIT',fit[['market_only_r2','full_r2']].mean().to_dict());print(ms.to_string(index=False));print(ss.to_string(index=False));print(rank[rank.scope.eq('annual_pool')].groupby(['category','spread_up']).rank_gain.mean().unstack().round(3).to_string())

if __name__=='__main__':
 import sys
 sys.stdout.reconfigure(encoding='utf-8');main()
