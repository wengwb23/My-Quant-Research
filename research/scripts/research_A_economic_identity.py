"""Economic interpretation of PCA directions and A with explicitly limited proxies."""
from pathlib import Path
import json
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_A_economic_identity_results'

def main():
 OUT.mkdir(exist_ok=True)
 protocol=dict(proxies='Local historical stock industry-neutral high-minus-low Size, Momentum, Liquidity, EarningsYield. Small sampled stock universe, not Barra, not full-market pure factors. Coverage ends2026-09-30. Examine signs and persistence, not label by max correlation.',PCA='Frozen signal-date covariance PCA PC1/2/3. Daily factor returns regressed on market/spread and four styles with intercept within prior252 only. Incremental R2 descriptive in-sample, not forecast.',A='Estimate ETF all-proxy betas last252>=200 and last60>=50, averaged; compare A20 ranks with beta ranks and raw20/vol20. Exact identity separates changes in market/spread slopes, style adjustment, remaining A; no causal attribution.',limits='Reused history; no executable net return, no live change. Annual pool plus common10. Calendar-block5000 CIs, unadjusted multiple testing.')
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
 src=ROOT/'research/results/research_etf_A_time_scales_results';q=pd.read_parquet(src/'input_prices.parquet');px=q.pivot(index='date',columns='ts_code',values='adj_close').sort_index();ret=px.pct_change(fill_method=None);load=pd.read_csv(ROOT/'research/results/research_market_coordinates_results/loadings.csv');panel=pd.read_parquet(ROOT/'research/results/research_A_time_components_results/component_panel.parquet');betaold=pd.read_parquet(src/'beta_audit.parquet').set_index(['signal','code']);styles=pd.read_parquet(ROOT/'research/results/research_etf_stock_style_proxy_results_coverage_0.8/factor_returns.parquet');factor=pd.DataFrame({'market':ret['510300.SH'],'spread':ret['510500.SH']-ret['510300.SH']}).join(styles);names=['market','spread','Size','Momentum','Liquidity','EarningsYield'];pcreg=[];exposures=[];corr=[];contrasts=[];excluded=[]
 def fit(x,y):return np.linalg.lstsq(np.column_stack([np.ones(len(x)),x]),y,rcond=None)[0]
 def r2(x,y):
  c=fit(x,y);e=y-np.column_stack([np.ones(len(x)),x])@c;return 1-e@e/np.square(y-y.mean()).sum()
 for (scope,period),g in panel.groupby(['scope','period']):
  g=g.set_index('code').sort_index();codes=g.index;signal=g.signal.iloc[0];t=px.index.get_loc(signal);dates=px.index[max(0,t-251):t+1];daily=ret.loc[dates,codes];complete=daily.dropna();v=load[load.scope.eq(scope)&load.period.eq(period)&load.model.eq('covariance')].pivot(index='code',columns='pc',values='loading').loc[codes,[1,2,3]]
  pcs=(complete-complete.mean())@v
  f=factor.reindex(complete.index);valid=f.notna().all(axis=1)
  if valid.sum()<200:excluded.append(dict(scope=scope,period=period,reason='factor_training_under200'));continue
  f=f[valid];p=pcs.loc[f.index]
  for j in [1,2,3]:
   y=p[j].to_numpy();base=r2(f[['market','spread']].to_numpy(),y);full=r2(f[names].to_numpy(),y)
   for name in names:
    without=r2(f[[n for n in names if n!=name]].to_numpy(),y);pcreg.append(dict(scope=scope,period=period,year=int(period[:4]),pc=j,proxy=name,n=len(f),correlation=p[j].corr(f[name]),abs_correlation=abs(p[j].corr(f[name])),base_r2=base,full_r2=full,increment_r2=full-without,styles_added_r2=full-base))
   order=v[j].sort_values();contrasts.append(dict(scope=scope,period=period,pc=j,positive_codes=','.join(order.tail(3).index),negative_codes=','.join(order.head(3).index)))
  monthrows=[];block=factor.iloc[t-19:t+1];cum=px.iloc[t]/px.iloc[t-20]-1
  if block[names].isna().any().any():excluded.append(dict(scope=scope,period=period,reason='factor_recent20_missing'));continue
  ff=block[names].sum();ff['market']=cum['510300.SH'];ff['spread']=cum['510500.SH']-cum['510300.SH']
  for code in codes:
   data=factor.loc[dates,names].assign(y=ret.loc[dates,code]).dropna();short=data[data.index>=px.index[max(0,t-59)]]
   if len(data)<200 or len(short)<50:continue
   b=(fit(data[names].to_numpy(),data.y.to_numpy())[1:]+fit(short[names].to_numpy(),short.y.to_numpy())[1:])/2;b=pd.Series(b,index=names);old=betaold.loc[(signal,code)];a=g.loc[code,'A20'];style=float(b[['Size','Momentum','Liquidity','EarningsYield']]@ff[['Size','Momentum','Liquidity','EarningsYield']]);refit=float((b.market-old.beta_m)*ff.market+(b.spread-old.beta_s)*ff.spread);remaining=float(cum[code]-b@ff);assert np.isclose(a,style+refit+remaining)
   row=dict(scope=scope,period=period,year=int(period[:4]),code=code,A=a,raw20=cum[code],vol20=ret[code].iloc[t-19:t+1].std(),style_adjustment=style,market_refit_adjustment=refit,A_remaining=remaining,**{'beta_'+n:b[n] for n in names});monthrows.append(row)
  e=pd.DataFrame(monthrows);exposures.extend(monthrows)
  if len(e)>=8:
   for name in ['raw20','vol20','beta_market','beta_spread','beta_Size','beta_Momentum','beta_Liquidity','beta_EarningsYield','style_adjustment','market_refit_adjustment','A_remaining']:corr.append(dict(scope=scope,period=period,year=int(period[:4]),feature=name,n=len(e),rho=e.A.corr(e[name],method='spearman')))
 for name,data in [('PC_proxy_regressions',pcreg),('A_style_exposures',exposures),('A_style_correlations',corr),('PC_extreme_loadings',contrasts),('exclusions',excluded)]:pd.DataFrame(data).to_csv(OUT/(name+'.csv'),index=False)
 c=pd.DataFrame(corr);pr=pd.DataFrame(pcreg);calendar=pd.period_range('2020-01','2026-11',freq='M').astype(str);n=len(calendar);rng=np.random.default_rng(202611181);ids=((rng.integers(n,size=(5000,14))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n];summaries=[]
 for (scope,feature),g in c.groupby(['scope','feature']):
  a=g.set_index('period').rho.reindex(calendar).to_numpy();den=np.isfinite(a)[ids].sum(1);bs=np.nan_to_num(a)[ids].sum(1)/np.maximum(den,1);lo,hi=np.quantile(bs[den>0],[.025,.975]);summaries.append(dict(scope=scope,feature=feature,months=len(g),mean=g.rho.mean(),ci_low=lo,ci_high=hi,positive_month_fraction=g.rho.gt(0).mean()))
 s=pd.DataFrame(summaries);s.to_csv(OUT/'A_identity_summary.csv',index=False);c.groupby(['scope','feature','year']).rho.agg(['size','mean']).to_csv(OUT/'A_identity_yearly.csv');ps=pr.groupby(['scope','pc','proxy']).agg(n=('period','size'),mean_abs_corr=('abs_correlation','mean'),increment_r2=('increment_r2','mean'),base_r2=('base_r2','mean'),full_r2=('full_r2','mean'),styles_added_r2=('styles_added_r2','mean'));ps.to_csv(OUT/'PC_identity_summary.csv')
 inc=[];ee=pd.DataFrame(exposures).merge(panel[['scope','period','code','future']],on=['scope','period','code'],validate='one_to_one')
 for (scope,period),g in ee.groupby(['scope','period']):
  for cols in [['raw20'],['raw20','vol20']]:
   rank=g[['A','future']+cols].rank(pct=True);x=np.column_stack([np.ones(len(g)),rank[cols]]);a=rank.A-x@np.linalg.lstsq(x,rank.A,rcond=None)[0];y=rank.future-x@np.linalg.lstsq(x,rank.future,rcond=None)[0];rho=np.corrcoef(a,y)[0,1] if min(np.std(a),np.std(y))>1e-12 else np.nan;inc.append(dict(scope=scope,period=period,controls='+'.join(cols),partial_IC=rho))
 inc=pd.DataFrame(inc);inc.to_csv(OUT/'A_incremental_partial_IC.csv',index=False);ins=[]
 for (scope,controls),g in inc.groupby(['scope','controls']):
  a=g.set_index('period').partial_IC.reindex(calendar).to_numpy();den=np.isfinite(a)[ids].sum(1);bs=np.nan_to_num(a)[ids].sum(1)/np.maximum(den,1);lo,hi=np.quantile(bs[den>0],[.025,.975]);ins.append(dict(scope=scope,controls=controls,months=int(g.partial_IC.notna().sum()),mean=g.partial_IC.mean(),ci_low=lo,ci_high=hi))
 pd.DataFrame(ins).to_csv(OUT/'A_incremental_summary.csv',index=False)
 lines=['# A的经济身份：风格代理与共同方向','','将信号日已知的原A20与自建股票风格暴露对照，并解释过去252日PCA前三方向。未改变实盘规则。', '', '## 代理的来源和限制','','四个风格来自本地既有历史股票样本：行业内高减低的市值、排除最近20日的中期动量、过去20日换手、盈利收益率；行业等权聚合，月末特征确定后观察次月收益，至少80%覆盖。不是Barra，不是全市场因子；股票样本选择、行业映射和覆盖均可能造成误差。因子数据止于2026-09-30，全部使用信号日前数据。', '', 'PCA前三因子日收益分别回归于300、500−300以及四个风格，含截距；新增R²仅表示样本内解释增加，不能据此认定因果或预测能力。PC2/PC3会旋转，符号任意，使用相关绝对值及删一代理R²变化，不能直接贴固定风格名。', '', '## A的截面相关','','ETF对六个代理的β沿用原252/60日均值估计方法，每个窗口至少200/50条有效。每月计算原A排名与各暴露排名的Spearman相关，再按月平均，6日历月块5000次。', '', '| 池 | 特征 | 月数 | 平均排名相关 | 95%区间 |','|---|---|---:|---:|---|']
 for q in s.itertuples():lines.append(f'| {q.scope} | {q.feature} | {q.months} | {q.mean:+.3f} | [{q.ci_low:+.3f},{q.ci_high:+.3f}] |')
 lines+=['','## 可核对的恒等式','','A原=风格调整项+市场系数重估项+A剩余。风格调整项=Σ四风格β×过去20日风格日收益和；市场重估项=(β新_m−β旧_m)R300+(β新_s−β旧_s)(R500−R300)；A剩余=实际累计收益−新六因子调整项。因为风格因子为零投资日组合，使用日收益和，非伪造可复利价格。这个定义保证逐项相加精确还原A；它是模型分解，不是独立经济贡献。新旧回归相关，新增风格也会改变市场β，不能将总变化全部叫风格剥离。', '', 'A_remaining与A相关并不能证明预测有效，恒等式也不能证明收益来源；原A回归中的截距未额外从分数扣除。线性模型无法区分信息、风险补偿、情绪、模型错误。相关高只能指向候选解释，相关低可能来自代理误差。', '', '旧历史探索、多代理未经全研究路径多重校正，非独立样本外；无完整账户或成本，不报告账户指标，实盘不变。', '', '[PCA方向代理解释](PC_identity_summary.csv) · [逐年相关](A_identity_yearly.csv) · [ETF风格暴露](A_style_exposures.csv) · [载荷两端](PC_extreme_loadings.csv)']
 lines+=['','## 控制原始涨幅后的信息','','每月先对A与未来收益各自取排名，分别剔除原始20日涨幅排名（另加20日波动率排名）的线性投影，再计算两残差相关。残差标准差≤1e−12时视为不可识别，不强行填零。它是偏排名相关诊断，不代表交易回报。','',pd.DataFrame(ins).to_string(index=False),'','[增量信息完整表](A_incremental_summary.csv)']
 (OUT/'A的经济身份初检.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(A_identity_rows=len(exposures),exact_A_reconstruction=True,all_factor_fit_before_signal=True,no_Barra_claim=True,no_live_change=True),indent=2));print(s.to_string(index=False));print(ps.to_string())

if __name__=='__main__':
 import sys
 sys.stdout.reconfigure(encoding='utf-8');main()
