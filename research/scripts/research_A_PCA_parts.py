"""A20 split by signal-date PCA space: information diagnostics, not attribution."""
from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_A_PCA_parts_results'

def main():
 OUT.mkdir(exist_ok=True)
 (OUT/'protocol.json').write_text(json.dumps(dict(A='Fixed original A20, both centered primary and raw sensitivity. Not full breadth strategy.',PCA='Prior252complete tradingday covariance/correlation PCA saved from previous run. K1/3/5 all reported; no optimalK.',projection='z=(A-mean(A))/scale or A/scale; parallel=VKVKt z; residual=z-parallel; transform both back by scale. Parts sum to centered/raw A exactly, but top5 returns not additive.',outcome='Same75monthlypairs2020-2026; nextopen to monthclose ETF returns, equalweight top5 minus samepool. Same-observation IC and gross return contrasts; no cash account/live changes.',inference='5000 circular6calendarmonth blocks, exploratory unadjusted multiple tests, no new OOS.'),indent=2))
 panel=pd.read_parquet(ROOT/'research/results/research_A_time_components_results/component_panel.parquet');loads=pd.read_csv(ROOT/'research/results/research_market_coordinates_results/loadings.csv');raw=pd.read_parquet(ROOT/'research/results/research_etf_A_time_scales_results/input_prices.parquet');px=raw.pivot(index='date',columns='ts_code',values='adj_close').sort_index();daily=px.pct_change(fill_method=None);meta=pd.read_csv(ROOT/'research/results/research_A_failure_states_results/monthly_diagnostics.csv');rows=[];audit=[];parts=[];slopes=[]
 for (scope,period),g in panel.groupby(['scope','period']):
  g=g.set_index('code').sort_index();a=g.A20.to_numpy();f=g.future.to_numpy();codes=g.index;signal=g.signal.iloc[0];t=px.index.get_loc(signal);train=daily.iloc[max(0,t-251):t+1][codes].dropna();assert len(train)>=200;breadth=meta[meta.scope.eq(scope)&meta.period.eq(period)].iloc[0].breadth
  def outcome(x):
   top=np.argsort(-x,kind='stable')[:5];return f[top].mean()-f.mean(),pd.Series(x).corr(pd.Series(f),method='spearman'),','.join(codes[top])
  base,baseic,_=outcome(a)
  for model in ['covariance','correlation']:
   v=loads[loads.scope.eq(scope)&loads.period.eq(period)&loads.model.eq(model)].pivot(index='code',columns='pc',values='loading').loc[codes].to_numpy();assert np.allclose(v.T@v,np.eye(5),atol=1e-10);scale=np.ones(len(codes)) if model=='covariance' else train.std(ddof=1).to_numpy()
   for centering in ['centered','raw']:
    original=a-a.mean() if centering=='centered' else a;z=original/scale
    for k in [1,3,5]:
     parallel=(v[:,:k]@(v[:,:k].T@z))*scale;residual=original-parallel;assert np.allclose(parallel+residual,original,atol=1e-12);orth=float(abs((parallel/scale)@(residual/scale)));assert orth<1e-10
     audit.append(dict(scope=scope,period=period,model=model,centering=centering,k=k,orthogonality=orth,parallel_energy=np.square(parallel/scale).sum()/np.square(z).sum()))
     for part,x in [('original',original),('parallel',parallel),('residual',residual)]:
      value,ic,chosen=outcome(x);rows.append(dict(scope=scope,period=period,year=int(period[:4]),breadth=breadth,model=model,centering=centering,k=k,part=part,excess=value,delta=value-base,ic=ic,delta_ic=ic-baseic,selected=chosen))
     if centering=='centered':
      # Paired rank regression, each month one coefficient observation.
      rp=pd.Series(parallel).rank(pct=True).to_numpy();rr=pd.Series(residual).rank(pct=True).to_numpy();fy=pd.Series(f).rank(pct=True).to_numpy();x=np.column_stack([np.ones(len(g)),rp,rr]);coef=np.linalg.lstsq(x,fy,rcond=None)[0]
      slopes.append(dict(scope=scope,period=period,model=model,k=k,parallel_slope=coef[1],residual_slope=coef[2]))
      if model=='covariance' and k==3:
       for i,c in enumerate(codes):parts.append(dict(scope=scope,period=period,code=c,A20=a[i],A_centered=original[i],parallel=parallel[i],residual=residual[i],future=f[i]))
 z=pd.DataFrame(rows);z.to_csv(OUT/'paired_results.csv',index=False);pd.DataFrame(audit).to_csv(OUT/'geometry_audit.csv',index=False);pd.DataFrame(parts).to_parquet(OUT/'K3_component_panel.parquet',index=False);sl=pd.DataFrame(slopes);sl.to_csv(OUT/'monthly_rank_regressions.csv',index=False)
 calendar=pd.period_range('2020-01','2026-11',freq='M').astype(str);n=len(calendar);rng=np.random.default_rng(202611180);ids=((rng.integers(n,size=(5000,14))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def ci(g,col):
  a=g.groupby('period')[col].agg(['sum','count']).reindex(calendar,fill_value=0);den=a['count'].to_numpy()[ids].sum(1);vals=a['sum'].to_numpy()[ids].sum(1)/np.maximum(den,1);return np.quantile(vals[den>0],[.025,.975])
 summaries=[]
 for keys,g in z.groupby(['scope','model','centering','k','part']):
  for metric in ['excess','delta','ic','delta_ic']:
   lo,hi=ci(g,metric);summaries.append(dict(scope=keys[0],model=keys[1],centering=keys[2],k=keys[3],part=keys[4],metric=metric,n=len(g),mean=g[metric].mean(),ci_low=lo,ci_high=hi))
 summary=pd.DataFrame(summaries);summary.to_csv(OUT/'summary.csv',index=False);z.groupby(['scope','model','centering','k','part','year']).agg(n=('ic','size'),ic=('ic','mean'),excess=('excess','mean'),delta=('delta','mean')).to_csv(OUT/'yearly.csv')
 sr=[]
 for keys,g in sl.groupby(['scope','model','k']):
  for metric in ['parallel_slope','residual_slope']:
   lo,hi=ci(g,metric);sr.append(dict(scope=keys[0],model=keys[1],k=keys[2],metric=metric,mean=g[metric].mean(),ci_low=lo,ci_high=hi))
 pd.DataFrame(sr).to_csv(OUT/'rank_regression_summary.csv',index=False)
 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
 fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
 for ax,scope in zip(axes,['annual_pool','common10']):
  for j,part in enumerate(['parallel','residual']):
   v=summary[summary.scope.eq(scope)&summary.model.eq('covariance')&summary.centering.eq('centered')&summary.part.eq(part)&summary.metric.eq('ic')].set_index('k').reindex([1,3,5]);ax.errorbar(np.arange(3)+j*.1,v['mean'],yerr=[v['mean']-v.ci_low,v.ci_high-v['mean']],fmt='o',capsize=3,label=part)
  ax.set_xticks(np.arange(3),['K=1','K=3','K=5']);ax.axhline(0,color='grey');ax.set_title(scope);ax.set_ylabel('下一月平均排名相关');ax.legend()
 fig.suptitle('A的共同方向部分与其余部分｜非收益贡献分解');fig.savefig(OUT/'A_PCA_parts.png',dpi=150);plt.close(fig)
 lines=['# A的本质：共同方向与其余信息','','固定原A20，沿用2020—2026年75个月度配对、历史行业ETF池和原β。前轮PCA载荷只用信号日之前252日完整收益（含信号日），本轮不根据未来选择方向或K。', '', '## 分解','','主检验先把A减去截面均值。协方差PCA用z=A−mean(A)；相关PCA用z=(A−mean(A))/训练日波动率。z_parallel=V_KV_Kᵀz；z_residual=z−z_parallel，再乘回各自波动率得到原单位分量。另报告不去均值版本。投影后各部分可能出现截面均值，但两者和仍精确还原原中心化A。', '', 'K=1/3/5分别固定测试。两个分量在PCA单位下正交，不代表时间序列独立、经济机制独立或可直接对冲。分量几何能量和可相加，但排序收益、IC不能相加，因此不是原策略收益贡献分解。', '', '## 中心化、协方差PCA主结果','','| 池 | K | 分量 | 平均IC | IC95%区间 | 下月相对同行 | 相对原A增量 |','|---|---:|---|---:|---|---:|---:|']
 s=summary[summary.model.eq('covariance')&summary.centering.eq('centered')]
 for (scope,k,part),g in s.groupby(['scope','k','part']):
  ic=g[g.metric.eq('ic')].iloc[0];e=g[g.metric.eq('excess')].iloc[0];delta=g[g.metric.eq('delta')].iloc[0];lines.append(f'| {scope} | {k} | {part} | {ic["mean"]:+.3f} | [{ic.ci_low:+.3f},{ic.ci_high:+.3f}] | {e["mean"]:+.2%} | {delta["mean"]:+.2%} |')
 lines+=['', '相关矩阵PCA和不中心化结果全部保留在summary.csv。两分量排名同时解释未来行业收益排名的月度横截面回归另存rank_regression_summary.csv；每月一个系数观察，不能以行业×月份伪增样本，且该控制仍不是因果识别。', '', '## 边界','','仅研究既有行业ETF池，并非所有A股。PCA只按方差取方向，其他部分可能包括较低方差的共同风格、行业信息、噪声和原模型误差，不得将residual直接称为纯alpha。parallel也不能直接叫市场beta或纯大小盘。经济命名仍需要载荷和独立代理验证。', '', '置信区间按6日历月循环块5000次，未经全研究路径多重校正；重复旧样本非独立样本外。未包含正式策略广度门槛、双窗口、倾斜配权、成本、整手及现金账户，不报告账户绩效指标，实盘不变。', '', '[图表](A_PCA_parts.png) · [全部统计与区间](summary.csv) · [逐年结果](yearly.csv) · [分量明细](K3_component_panel.parquet) · [几何审计](geometry_audit.csv)']
 (OUT/'A的PCA分解检验.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(month_pools=150,geometry_checks=len(audit),max_orthogonality=float(pd.DataFrame(audit).orthogonality.max()),exact_reconstruction=True,no_future_PCA_fit=True,no_live_change=True),indent=2));print(s[s.metric.isin(['ic','delta'])].to_string(index=False));print(pd.DataFrame(sr).to_string(index=False))

if __name__=='__main__':
 import sys
 sys.stdout.reconfigure(encoding='utf-8');main()
