"""Rolling ETF market coordinates: representation, stability and A exposures."""
from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_market_coordinates_results'

def main():
 OUT.mkdir(exist_ok=True)
 protocol=dict(train='Last252 trading rows through signal, complete cases>=200, same historical annual ETF pools; never remove individual ETFs to improve fit.',models='Covariance PCA primary; correlation PCA sensitivity using training mean and std. All N eigenvectors orthonormal in model units, topK approximate subspace K1/3/5 fixed.',test='Nextmonth entry through exit daily adjusted close-to-close returns, complete-case days only, signal-to-entry overnight included because market representation not executable return. Project future realized return on frozen basis: reconstruction, NOT return forecasting. Gaps coverage retained.',stability='Adjacent calendar signals only; common codes restriction, QR orthonormalization then mean squared canonical correlation of top3 subspaces. Individual PCs sign arbitrary; no factor labels assigned from appearance.',A='A20 and S_unique cross-sectional vectors, raw and cross-sectional centered, energy share explained by topK loading space. Correlation PCA divides scores by training daily std to align units. Representation not causal/return attribution.',limits='Reused2020-2026 history, not new OOS. Historical eligible pool10to27; common10 separate. No claim whole A-share universe, no trading change.')
 (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 src=ROOT/'research/results/research_etf_A_time_scales_results';raw=pd.read_parquet(src/'input_prices.parquet');px=raw.pivot(index='date',columns='ts_code',values='adj_close').sort_index();daily=px.pct_change(fill_method=None);meta=pd.read_csv(ROOT/'research/results/research_A_failure_states_results/monthly_diagnostics.csv',parse_dates=['signal','entry','exit']);panel=pd.read_parquet(ROOT/'research/results/research_A_time_components_results/component_panel.parquet');cats=pd.read_csv(ROOT/'research/results/review_etf_history_regimes_results/etf_year_returns.csv')
 rows=[];exposures=[];loadings=[];proxies=[];stabilities=[];audits=[];previous={};maxorth=0
 for q in meta.sort_values(['scope','signal']).itertuples():
  g=panel[panel.scope.eq(q.scope)&panel.period.eq(q.period)].set_index('code').sort_index();codes=g.index;t=daily.index.get_loc(q.signal);train0=daily.iloc[max(0,t-251):t+1][codes];train=train0.dropna();test0=daily.loc[q.entry:q.exit,codes];test=test0.dropna()
  if len(train)<200 or len(test)<5:audits.append(dict(scope=q.scope,period=q.period,status='insufficient_days',train=len(train),test=len(test)));continue
  mu=train.mean().to_numpy();xx=train.to_numpy()-mu;yy=test.to_numpy()-mu
  for model in ['covariance','correlation']:
   scale=np.ones(len(codes)) if model=='covariance' else train.std(ddof=1).to_numpy();assert (scale>0).all();x=xx/scale;y=yy/scale
   _,sing,vh=np.linalg.svd(x,full_matrices=False);v=vh.T;ev=sing**2;orth=np.max(np.abs(v.T@v-np.eye(len(codes))));maxorth=max(maxorth,orth);assert orth<1e-10
   # Orient PC1 with market correlation; remaining PCs by largest absolute loading.
   factors=x@v;market=daily.loc[train.index,'510300.SH'];size=daily.loc[train.index,'510500.SH']-market
   for j in range(len(codes)):
    sign=1 if (np.corrcoef(factors[:,j],market)[0,1]>=0 if j==0 else v[np.argmax(abs(v[:,j])),j]>=0) else -1;v[:,j]*=sign;factors[:,j]*=sign
   for j in range(min(5,len(codes))):
    proxies.append(dict(scope=q.scope,period=q.period,model=model,pc=j+1,market_corr=np.corrcoef(factors[:,j],market)[0,1],size_proxy_corr=np.corrcoef(factors[:,j],size)[0,1],variance_share=ev[j]/ev.sum()))
    for i,code in enumerate(codes):loadings.append(dict(scope=q.scope,period=q.period,year=q.signal.year,model=model,pc=j+1,code=code,category=cats[(cats.year==q.signal.year)&cats.code.eq(code)].iloc[0].category,loading=v[i,j]))
   for k in [1,3,5]:
    basis=v[:,:k];reconstructed=y@basis@basis.T;fraction=1-np.square(y-reconstructed).sum()/np.square(y).sum();assert -.000001<=fraction<=1.000001
    rows.append(dict(scope=q.scope,period=q.period,year=q.signal.year,model=model,k=k,n=len(codes),train_days=len(train),train_missing=len(train0)-len(train),test_days=len(test),test_missing=len(test0)-len(test),train_fraction=ev[:k].sum()/ev.sum(),future_fraction=fraction,random_space_expectation=k/len(codes)))
    for name in ['A20','S_unique']:
     for centering in ['raw','centered']:
      a=g[name].to_numpy();a=a-a.mean() if centering=='centered' else a;a=a/scale
      energy=np.square(a@basis).sum()/np.square(a).sum();exposures.append(dict(scope=q.scope,period=q.period,year=q.signal.year,model=model,k=k,score=name,centering=centering,energy_fraction=energy))
   key=(q.scope,model)
   if key in previous:
    oldperiod,oldcodes,oldv=previous[key]
    if pd.Period(q.period,'M').ordinal-pd.Period(oldperiod,'M').ordinal==1:
     common=codes.intersection(oldcodes);a=v[codes.get_indexer(common),:3];b=oldv[oldcodes.get_indexer(common),:3];qa=np.linalg.qr(a)[0];qb=np.linalg.qr(b)[0];sv=np.linalg.svd(qa.T@qb,compute_uv=False);stabilities.append(dict(scope=q.scope,period=q.period,model=model,common_n=len(common),subspace_similarity=np.square(sv).mean(),PC1_abs_cosine=abs(np.dot(a[:,0],b[:,0]))/(np.linalg.norm(a[:,0])*np.linalg.norm(b[:,0]))))
   previous[key]=(q.period,codes,v.copy())
  audits.append(dict(scope=q.scope,period=q.period,status='ok',train=len(train),test=len(test),train_last=str(train.index.max().date()),signal=str(q.signal.date()),test_first=str(test.index.min().date()),entry=str(q.entry.date()),train_missing=len(train0)-len(train),test_missing=len(test0)-len(test)))
 yr=[];ld=pd.DataFrame(loadings)
 for (scope,model,period),g in ld.groupby(['scope','model','period']):
  oldperiod=str(pd.Period(period,'M')-12);old=ld[ld.scope.eq(scope)&ld.model.eq(model)&ld.period.eq(oldperiod)]
  if old.empty:continue
  a=g.pivot(index='code',columns='pc',values='loading');b=old.pivot(index='code',columns='pc',values='loading');common=a.index.intersection(b.index)
  if len(common)<6:continue
  aa=a.loc[common,[1,2,3]].to_numpy();bb=b.loc[common,[1,2,3]].to_numpy();qa=np.linalg.qr(aa)[0];qb=np.linalg.qr(bb)[0];sim=np.square(np.linalg.svd(qa.T@qb,compute_uv=False)).mean();yr.append(dict(scope=scope,model=model,period=period,oldperiod=oldperiod,common_n=len(common),subspace_similarity=sim,PC1_abs_cosine=abs(aa[:,0]@bb[:,0])/(np.linalg.norm(aa[:,0])*np.linalg.norm(bb[:,0]))))
 yearly_stability=pd.DataFrame(yr);yearly_stability.to_csv(OUT/'year_apart_stability.csv',index=False);yearly_stability.groupby(['scope','model']).agg(pairs=('period','size'),common_n=('common_n','mean'),subspace_similarity=('subspace_similarity','mean'),PC1_abs_cosine=('PC1_abs_cosine','mean')).to_csv(OUT/'year_apart_summary.csv')
 z=pd.DataFrame(rows);e=pd.DataFrame(exposures);pr=pd.DataFrame(proxies);st=pd.DataFrame(stabilities)
 for name,v in [('reconstruction',z),('A_coordinates',e),('factor_proxy_correlations',pr),('loadings',pd.DataFrame(loadings)),('stability',st),('coverage_audit',pd.DataFrame(audits))]:v.to_csv(OUT/(name+'.csv'),index=False)
 summary=z.groupby(['scope','model','k']).agg(months=('period','size'),mean_pool_n=('n','mean'),train_fraction=('train_fraction','mean'),future_fraction=('future_fraction','mean'),random_expectation=('random_space_expectation','mean'),min_future=('future_fraction','min'));summary.to_csv(OUT/'reconstruction_summary.csv');es=e.groupby(['scope','model','score','centering','k']).energy_fraction.agg(['mean','median','min','max']);es.to_csv(OUT/'A_coordinate_summary.csv');ss=st.groupby(['scope','model']).agg(pairs=('period','size'),subspace_similarity=('subspace_similarity','mean'),PC1_abs_cosine=('PC1_abs_cosine','mean'));ss.to_csv(OUT/'stability_summary.csv');pr.groupby(['scope','model','pc']).agg(market_corr=('market_corr','mean'),size_proxy_abs_corr=('size_proxy_corr',lambda x:abs(x).mean()),variance_share=('variance_share','mean')).to_csv(OUT/'proxy_summary.csv');z.groupby(['scope','model','k','year']).future_fraction.mean().to_csv(OUT/'yearly_reconstruction.csv')
 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
 fig,axes=plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
 for scope in ['annual_pool','common10']:
  s=summary.loc[(scope,'covariance')];axes[0].plot(s.index,s.future_fraction,marker='o',label=scope)
  s=z[z.scope.eq(scope)&z.model.eq('covariance')&z.k.eq(3)];axes[1].plot(pd.to_datetime(s.period),s.future_fraction,label=scope)
 axes[0].set_xticks([1,3,5]);axes[0].set_xlabel('保留方向数');axes[0].set_ylabel('随后行情重构比例');axes[1].set_ylabel('前三方向随后重构比例')
 for ax in axes:ax.set_ylim(0,1);ax.legend()
 fig.suptitle('过去252日估计坐标，随后行情投影重构｜不是收益预测');fig.savefig(OUT/'market_coordinates.png',dpi=150);plt.close(fig)
 lines=['# 行业ETF的市场坐标系：第一轮','','目标是描述市场变化，而非优化收益。每个既有月末信号使用截至当日最近252交易日完整日收益（至少200日）估计PCA，再固定方向解释下一月已实现的日收益。全体原历史行业池与共同10行业分别做。只有行业ETF，不代表全部A股。',
 '', '## 数学定义','','训练收益矩阵X按列减训练均值。协方差PCA：X=UΣVᵀ，VᵀV=I；取前K列V_K，未来已实现收益Y同样减训练均值，重构Ŷ=YV_KV_Kᵀ。重构比例=1−||Y−Ŷ||²_F/||Y||²_F。训练解释比例=Σ前K奇异值²/Σ全部奇异值²。K=1/3/5固定不择优。',
 '', '相关矩阵PCA额外以训练日标准差逐列标准化，未来沿用训练尺度。它衡量标准化收益变化，不与协方差PCA原收益能量直接比较。各行业权重相同，不是ETF规模权重。',
 '', '未来坐标需要未来同期各行业实际收益，故重构比例不是可交易预测R²；只检验历史方向在随后数据中是否仍有描述能力。日收益为复权收盘对收盘，包含信号到下一期开盘的跳空，与先前开盘交易收益诊断不同。缺报价日期按整个池完整案例排除，覆盖全部留档。',
 '', '| 池 | 模型 | K | 月数 | 训练解释比例 | 随后重构比例 | 随机同维子空间期望 |','|---|---|---:|---:|---:|---:|---:|']
 for (scope,model,k),q in summary.iterrows():lines.append(f'| {scope} | {model} | {k} | {int(q.months)} | {q.train_fraction:.1%} | {q.future_fraction:.1%} | {q.random_expectation:.1%} |')
 lines+=['','## 方向稳定性','','相邻自然月才比较，缺12月信号不跨过；取共同ETF代码，对限制后的前三方向QR正交化，计算子空间典型相关的平方均值。接近1说明子空间接近；基向量可旋转，单一PC符号任意。PC1单独取绝对余弦。', '', '| 池 | 模型 | 配对 | 前三空间相似度 | PC1相似度 |','|---|---|---:|---:|---:|']
 for (scope,model),q in ss.iterrows():lines.append(f'| {scope} | {model} | {int(q.pairs)} | {q.subspace_similarity:.3f} | {q.PC1_abs_cosine:.3f} |')
 lines+=['', '## A在坐标系中的位置','','把信号日A20或近期独立分量视为行业截面向量a，计算||V_Kᵀa||²/||a||²。另报告先减截面均值的版本，避免把整体分数水平与行业排序混为一谈。相关PCA中a也除训练日标准差。该比例只描述几何重叠，不是策略收益中多少由风险因子贡献。近期分量此前仅与中期分数正交，不保证与收益协方差方向正交。',
 '', 'PC因子与沪深300及500−300相关性保存在proxy_summary.csv；相关性不是纯风格身份。尤其后者混合行业、估值等暴露。PC1按与市场正相关定向，其余按最大绝对载荷为正，不能凭符号将跨月PC2当成固定风格。',
 '', '样本为此前研究用过的2020—2026月度窗口，训练/随后时间分离不等于全研究独立样本外。ETF行业池随年份扩容，共同10行业也有代表变动；全部结果为描述性，尚未包含统计区间和随机化显著性检验。真实经济机制需额外可解释代理及股票层验证。无交易、无账户绩效，正式策略不改。',
 '', '[图表](market_coordinates.png) · [A几何位置](A_coordinate_summary.csv) · [代理相关](proxy_summary.csv) · [载荷明细](loadings.csv) · [逐年重构](yearly_reconstruction.csv) · [完整覆盖](coverage_audit.csv)']
 lines+=['','相邻月252日训练窗约九成重叠，不能凭高相似度证明跨行情稳定。[间隔一年汇总](year_apart_summary.csv)和[明细](year_apart_stability.csv)以同自然月相隔一年、共同代码≥6只比较；年度代表更替与限制后QR仍有影响。']
 (OUT/'行业ETF市场坐标系.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(fits=len(audits),successful=int(sum(x['status']=='ok' for x in audits)),max_orthogonality_error=float(maxorth),past_training_only=True,no_future_fit=True,live_changed=False),indent=2));print(summary.to_string());print(ss.to_string());print(es.loc[(slice(None),'covariance',slice(None),'centered',slice(None)),:].to_string());print(pd.read_csv(OUT/'proxy_summary.csv').query('model=="covariance"').to_string(index=False))

if __name__=='__main__':
 import sys
 sys.stdout.reconfigure(encoding='utf-8');main()
