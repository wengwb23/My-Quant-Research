"""Second-factor family report with common-date control and simultaneous intervals."""

# Shared project locations and imports, independent of the script folder.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_root = getattr(_layout_sys.modules.get('project_paths'), 'ROOT', None)
if _layout_root is None:
    _layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '_generated.py')).resolve()
    _layout_root = next(p for p in _layout_file.parents if (p / 'project_paths.py').is_file())
if str(_layout_root) not in _layout_sys.path:
    _layout_sys.path.insert(0, str(_layout_root))
from project_paths import ROOT as PROJECT_ROOT, source_path

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm
import statsmodels.api as sm
import summarize_etf_A01 as shared
import summarize_etf_A02 as core
from research_etf_extended_history import ROOT

OUT=ROOT/'research/results/research_etf_A03_second_factor_results'
NAMES=json.loads((OUT/'strategy_names.json').read_text(encoding='utf-8'))
CANDIDATES=[key for key in NAMES if key not in ['original','matched_size']]


def holm(p):
 p=np.asarray(p);order=np.argsort(p);result=np.empty(len(p))
 result[order]=np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))).clip(max=1)
 return result


def main():
 core.OUT=OUT;core.NAMES=NAMES;shared.LABELS=NAMES
 core.main()
 risk=pd.read_csv(OUT/'accounts_continuous_10000/risk_metrics.csv',parse_dates=['start','end'])
 annual=pd.read_csv(OUT/'accounts_annual_10000/risk_metrics.csv')
 stress=pd.read_csv(OUT/'accounts_continuous_10000_slip_15bp/risk_metrics.csv')
 nav=pd.read_parquet(OUT/'accounts_continuous_10000/daily_nav.parquet')
 m=pd.read_parquet(OUT/'monthly.parquet')
 h=pd.read_parquet(OUT/'holdings.parquet')
 w=m.pivot(index='entry',columns='rule',values='gross').sort_index()
 breadth=m.drop_duplicates('entry').set_index('entry').breadth
 continuous=w.loc[w.index>=risk.start.min()]
 assert continuous.index.to_period('M').equals(pd.period_range(continuous.index.min(),continuous.index.max(),freq='M'))
 differences=continuous[CANDIDATES].sub(continuous.matched_size,axis=0)
 # Paired circular moving blocks preserve local time and cross-candidate dependence.
 rng=np.random.default_rng(20261111);n=len(differences);length=6;draws=4000
 centered=differences.to_numpy()-differences.mean().to_numpy()
 starts=rng.integers(0,n,size=(draws,int(np.ceil(n/length))))
 indexes=(starts[:,:,None]+np.arange(length))%n
 indexes=indexes.reshape(draws,-1)[:,:n]
 bootstrap=centered[indexes].mean(axis=1)
 se=bootstrap.std(axis=0,ddof=1)
 maxstat=np.max(np.abs(bootstrap/np.where(se>0,se,np.inf)),axis=1)
 critical=np.quantile(maxstat,.95)
 means=differences.mean().to_numpy()
 stats=pd.DataFrame(dict(rule=CANDIDATES,n=n,mean=means,se=se,simultaneous_low=means-critical*se,
                         simultaneous_high=means+critical*se,p_normal=2*norm.sf(np.abs(means/se))))
 stats['holm_p']=holm(stats.p_normal)
 stats.to_csv(OUT/'familywise_comparisons.csv',index=False)
 interaction=[]
 ic=m.pivot(index='entry',columns='rule',values='ic').loc[continuous.index]
 for rule in CANDIDATES:
  fit=sm.OLS(ic[rule]-ic.matched_size,sm.add_constant(breadth.reindex(ic.index))).fit(cov_type='HAC',cov_kwds={'maxlags':3})
  ci=fit.conf_int().iloc[1]
  interaction.append(dict(rule=rule,slope=fit.params.iloc[1],t=fit.tvalues.iloc[1],p=fit.pvalues.iloc[1],low=ci.iloc[0],high=ci.iloc[1]))
 interaction=pd.DataFrame(interaction);interaction['holm_p']=holm(interaction.p)
 interaction.to_csv(OUT/'breadth_interaction_matched.csv',index=False)
 contrasts=[]
 for rule in CANDIDATES:
  gap=w[rule]-w.matched_size
  wide=gap[breadth.ge(.7)]
  changes=[]
  for day in wide.index:
   a=h[h.entry.eq(day)&h.rule.eq(rule)].set_index('code').weight
   b=h[h.entry.eq(day)&h.rule.eq('matched_size')].set_index('code').weight
   changes.append(a.subtract(b,fill_value=0).abs().sum()/2)
  yearly=annual.pivot(index='period',columns='rule',values='net_return')
  contrasts.append(dict(rule=rule,wide_n=len(wide),changed=sum(x>1e-12 for x in changes),
                        wins=int(wide.gt(1e-12).sum()),losses=int(wide.lt(-1e-12).sum()),mean=wide.mean(),
                        early=wide[wide.index.year<2023].mean(),late=wide[wide.index.year>=2023].mean(),
                        annual_wins=int((yearly[rule]>yearly.original+1e-12).sum()),annual_n=len(yearly)))
 contrasts=pd.DataFrame(contrasts);contrasts.to_csv(OUT/'matched_contrasts.csv',index=False)
 # Readable summary: curves are split to avoid an eleven-line single panel.
 labels=m.assign(band=pd.cut(m.breadth,[-.001,.3,.5,.7,1.001],right=False,labels=['0–30%','30–50%','50–70%','70–100%']))
 heat=labels.groupby(['rule','band'],observed=True).ic.mean().unstack().reindex(list(NAMES))
 fig,axes=plt.subplots(2,2,figsize=(16,10),gridspec_kw={'width_ratios':[1.15,1]})
 groups=[['original','peer','activity','momentum20','short5'],['original','vol20','downside20','vov20','illiquidity20','intraday20']]
 for ax,group,title in zip(axes[:,0],groups,['行业整体、活跃度与强弱因子','波动、价格冲击与时段因子']):
  for rule in group:
   g=nav[nav.rule.eq(rule)]
   ax.plot(g.date,g.value/10000,label=NAMES[rule],linewidth=1.8 if rule=='original' else 1)
  ax.set_title(title);ax.set_ylabel('1万元起始净值');ax.legend(fontsize=8);ax.grid(alpha=.2)
 image=axes[0,1].imshow(heat.to_numpy(),aspect='auto',cmap='RdYlGn',vmin=-.12,vmax=.12)
 axes[0,1].set_yticks(range(len(heat)),[NAMES[k] for k in heat.index],fontsize=8)
 axes[0,1].set_xticks(range(len(heat.columns)),heat.columns)
 for i in range(len(heat)):
  for j in range(len(heat.columns)):axes[0,1].text(j,i,f'{heat.iloc[i,j]:.3f}',ha='center',va='center',fontsize=8)
 axes[0,1].set_title('各广度区间：A与下期收益的Rank IC')
 fig.colorbar(image,ax=axes[0,1],fraction=.04)
 ordered=stats.set_index('rule').reindex(CANDIDATES)
 y=np.arange(len(ordered))
 axes[1,1].errorbar(ordered['mean']*100,y,xerr=np.vstack([(ordered['mean']-ordered.simultaneous_low)*100,
                        (ordered.simultaneous_high-ordered['mean'])*100]),fmt='o',capsize=3)
 axes[1,1].set_yticks(y,[NAMES[k] for k in ordered.index],fontsize=8)
 axes[1,1].invert_yaxis();axes[1,1].axvline(0,color='gray',linewidth=.8);axes[1,1].grid(alpha=.2)
 axes[1,1].set_title('相对共同日样本原A：月均毛收益差')
 axes[1,1].set_xlabel('百分点；单轮九候选95%同时区间')
 fig.suptitle(f'固定第一因子为沪深300｜{risk.start.min():%Y-%m-%d}—{risk.end.max():%Y-%m-%d}')
 fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
 summary=risk[['rule','net_return','cagr','sharpe','max_drawdown','alpha','beta']].copy()
 summary['wide_IC']=summary.rule.map(m[m.breadth.ge(.7)].groupby('rule').ic.mean())
 summary['stress_return']=summary.rule.map(stress.set_index('rule').net_return)
 summary.to_csv(OUT/'candidate_summary.csv',index=False,encoding='utf-8-sig')
 f=stats.copy();f.rule=f.rule.map(NAMES)
 for col in ['mean','simultaneous_low','simultaneous_high']:f[col]=f[col].map(lambda x:f'{x:.3%}')
 f['holm_p']=f.holm_p.map(lambda x:f'{x:.3f}')
 tests=shared.table(f[['rule','n','mean','simultaneous_low','simultaneous_high','holm_p']].rename(columns={
  'rule':'第二因子','n':'连续月份','mean':'月均毛收益差','simultaneous_low':'同时下界','simultaneous_high':'同时上界','holm_p':'Holm调整p'}))
 a=contrasts.copy();a.rule=a.rule.map(NAMES)
 for col in ['mean','early','late']:a[col]=a[col].map(lambda x:f'{x:.2%}')
 report=OUT/'研究说明.md'
 text=report.read_text(encoding='utf-8')
 text+='\n## 对共同日样本原A的严格比较\n\n'+shared.table(a.rename(columns={
  'rule':'第二因子','wide_n':'高广度月份','changed':'改权重次数','wins':'改善次数','losses':'变差次数',
  'mean':'高广度月均毛收益差','early':'2023年前','late':'2023年起','annual_wins':'逐年胜过原A次数','annual_n':'年度数'}))
 text+='\n## 单轮九候选多重比较检查\n\n'+tests
 text+=f'\n配对毛收益差取连续账户的{n}个自然顺序月度区间（低广度差异为零也保留），参照为原500−300在同一日样本重新估计的A。固定块长6个月、4000次循环移动块重抽样、随机种子20261111，保留候选间相关性，以中心化最大绝对标准化均值给出家族95%同时区间；共同临界值为{critical:.3f}。Holm p采用同一重抽样标准误的正态近似双侧检验后调整，仅作辅助。它们衡量评分导致的毛收益差，不是账户净收益区间，也不是样本外证据。\n'
 text+=(OUT/'本轮结论.md').read_text(encoding='utf-8') if (OUT/'本轮结论.md').exists() else ''
 report.write_text(text,encoding='utf-8')
 print('SUMMARY\n',summary.round(5).to_string(index=False))
 print('MULTIPLICITY\n',stats.round(5).to_string(index=False))
 print('MATCHED CONTRASTS\n',contrasts.round(5).to_string(index=False))


if __name__=='__main__':main()
