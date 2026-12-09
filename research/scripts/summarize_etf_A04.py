"""Day/night experiment: matched return conventions and explanatory diagnostics."""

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
import statsmodels.api as sm
import summarize_etf_A01 as shared
import summarize_etf_A02 as core
from research_etf_extended_history import ROOT

OUT=ROOT/'research/results/research_etf_A04_day_night_results'
NAMES=json.loads((OUT/'strategy_names.json').read_text(encoding='utf-8'))


def main():
 core.OUT=OUT;core.NAMES=NAMES;shared.LABELS=NAMES
 core.main()
 risk=pd.read_csv(OUT/'accounts_continuous_10000/risk_metrics.csv',parse_dates=['start','end'])
 annual=pd.read_csv(OUT/'accounts_annual_10000/risk_metrics.csv')
 fixed,_=shared.metrics(OUT/'accounts_continuous_from_20210901_10000')
 fixed_nav=pd.read_parquet(OUT/'accounts_continuous_from_20210901_10000/daily_nav.parquet')
 m=pd.read_parquet(OUT/'monthly.parquet')
 scores=pd.read_parquet(OUT/'scores.parquet')
 betas=pd.read_parquet(OUT/'betas.parquet')
 wide=m.drop_duplicates('entry').set_index('entry').breadth.ge(.7)
 pivot=m.pivot(index='entry',columns='rule',values='gross').sort_index()
 assert pivot.index.to_period('M').equals(pd.period_range(pivot.index.min(),pivot.index.max(),freq='M'))
 comparisons=[]
 for name,base in [('split_log','original_log'),('split_log','original'),('split_simple','original'),('original_log','original')]:
  delta=pivot[name]-pivot[base]
  fit=sm.OLS(delta.to_numpy(),np.ones((len(delta),1))).fit(cov_type='HAC',cov_kwds={'maxlags':3})
  rng=np.random.default_rng(20261112);n=len(delta);length=6
  starts=rng.integers(0,n,size=(4000,int(np.ceil(n/length))))
  indexes=((starts[:,:,None]+np.arange(length))%n).reshape(4000,-1)[:,:n]
  boot=(delta.to_numpy()-delta.mean())[indexes].mean(axis=1)
  low,high=delta.mean()-np.quantile(boot,[.975,.025])
  high_delta=delta[wide]
  comparisons.append(dict(rule=name,base=base,n=len(delta),n_wide=len(high_delta),mean_all=delta.mean(),
                           wide_mean=high_delta.mean(),wide_wins=int(high_delta.gt(1e-12).sum()),
                           wide_losses=int(high_delta.lt(-1e-12).sum()),wide_equal=int(high_delta.abs().le(1e-12).sum()),
                           early=high_delta[high_delta.index.year<2023].mean(),late=high_delta[high_delta.index.year>=2023].mean(),
                           hac_t=fit.tvalues[0],block_low=low,block_high=high))
 comp=pd.DataFrame(comparisons);comp.to_csv(OUT/'return_convention_comparisons.csv',index=False)
 diag=betas[betas.rule.eq('split_log')].merge(scores[scores.rule.eq('split_log')][['entry','code','A','breadth']],
                                          on=['entry','code'],validate='one_to_one')
 ranks=[]
 for date,g in diag.groupby('entry'):
  ranks.append(dict(entry=date,breadth=g.breadth.iloc[0],market_only_rank_corr=g.A.corr(g.A_market_only,method='spearman'),
                    mean_incremental_r2=g.incremental_r2.mean(),mean_beta_common=g.beta_common.mean(),mean_beta_timing=g.beta_timing.mean(),
                    mean_beta_night=g.b1.mean(),mean_beta_day=g.b2.mean(),night_vol=g.night_vol.mean(),day_vol=g.day_vol.mean()))
 diagnostic=pd.DataFrame(ranks)
 diagnostic.to_csv(OUT/'timing_diagnostics.csv',index=False)
 r2=betas.pivot(index=['entry','code'],columns='rule',values='r2_long')
 r2_monthly=r2.groupby('entry').mean()
 r2_monthly.to_csv(OUT/'model_r2_by_month.csv')
 f=pd.read_parquet(ROOT/'research/results/research_etf_broad_validation_results/feature_panel.parquet')
 h=pd.read_parquet(OUT/'holdings.parquet').merge(f[['entry','code','beta_market','beta_size','vol20']],
                                               on=['entry','code'],validate='many_to_one')
 exposure=h.assign(market=h.weight*h.beta_market,spread=h.weight*h.beta_size,volatility=h.weight*h.vol20).groupby(['entry','rule'])[['market','spread','volatility']].sum().reset_index()
 exposure=exposure.merge(m[['entry','rule','breadth']],on=['entry','rule'],validate='one_to_one')
 exposure.to_csv(OUT/'original_proxy_exposures.csv',index=False)
 # Save the diagnostic presentation without suggesting that factors are separately traded.
 fig,axes=plt.subplots(2,2,figsize=(14,9))
 nav=pd.read_parquet(OUT/'accounts_continuous_10000/daily_nav.parquet')
 for rule,g in nav.groupby('rule'):
  axes[0,0].plot(g.date,g.value/10000,label=NAMES[rule])
 axes[0,0].set_title('2020年起：相同1万元连续账户');axes[0,0].set_ylabel('累计净值');axes[0,0].legend(fontsize=8)
 for rule,g in fixed_nav.groupby('rule'):
  axes[0,1].plot(g.date,g.value/10000,label=NAMES[rule])
 axes[0,1].set_title('固定2021-09起：重新投入1万元');axes[0,1].legend(fontsize=8)
 byband=m.assign(band=pd.cut(m.breadth,[-.001,.3,.5,.7,1.001],right=False,labels=['0–30%','30–50%','50–70%','70–100%']))
 byband.groupby(['band','rule'],observed=True).ic.mean().unstack().rename(columns=NAMES).plot.bar(ax=axes[1,0],rot=0)
 axes[1,0].set_title('广度分组：A与下期收益的Rank IC');axes[1,0].axhline(0,color='gray',linewidth=.7);axes[1,0].legend(fontsize=7)
 axes[1,1].plot(diagnostic.entry,diagnostic.market_only_rank_corr,label='与仅市场因子评分的排名相关')
 axes[1,1].set_title('隔夜／日内版是否提供不同排序？');axes[1,1].set_ylabel('Spearman排名相关');axes[1,1].set_ylim(-.05,1.05)
 axes[1,1].legend(fontsize=8)
 for ax in axes.flat:ax.grid(alpha=.2)
 fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=170);plt.close(fig)
 report=OUT/'研究说明.md';text=report.read_text(encoding='utf-8')
 text+='\n## 固定2021-09-01重新投入1万元\n\n'+shared.display(fixed)
 c=comp.copy();c.rule=c.rule.map(NAMES);c.base=c.base.map(NAMES)
 for col in ['mean_all','wide_mean','early','late','block_low','block_high']:c[col]=c[col].map(lambda x:f'{x:.2%}')
 c.hac_t=c.hac_t.map(lambda x:f'{x:.2f}')
 text+='\n## 隔离收益口径后的配对毛收益差\n\n'+shared.table(c.rename(columns={
  'rule':'候选','base':'参照','n':'全部月份','n_wide':'高广度月份','mean_all':'全部月均差','wide_mean':'高广度月均差',
  'wide_wins':'改善次数','wide_losses':'变差次数','wide_equal':'相同次数','early':'2023年前高广度','late':'2023年起高广度',
  'hac_t':'HAC t','block_low':'块抽样下界','block_high':'块抽样上界'}))
 text+='\n均值区间是连续月度配对毛收益差的探索性95%区间，固定6个月循环移动块、4000次、种子20261112，未对既往所有研究做选择偏差校正，不是账户净收益区间。主比较预先定义为“隔夜＋日内／对数口径”减“原双因子／对数口径”，其他行仅为口径控制。\n'
 ds=diagnostic.groupby(diagnostic.breadth.ge(.7))[['market_only_rank_corr','mean_incremental_r2','mean_beta_common','mean_beta_timing','mean_beta_night','mean_beta_day']].mean()
 text+='\n## 时段维度的新增解释能力\n\n'+shared.table(ds.round(4).reset_index().rename(columns={'breadth':'是否高广度'}))
 text+='\n拟合优度在同一ETF日对数收益与同一回归样本中计算；新增R²指252日双时段模型相对单市场模型增加的样本内解释比例。排名相关使用单市场60／252日系数平均的评分，仅作诊断，不作为另一个交易候选。\n'
 text+='\n## 原风险代理下的目标组合暴露\n\n'+shared.table(exposure[exposure.breadth.ge(.7)].groupby('rule')[['market','spread','volatility']].mean().rename(index=NAMES).round(4).reset_index())
 if (OUT/'本轮结论.md').exists():text+=(OUT/'本轮结论.md').read_text(encoding='utf-8')
 report.write_text(text,encoding='utf-8')
 print('RISK\n',risk[['rule','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown']].round(5).to_string(index=False))
 print('FIXED\n',fixed[['rule','net_return','cagr']].round(5).to_string(index=False))
 print('CONTRASTS\n',comp.round(5).to_string(index=False))
 print('DIAGNOSTICS\n',ds.round(5).to_string())
 print('R2\n',r2_monthly.mean().round(5).to_string())
 print('EXPOSURE\n',exposure[exposure.breadth.ge(.7)].groupby('rule')[['market','spread','volatility']].mean().round(5).to_string())
 print('ANNUAL\n',annual.pivot(index='period',columns='rule',values='net_return').round(5).to_string())


if __name__=='__main__':main()
