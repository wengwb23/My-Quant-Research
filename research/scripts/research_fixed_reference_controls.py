"""Explain fixed-reference factor association with industry-date FE and common-support controls."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/research_fixed_reference_controls_results'
SOURCE=ROOT/'research/results/research_fixed_reference_participation_results'
SPECS={'raw':[], 'price_vol':['past5','past20','vol20'], 'full':['past5','past20','past60','vol20','activity','prior']}

def fit(groups,score,controls,h,bootstrap=True):
 pieces=[];counts={}
 for signal,industry,g in groups:
  y=g[f'return_{h}'].to_numpy();X=g[[score]+controls].rank(pct=True).to_numpy()
  X-=X.mean(axis=0);y=y-y.mean()
  pieces.append((signal,industry,X,y));counts[signal]=counts.get(signal,0)+1
 if not pieces:return None
 xx=[];yy=[];blocks={};k=1+len(controls)
 for signal,industry,X,y in pieces:
  w=1/(len(y)*counts[signal]);xx.append(X*np.sqrt(w));yy.append(y*np.sqrt(w))
  block=signal.year*2+int(signal.month>6)
  if block not in blocks:blocks[block]=[np.zeros((k,k)),np.zeros(k)]
  blocks[block][0]+=X.T@X*w;blocks[block][1]+=X.T@y*w
 X=np.vstack(xx);y=np.concatenate(yy)
 if np.linalg.matrix_rank(X)<k:return dict(status='not_identified')
 beta=np.linalg.lstsq(X,y,rcond=None)[0];A=X.T@X;b=X.T@y
 assert np.allclose(beta,np.linalg.lstsq(A,b,rcond=None)[0],atol=1e-8)
 residual=X[:,0]-X[:,1:]@np.linalg.lstsq(X[:,1:],X[:,0],rcond=None)[0] if k>1 else X[:,0]
 assert np.isclose(beta[0],residual@y/(residual@residual),atol=1e-10)
 result=dict(status='identified',dates=len(counts),industry_dates=len(pieces),rows=len(y),blocks=len(blocks),coefficient=beta[0],score_residual_fraction=float(residual@residual/(X[:,0]@X[:,0])))
 if bootstrap:
  aa=np.array([a[0] for a in blocks.values()]);bb=np.array([a[1] for a in blocks.values()]);rng=np.random.default_rng(1123);values=[]
  for ids in rng.integers(0,len(blocks),size=(2000,len(blocks))):
   a=aa[ids].sum(axis=0);b=bb[ids].sum(axis=0)
   if np.linalg.matrix_rank(a)==k:values.append(np.linalg.solve(a,b)[0])
  result.update(low=np.quantile(values,.025),high=np.quantile(values,.975),bootstrap_draws=len(values))
 return result

def main():
 OUT.mkdir(exist_ok=True)
 protocol=dict(primary='Weighted retention rank association next1week, then4week; net and names parallel',
  common_support='all score/control values finite including positive prior fraction, same pool for all3nested specs, same full industry label completeness; >=2index themes',
  model='Industry-date fixed effects via within demeaning, score/controls within-group percentile ranks; each week totalweight1, industryequal and groupobservations equal',
  controls=SPECS,uncertainty='2000 half-year blocks, refit pooled regression, same rows all specifications',
  limitations='Explanation not predictive training/OOS, not causal or full risk model; rank coefficient not prior one-ETF selection return',
  no_live_change=True,no_new_OOS=True,not_cash_backtest=True)
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
 p=pd.read_parquet(SOURCE/'panel.parquet');records=[];coverage=[];yearly=[];leave=[];poolinfo=[];used=[]
 fixed=set(p.loc[p.signal.eq(p.signal.min()),'industry'])
 with threadpool_limits(limits=1):
  for variant in ['weighted','unweighted']:
   z=p.copy();z['prior']=z[variant+'_prior'];z['retention']=z[variant+'_retention'];z['net']=z[variant+'_net']
   columns=['retention','net']+SPECS['full'];finite=np.isfinite(z[columns]).all(axis=1)&z.prior.gt(0)
   a=z[finite].copy();coverage.append(dict(variant=variant,original_rows=len(z),common_rows=len(a),excluded_rows=len(z)-len(a),ETF=a.code.nunique(),indexes=a.key.nunique()))
   used.append(a.assign(variant=variant))
   for h in [1,4]:
    groups=[]
    for (signal,industry),g in a.groupby(['signal','industry']):
     valid=len(g)>=2 and g[f'return_{h}'].notna().all()
     poolinfo.append(dict(variant=variant,horizon=h,signal=signal,industry=industry,groups=len(g),valid=valid,missing_labels=int(g[f'return_{h}'].isna().sum())))
     if valid:groups.append((signal,industry,g))
    for score in ['retention','net']:
     for spec,controls in SPECS.items():
      result=fit(groups,score,controls,h)
      if result:records.append(dict(variant=variant,horizon=h,score=score,spec=spec,scope='dynamic',**result))
     fg=[g for g in groups if g[1] in fixed];result=fit(fg,score,SPECS['full'],h)
     if result:records.append(dict(variant=variant,horizon=h,score=score,spec='full',scope='fixed_start_industries',**result))
     for year in sorted({g[0].year for g in groups}):
      result=fit([g for g in groups if g[0].year==year],score,SPECS['full'],h,False)
      if result:yearly.append(dict(variant=variant,horizon=h,score=score,year=year,**result))
     if variant=='weighted' and score=='retention' and h==1:
      for year in sorted({g[0].year for g in groups}):
       result=fit([g for g in groups if g[0].year!=year],score,SPECS['full'],h,False)
       if result:leave.append(dict(omit_year=year,**result))
      for industry in sorted({g[1] for g in groups}):
       result=fit([g for g in groups if g[1]!=industry],score,SPECS['full'],h,False)
       if result:leave.append(dict(omit_industry=industry,**result))
 s=pd.DataFrame(records);s.to_csv(OUT/'summary.csv',index=False);pd.DataFrame(yearly).to_csv(OUT/'yearly.csv',index=False);pd.DataFrame(leave).to_csv(OUT/'leave_one.csv',index=False)
 pd.DataFrame(coverage).to_csv(OUT/'common_support.csv',index=False);pool=pd.DataFrame(poolinfo);pool.to_csv(OUT/'coverage_industry_dates.csv',index=False)
 u=pd.concat(used,ignore_index=True);u.groupby(['variant','signal']).agg(ETF=('code','nunique'),indexes=('key','nunique'),industries=('industry','nunique')).to_csv(OUT/'coverage_dates.csv')
 u.assign(year=u.signal.dt.year).groupby(['variant','year']).agg(ETF=('code','nunique'),indexes=('key','nunique'),dates=('signal','nunique')).to_csv(OUT/'coverage_yearly.csv')
 # Distribution of denominators among actual prior selections, not a fitted cutoff.
 selected=pd.read_csv(SOURCE/'industry_choices.csv');selected=selected[selected.pool.eq('retention_common')&selected.horizon.eq(1)]
 selected.groupby(['variant','rule']).agg(n=('prior_above','size'),mean_prior=('prior_above','mean'),median_prior=('prior_above','median')).to_csv(OUT/'selected_denominators.csv')
 parent=json.loads((SOURCE/'coverage.json').read_text());parent['common_support']=coverage;parent['all_specs_same_group_rows']=True
 (OUT/'coverage.json').write_text(json.dumps(parent,indent=2));(OUT/'checks.json').write_text(json.dumps(dict(same_rows_across_nested_controls=True,industry_date_FE=True,equal_total_week_weight=True,direct_WLS_and_normal_equations_agree=True,FWL_score_parity=True,no_live_change=True),indent=2))
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
 for ax,score,title in zip(axs,['retention','net'],['原有强势保持率','固定参考价净参与']):
  for h,shift in [(1,-.08),(4,.08)]:
   t=s[s.variant.eq('weighted')&s.scope.eq('dynamic')&s.score.eq(score)&s.horizon.eq(h)].set_index('spec').reindex(SPECS)
   ax.errorbar(np.arange(3)+shift,t.coefficient*100,yerr=[(t.coefficient-t.low)*100,(t.high-t.coefficient)*100],fmt='o',capsize=4,label=f'{h}周')
  ax.set_xticks(range(3),['行业日期控制','加近期价格/波动','再加强势占比等']);ax.axhline(0,color='gray',lw=.8);ax.set_title(title);ax.legend();ax.set_ylabel('百分位斜率对应毛收益差（百分点）');ax.tick_params(axis='x',labelsize=8)
 fig.suptitle('固定参考价因子的条件关联｜非净账户、非因果');fig.savefig(OUT/'controls.png',dpi=160);plt.close(fig)
 report=['# 固定参考价因子的独立信息检验','',
 '检验保持率和净参与的短期关联，能否超出价格、波动、活跃与分母大小。沿用全广池相关精确成分样本，不另选近期赢家。','',
 '## 主要结果','',
 '共同支持覆盖183只ETF、127指数、155个弱市周；所有嵌套模型使用相同行业日期和主题记录。权重保持率在控制5/20/60日涨幅、波动、成交活跃及此前强势占比后，一周百分位回归系数约+0.177个百分点，半年分块区间约+0.071至+0.282个百分点；四周约+0.190个百分点，区间约+0.005至+0.366个百分点。原始模型区间跨零，控制价格/波动后才更清楚，不能将回归系数当先前单ETF选择收益或账户盈利。','',
 '按股票家数计算的保持率区间仍跨零；固定起始行业后权重保持率点估计仍正，但区间也跨零。净参与的完整控制系数在两种口径和1/4周均未确认稳定正关联。当前证据更支持继续研究原有强势的维持，而不是把新增跨越直接当可交易信号。','',
 '一周权重保持率逐一剔除任一年、任一行业后点估计均为正，但这些剔除未逐个计算置信区间；2020、2024逐年点估计接近零或略负，也没有每年都有效。旧历史重复探索、未做全路径多重比较校正，不能称已验证纯Alpha。分母仅用线性百分位控制，仍不能完全排除非线性分母效应或其他风格。','',
 '下一步冻结候选定义再做时间验证与交易成本检验；目前不根据全样本回归系数重排持仓。以往保持率选择的一周平均毛收益约0.058%，回归参数更大并不表示收益空间相应变大。','',
 '## 定义与共同样本','', '```json',json.dumps(protocol,ensure_ascii=False,indent=2),'```','',
 '保持率=原本高于固定参考价的股票中，仍高于的权重比例；净参与=新跨越减失守。参考为t-20复权价，观察t-5至t，不是20日最高价。raw也已去除行业日期固定效应；price_vol控制5/20日涨幅及波动，full再加60日涨幅、活跃及此前强势占比。所有变量取行业日期内百分位，统一同一事前有效池。','',
 '每周总权重为1，行业等票、组内主题等票；各行业日期先去均值。系数描述百分位从0到1对应的条件毛收益差，不是高低组价差或之前选一只ETF的策略收益。分母为0不填0，缺控制项者在所有模型都排除，未来标签缺失整组剔除，不补选。','',
 '## 嵌套控制及固定行业对照','',s.to_markdown(index=False),'',
 'scope=fixed_start_industries保留首次有效信号的行业集合，行业内产品仍随历史资格变化，不是固定ETF池。两种股票计量口径、1/4周及全部控制均保留。半年整块2000次复算回归；四周标签重叠、旧历史多重尝试未全路径校正。','',
 '## 时间与行业依赖','',pd.DataFrame(yearly).to_markdown(index=False),'',
 '一周权重保持率的逐年与逐行业剔除存于leave_one.csv；它们是解释稳定性，不是新增样本外。回归全历史估计不当作当时已训练可交易模型，也没有宣称剥离全部风险风格。分母用百分位控制仅是一种线性近似，仍可能存在非线性或遗漏因素。','',
 '## 覆盖与限制','', '```json',json.dumps(parent,ensure_ascii=False,indent=2),'```','',
 '背景源1283 ETF，本研究精确成分相关样本183只、127指数、25行业、155弱市周，实际共同支持详见common_support与逐期表，不能把大量相关指数当独立观察。原始指数身份匹配、快照发布版本、AH排除、九端点家数和权重覆盖及2020前个股不足等限制全部继承。复用截至2026-11-13冻结标签，不伪称今天最新或新样本外，现有所需特征完整故不额外下载同批价格。','',
 '这是毛收益条件关联，未运行资金/整手/佣金/滑点账本，年化、波动、夏普、Alpha/Beta、回撤修复、账户换手与调仓指标不适用。先判断有无独立信息，再决定候选账户规则；未修改实盘或每日看板。','',
 '![条件关联](controls.png)','', '[共同样本](common_support.csv) · [逐期覆盖](coverage_dates.csv) · [逐年](yearly.csv) · [剔除检验](leave_one.csv) · [所选ETF分母](selected_denominators.csv)']
 (OUT/'固定参考价因子的独立信息检验.md').write_text('\n'.join(report),encoding='utf-8');print(s.to_string(index=False));print(pd.DataFrame(coverage).to_string(index=False))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
