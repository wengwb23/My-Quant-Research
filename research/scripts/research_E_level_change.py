"""E historical industry level versus current deviation, matched panels."""
from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_E_level_change_results'

def main():
 OUT.mkdir(exist_ok=True)
 (OUT/'protocol.json').write_text(json.dumps(dict(primary='E=prior12calendar-month industry mean + deviation; at least8 prior available signal observations, current signal excluded. Same eligible panels for E,level,deviation,A and composites. Not earnings expectation surprise.',secondary='E minus samecalendar-month prior-year E on separately matched panel. Current coverage>=30%,historical valid issuers>=5. No relaxed threshold.',controls='Within-month rank correlations, partialrank controllingA; additional controls coverage and reportage. Diagnose coverage changes. Old sample no new OOS, no live edits.'),indent=2))
 sector=pd.read_csv(ROOT/'research/results/research_E_expanded_coverage_0.3_results/sector_evidence.csv',parse_dates=['signal']);sector['period']=sector.signal.dt.to_period('M').astype(str);features=[]
 for l1,g in sector.groupby('l1'):
  g=g.sort_values('signal')
  for q in g.itertuples():
   start=(pd.Period(q.period,'M')-12).start_time;hist=g[g.signal.ge(start)&g.signal.lt(q.signal)];old=g[g.period.eq(str(pd.Period(q.period,'M')-12))];level=hist.evidence.mean() if len(hist)>=8 else np.nan
   assert hist.signal.lt(q.signal).all();features.append(dict(l1=l1,period=q.period,historical_count=len(hist),historical_level=level,E_deviation=q.evidence-level,coverage_deviation=q.coverage-hist.coverage.mean() if len(hist)>=8 else np.nan,E_year_change=q.evidence-old.evidence.iloc[0] if len(old) else np.nan))
 feat=pd.DataFrame(features);feat.to_csv(OUT/'industry_history_features.csv',index=False);p=pd.read_parquet(ROOT/'research/results/research_E_expanded_results/research_panel.parquet');p=p[p.threshold.eq(.3)].copy();p=p.merge(feat,on=['l1','period'],how='left',validate='many_to_one');p.to_parquet(OUT/'panel.parquet',index=False)
 rows=[];trials=[];coverage=[]
 def partial(g,feature,controls):
  rank=g[[feature,'future']+controls].rank(pct=True);x=np.column_stack([np.ones(len(g)),rank[controls]]);a=rank[feature]-x@np.linalg.lstsq(x,rank[feature],rcond=None)[0];y=rank.future-x@np.linalg.lstsq(x,rank.future,rcond=None)[0];return np.corrcoef(a,y)[0,1] if min(np.std(a),np.std(y))>1e-12 else np.nan
 for (scope,period),g in p.groupby(['scope','period']):
  for sample,features in [('primary',['evidence','historical_level','E_deviation']),('year_change',['evidence','E_year_change'])]:
   v=g.dropna(subset=features);coverage.append(dict(scope=scope,period=period,sample=sample,n=len(v)))
   if len(v)<6:continue
   assert np.allclose(v.evidence,v.historical_level+v.E_deviation) if sample=='primary' else True
   for feature in features:
    rows.append(dict(scope=scope,period=period,year=int(period[:4]),sample=sample,feature=feature,n=len(v),IC=v[feature].corr(v.future,method='spearman'),partial_A=partial(v,feature,['A20']),partial_A_coverage_age=partial(v,feature,['A20','coverage','median_report_age_days']),A_corr=v[feature].corr(v.A20,method='spearman'),coverage_corr=v[feature].corr(v.coverage,method='spearman')))
   if sample=='primary':
    rows.append(dict(scope=scope,period=period,year=int(period[:4]),sample=sample,feature='coverage_deviation',n=len(v),IC=v.coverage_deviation.corr(v.future,method='spearman'),partial_A=partial(v,'coverage_deviation',['A20']),partial_A_coverage_age=np.nan,A_corr=v.coverage_deviation.corr(v.A20,method='spearman'),coverage_corr=v.E_deviation.corr(v.coverage_deviation,method='spearman')))
    v=v.set_index('code').sort_index();base=v.A20.sort_values(ascending=False,kind='stable').head(5).index;basevalue=v.loc[base,'future'].mean()-v.future.mean()
    for name,s in [('A20',v.A20),('A_plus_E',v.A20.rank(pct=True)+v.evidence.rank(pct=True)),('A_plus_level',v.A20.rank(pct=True)+v.historical_level.rank(pct=True)),('A_plus_deviation',v.A20.rank(pct=True)+v.E_deviation.rank(pct=True))]:
     chosen=s.sort_values(ascending=False,kind='stable').head(5).index;value=v.loc[chosen,'future'].mean()-v.future.mean();trials.append(dict(scope=scope,period=period,year=int(period[:4]),variant=name,n=len(v),excess=value,delta=value-basevalue))
 z=pd.DataFrame(rows);t=pd.DataFrame(trials);z.to_csv(OUT/'monthly_information.csv',index=False);t.to_csv(OUT/'paired_candidates.csv',index=False);pd.DataFrame(coverage).to_csv(OUT/'coverage.csv',index=False)
 cal=pd.period_range('2020-01','2026-11',freq='M').astype(str);n=len(cal);rng=np.random.default_rng(202611188);ids=((rng.integers(n,size=(5000,14))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def ci(g,col):
  a=g.set_index('period')[col].reindex(cal).to_numpy();den=np.isfinite(a)[ids].sum(1);b=np.nan_to_num(a)[ids].sum(1)/np.maximum(den,1);return np.quantile(b[den>0],[.025,.975]) if g[col].notna().sum()>=12 else [np.nan,np.nan]
 sums=[]
 for keys,g in z.groupby(['scope','sample','feature']):
  for metric in ['IC','partial_A','partial_A_coverage_age','A_corr','coverage_corr']:
   lo,hi=ci(g,metric);sums.append(dict(scope=keys[0],sample=keys[1],feature=keys[2],metric=metric,months=int(g[metric].notna().sum()),mean=g[metric].mean(),ci_low=lo,ci_high=hi,mean_ETFs=g.n.mean()))
 s=pd.DataFrame(sums);s.to_csv(OUT/'summary.csv',index=False);candidate=[]
 for (scope,name),g in t.groupby(['scope','variant']):
  lo,hi=ci(g,'delta');candidate.append(dict(scope=scope,variant=name,months=len(g),excess=g.excess.mean(),delta=g.delta.mean(),ci_low=lo,ci_high=hi))
 cs=pd.DataFrame(candidate);cs.to_csv(OUT/'candidate_summary.csv',index=False);z.groupby(['scope','sample','feature','year']).agg(months=('IC','size'),IC=('IC','mean'),partial_A=('partial_A','mean')).to_csv(OUT/'yearly.csv')
 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False;fig,ax=plt.subplots(figsize=(9,4.5),constrained_layout=True)
 for j,scope in enumerate(['annual_pool','common10']):
  v=s[s.scope.eq(scope)&s['sample'].eq('primary')&s.metric.eq('IC')].set_index('feature').reindex(['evidence','historical_level','E_deviation']);ax.errorbar(np.arange(3)+j*.1,v['mean'],yerr=[v['mean']-v.ci_low,v.ci_high-v['mean']],fmt='o',capsize=3,label=scope)
 ax.set_xticks(np.arange(3),['当前E','行业历史水平','相对自身历史偏离']);ax.axhline(0,color='grey');ax.legend();ax.set_ylabel('下一月平均排名相关');ax.set_title('同池同月份｜30%财务覆盖，旧样本探索');fig.savefig(OUT/'E_level_change.png',dpi=150);plt.close(fig)
 import statsmodels.formula.api as smf
 vv=p.dropna(subset=['historical_level','E_deviation']).groupby(['scope','period']).filter(lambda g:len(g)>=6).copy();fixed=[]
 for col in ['future','A20','evidence','historical_level','E_deviation']:vv['rank_'+col]=vv.groupby(['scope','period'])[col].rank(pct=True)
 for scope,g in vv.groupby('scope'):
  for label,formula in [('month_only','rank_future ~ rank_evidence + rank_A20 + C(period)'),('month_industry','rank_future ~ rank_evidence + rank_A20 + C(period) + C(l1)'),('parts_month_industry','rank_future ~ rank_historical_level + rank_E_deviation + rank_A20 + C(period) + C(l1)')]:
   fit=smf.ols(formula,data=g).fit(cov_type='cluster',cov_kwds={'groups':g.period})
   for name in ['rank_evidence','rank_historical_level','rank_E_deviation']:
    if name in fit.params:
     lo,hi=fit.conf_int().loc[name];fixed.append(dict(scope=scope,model=label,feature=name,n=len(g),months=g.period.nunique(),industries=g.l1.nunique(),coefficient=fit.params[name],ci_low=lo,ci_high=hi,p=fit.pvalues[name]))
 fixed=pd.DataFrame(fixed);fixed.to_csv(OUT/'industry_fixed_effects.csv',index=False)
 lines=['# E：行业水平还是自身改善？','','保留30%行业财务覆盖、至少5只股票、公告日严格早于信号日规则；50%覆盖仍不足以形成对照。', '', 'H_i,t为信号日前12自然月内此前有效E观察的均值（至少8次），D_i,t=E_i,t−H_i,t，当前信号严格排除。观察缺12月；H是滚动行业状态，不是永久行业固定效应。D不是市场预期差。另测同自然月去年E的差，使用单独匹配面板。', '', 'E/H/D同时有效、同月至少6只ETF才进入主对照；全部未来收益沿用下月开盘至末收盘。', '', '## 信息结果','',s[s.metric.isin(['IC','partial_A','partial_A_coverage_age'])].to_string(index=False),'', '## 固定合成候选','',cs.to_string(index=False),'', 'A与E/H/D百分位各自等权相加，不选最优权重。', '', '## 行业固定效应补检','',fixed.to_string(index=False),'', '各变量同月取百分位排名，加入月份固定效应，再加入行业固定效应；标准误按月份聚类，未充分处理跨月相关，行业数少，不作独立确认。控制A不等于控制行业；加入行业后结果不明确。', '', '有限股票样本、历史修订不明、财报期混合、低基数、发行人变化会影响E；控制覆盖率不能消除成分变化。H预测不证明静态行业溢价已识别。', '', '主统计6日历月循环块5000次，未经全研究路径多重校正，旧样本非新增样本外。无完整现金账户/费用/整手，不报告账户绩效，实盘不变。', '', '[图表](E_level_change.png) · [全部统计](summary.csv) · [逐年](yearly.csv) · [固定效应](industry_fixed_effects.csv) · [历史基线](industry_history_features.csv)']
 (OUT/'E的水平与变化.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(historical_baseline_excludes_current=True,matched_panel_for_E_H_D=True,coverage_threshold_unchanged=.3,no_live_change=True),indent=2));print(s[s.metric.isin(['IC','partial_A','partial_A_coverage_age'])].to_string(index=False));print(cs.to_string(index=False))

if __name__=='__main__':
 import sys
 sys.stdout.reconfigure(encoding='utf-8');main()
