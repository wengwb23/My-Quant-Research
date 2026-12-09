"""Fixed issuers and same fiscal quarter, using disclosure-deadline embargo."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'research/scripts'))
import numpy as np,pandas as pd
from research_A_industry_participation import MAP
OUT=ROOT/'research/results/research_E_fixed_cohort_results'

def deadline(end):
 if end.month==12:return pd.Timestamp(end.year+1,4,30)
 return pd.Timestamp(end.year,{3:4,6:8,9:10}[end.month],{3:30,6:31,9:31}[end.month])

def main():
 OUT.mkdir(exist_ok=True)
 (OUT/'protocol.json').write_text(json.dumps(dict(reports='Same fiscal end date and same quarter prior year. Fixed conservative release embargo: March->Apr30,June->Aug31,Sep->Oct31,Dec->nextApr30; require embargo strictly before signal. This is analysis scheduling convention, not assertion about every historical statutory deadline.',issuers='Same issuer has both reports actually announced strictly before signal; fiscal availability not imputed. Industry membership record start<priorfiscalend and end>signal, or no end. >=5 issuers, >=30%current historical industry member count coverage.',comparison='Ecurrent and Eprior on same company intersection; difference exactly mean of sign changes. Deadline-chosen global report for every sector, no substitute older sector report when coverage fails. Same annual ETF pools and nextopen outcomes.',limits='Quarterly year-to-date YoY fields, not standalonequarter earnings; later revisions cannot be excluded. Consecutive monthly signals may reuse report, not independent new announcements. Old history exploratory, not live strategy.'),indent=2))
 fin=pd.read_parquet(ROOT/'research/results/research_E_expanded_coverage_0.3_results/financial_evidence_clean.parquet');mem=pd.read_parquet(ROOT/'data/industry/membership_history.parquet');mem['start']=pd.to_datetime(mem.in_date);mem['finish']=pd.to_datetime(mem.out_date);panel=pd.read_parquet(ROOT/'research/results/research_A_time_components_results/component_panel.parquet');cats=pd.read_csv(ROOT/'research/results/review_etf_history_regimes_results/etf_year_returns.csv');reports=pd.date_range('2018-03-31','2026-09-30',freq='QE');sectorrows=[];issuerrows=[];audit=[]
 for signal in sorted(panel.signal.unique()):
  t=pd.Timestamp(signal);ends=[end for end in reports if deadline(end)<t];end=max(ends);prev=end-pd.DateOffset(years=1);known=fin[fin.ann.lt(t)&fin.end.isin([end,prev])].sort_values(['ts_code','end','ann']).drop_duplicates(['ts_code','end'],keep='last').dropna(subset=['dt_netprofit_yoy','tr_yoy']);assert known.ann.lt(t).all()
  current=known[known.end.eq(end)].set_index('ts_code');past=known[known.end.eq(prev)].set_index('ts_code');common=current.index.intersection(past.index)
  stable=mem[mem.start.lt(prev)&(mem.finish.isna()|mem.finish.gt(t))].copy();amb=stable.groupby('ts_code').l1_code.nunique();stable=stable[~stable.ts_code.isin(amb[amb>1].index)].drop_duplicates('ts_code');now=mem[mem.start.lt(t)&(mem.finish.isna()|mem.finish.gt(t))];den=now.groupby('l1_code').ts_code.nunique()
  for l1,g in stable.groupby('l1_code'):
   codes=pd.Index(g.ts_code).intersection(common);n=len(codes);coverage=n/den.get(l1,len(g));audit.append(dict(signal=t,l1=l1,report_end=end,prior_end=prev,valid=n,current_members=int(den.get(l1,len(g))),coverage=coverage,eligible=n>=5 and coverage>=.3))
   if n<5 or coverage<.3:continue
   c=current.loc[codes];p=past.loc[codes];ec=.5*(c.dt_netprofit_yoy.gt(0).astype(float)+c.tr_yoy.gt(0).astype(float));ep=.5*(p.dt_netprofit_yoy.gt(0).astype(float)+p.tr_yoy.gt(0).astype(float));delta=ec-ep;assert np.isclose(ec.mean()-ep.mean(),delta.mean())
   sectorrows.append(dict(signal=t,l1=l1,report_end=end,prior_end=prev,n=n,coverage=coverage,E_current=ec.mean(),E_prior=ep.mean(),E_change=delta.mean(),latest_ann=max(c.ann.max(),p.ann.max())))
   for code in codes:issuerrows.append(dict(signal=t,l1=l1,code=code,report_end=end,prior_end=prev,current_ann=c.loc[code,'ann'],prior_ann=p.loc[code,'ann'],current_E=ec[code],prior_E=ep[code],delta=delta[code]))
 sectors=pd.DataFrame(sectorrows);sectors.to_csv(OUT/'sector_fixed_cohorts.csv',index=False);pd.DataFrame(issuerrows).to_parquet(OUT/'issuer_evidence.parquet',index=False);pd.DataFrame(audit).to_csv(OUT/'coverage_audit.csv',index=False);rows=[];trials=[];coverage=[];panels=[]
 def partial(g,c):
  rank=g[[c,'A20','future']].rank(pct=True);x=np.column_stack([np.ones(len(g)),rank.A20]);a=rank[c]-x@np.linalg.lstsq(x,rank[c],rcond=None)[0];y=rank.future-x@np.linalg.lstsq(x,rank.future,rcond=None)[0];return np.corrcoef(a,y)[0,1] if min(np.std(a),np.std(y))>1e-12 else np.nan
 for (scope,period),g in panel.groupby(['scope','period']):
  g=g.copy();g['l1']=g.code.map(cats[cats.year.eq(int(period[:4]))].drop_duplicates('code').set_index('code').category).map(MAP);g=g.merge(sectors,on=['signal','l1'],how='inner');coverage.append(dict(scope=scope,period=period,n=len(g)))
  if len(g)<6:continue
  panels.append(g.assign(scope=scope,period=period));base=g.A20.sort_values(ascending=False,kind='stable').index[:5];baseline=g.loc[base,'future'].mean()-g.future.mean()
  for f in ['E_current','E_prior','E_change']:
   rows.append(dict(scope=scope,period=period,year=int(period[:4]),feature=f,n=len(g),IC=g[f].corr(g.future,method='spearman'),partial_A=partial(g,f),A_corr=g[f].corr(g.A20,method='spearman')))
   score=g.A20.rank(pct=True)+g[f].rank(pct=True);chosen=score.sort_values(ascending=False,kind='stable').head(5).index;excess=g.loc[chosen,'future'].mean()-g.future.mean();trials.append(dict(scope=scope,period=period,year=int(period[:4]),feature=f,excess=excess,delta=excess-baseline))
 z=pd.DataFrame(rows);tr=pd.DataFrame(trials);z.to_csv(OUT/'monthly_information.csv',index=False);tr.to_csv(OUT/'paired_candidates.csv',index=False);pd.DataFrame(coverage).to_csv(OUT/'ETF_coverage.csv',index=False)
 if panels:pd.concat(panels).to_parquet(OUT/'research_panel.parquet',index=False)
 calendar=pd.period_range('2020-01','2026-11',freq='M').astype(str);n=len(calendar);rng=np.random.default_rng(202611189);ids=((rng.integers(n,size=(5000,14))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def ci(g,col):
  a=g.set_index('period')[col].reindex(calendar).to_numpy();den=np.isfinite(a)[ids].sum(1);b=np.nan_to_num(a)[ids].sum(1)/np.maximum(den,1);return np.quantile(b[den>0],[.025,.975]) if g[col].notna().sum()>=12 else [np.nan,np.nan]
 summary=[]
 if len(z):
  for (scope,f),g in z.groupby(['scope','feature']):
   for metric in ['IC','partial_A','A_corr']:
    lo,hi=ci(g,metric);summary.append(dict(scope=scope,feature=f,metric=metric,months=int(g[metric].notna().sum()),mean=g[metric].mean(),ci_low=lo,ci_high=hi,mean_ETFs=g.n.mean()))
  z.groupby(['scope','feature','year']).agg(months=('IC','size'),IC=('IC','mean'),partial_A=('partial_A','mean')).to_csv(OUT/'yearly.csv')
 s=pd.DataFrame(summary);s.to_csv(OUT/'summary.csv',index=False);candidates=[]
 if len(tr):
  for (scope,f),g in tr.groupby(['scope','feature']):
   lo,hi=ci(g,'delta');candidates.append(dict(scope=scope,feature=f,months=len(g),delta=g.delta.mean(),ci_low=lo,ci_high=hi))
 cs=pd.DataFrame(candidates);cs.to_csv(OUT/'candidate_summary.csv',index=False)
 lines=['# E固定公司、固定财报期检验','','同一信号下所有行业使用同一财报期，再与去年同财报期比较，两个E仅使用同一批公司。公司在去年报告期末以前已属于该行业且截至信号日仍在同一归属记录内；行业当前成员数作为覆盖分母。至少5家公司、30%覆盖，ETF月截面至少6只。', '', '## 披露与对齐','','以3/6/9/12月末为报告期，设分析使用日期分别为当年4月30日、8月31日、10月31日和次年4月30日之后；这是保守的研究排程规则，不是宣称历史所有法定期限都相同。公告仍必须严格早于信号日，排程日期不替代真实公告。不能用截止日时尚未披露的股票填补。', '', 'E_current和E_prior分别是同批公司当前、去年同财报期的扣非利润同比为正比例与营收同比为正比例的平均；E_change=两者之差，等于公司符号变化的均值。注意基础字段本身已是同比，因此E_change衡量改善覆盖面的再变化，不是利润增长率，也不是市场预期差。字段可能为年初累计，不等同独立单季。', '', '## 同池信息结果','',s.to_string(index=False),'','## A合成候选相对同池A的差异','',cs.to_string(index=False),'', '下一月开盘至月末收盘，等权前五、未扣成本。相邻月可能重复同一份财报，不当作独立公告；区间按6日历月循环块5000次，旧样本、多轮探索未校正。行业代理与有限覆盖仍非真实ETF全持仓；历史修订和剩余选择偏差未解决。', '', '固定公司会排除新上市、改行业、退市和数据缺失者，降低成分变化干扰但可能增加存活选择偏差，不能宣称已完全修复。E_current与旧版E口径不同，预测变化须在同池比较，不能直接归因某个修复步骤。', '', '没有完整现金账户、费用、整手和正式策略仓位，不报告账户绩效指标，实盘不变。', '', '[公司级对账](issuer_evidence.parquet) · [覆盖](coverage_audit.csv) · [逐月指标](monthly_information.csv) · [候选统计](candidate_summary.csv)']
 (OUT/'E固定公司与财报期.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(sector_signals=len(sectors),issuer_pairs=len(issuerrows),fixed_company_identity=True,strict_announcement_before_signal=True,common_fiscal_end_per_signal=True,no_live_change=True),indent=2));print(s.to_string(index=False));print(cs.to_string(index=False));print(pd.DataFrame(coverage).groupby('scope').n.describe().to_string())

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
