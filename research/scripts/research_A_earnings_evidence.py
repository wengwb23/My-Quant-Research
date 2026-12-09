"""Independent issuer accounting evidence, with explicit selected-stock coverage."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'research/scripts'))
import numpy as np,pandas as pd
from research_A_industry_participation import MAP
OUT=ROOT/'research/results/research_A_earnings_evidence_results'

def main():
 global OUT
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--coverage',type=float,default=.1);parser.add_argument('--expanded',action='store_true');args=parser.parse_args()
 if args.expanded:OUT=ROOT/f'research/results/research_E_expanded_coverage_{args.coverage:g}_results'
 OUT.mkdir(exist_ok=True)
 (OUT/'protocol.json').write_text(json.dumps(dict(financial='Selected constituent sample archived financial indicators, not entire market or true vintage database. ann_date strictly before signal, fiscalperiod<=signal, most recent fiscalperiod and announcement; conflicting samekeys dropped. At most180calendar days since ann. Need>=5stocks and>=10%historicalindustrymembers; sensitivity descriptive not optimized.',evidence='Fraction of sampled issuers positive deducted-net-profit YoY and positive revenueYoY, averaged. This is realized earnings improvement, NOT earnings surprise vs expectations. No price input.',tests='A20 and evidence ranking correlation; at least6 mappedETFs per signal, samepool A top5 vs A rank+evidence rank, originaltop5 two most supported vs two least. No marketwide claim, no live changes.',limits='Sample selected via constituent download may have survivor bias; revised data availability unverified; exploratory evidence only, cannot certify point-in-time fundamentals backtest.'),indent=2))
 fields=['ts_code','ann_date','end_date','dt_netprofit_yoy','tr_yoy'];fin=pd.read_parquet(ROOT/'data/constituent_financial_history_2010_20261113/financial_indicators.parquet',columns=fields);paths=list((ROOT/'data/fullmarket_financial_evidence_20261118/pilot_per_code').glob('*.parquet'))
 if args.expanded:paths+=list((ROOT/'data/fullmarket_financial_evidence_20261118/expanded_per_code').glob('*.parquet'))
 extra=[pd.read_parquet(p).reindex(columns=fields) for p in paths];fin=pd.concat([f.dropna(axis=1,how='all') for f in [fin,*extra] if len(f)],ignore_index=True).reindex(columns=fields);fin['ann']=pd.to_datetime(fin.ann_date,errors='coerce');fin['end']=pd.to_datetime(fin.end_date,errors='coerce');fin=fin.dropna(subset=['ann','end']);cols=['ts_code','ann','end','dt_netprofit_yoy','tr_yoy'];fin=fin[cols].drop_duplicates();conf=fin.groupby(['ts_code','ann','end']).size();bad=conf[conf>1].index;fin=fin[~pd.MultiIndex.from_frame(fin[['ts_code','ann','end']]).isin(bad)]
 fin.to_parquet(OUT/'financial_evidence_clean.parquet',index=False)
 mem=pd.read_parquet(ROOT/'data/industry/membership_history.parquet');mem['start']=pd.to_datetime(mem.in_date);mem['end']=pd.to_datetime(mem.out_date);panel=pd.read_parquet(ROOT/'research/results/research_A_time_components_results/component_panel.parquet');cats=pd.read_csv(ROOT/'research/results/review_etf_history_regimes_results/etf_year_returns.csv');sectors=[];audit=[]
 for signal in sorted(panel.signal.unique()):
  t=pd.Timestamp(signal);members=mem[mem.start.lt(t)&(mem.end.isna()|mem.end.gt(t))].copy();amb=members.groupby('ts_code').l1_code.nunique();members=members[~members.ts_code.isin(amb[amb>1].index)].drop_duplicates('ts_code')
  f=fin[fin.ann.lt(t)&fin.end.le(t)].sort_values(['ts_code','end','ann']).drop_duplicates('ts_code',keep='last');f=f[f.ann.ge(t-pd.Timedelta(days=180))].dropna(subset=['dt_netprofit_yoy','tr_yoy']);assert f.ann.lt(t).all();f['report_end']=f.end;joined=members.merge(f,on='ts_code',how='left',suffixes=('','_fin'))
  for l1,g in joined.groupby('l1_code'):
   v=g.dropna(subset=['dt_netprofit_yoy','tr_yoy']);coverage=len(v)/len(g);audit.append(dict(signal=t,l1=l1,members=len(g),observed=len(v),coverage=coverage,eligible=len(v)>=5 and coverage>=args.coverage))
   if len(v)<5 or coverage<args.coverage:continue
   evidence=.5*(v.dt_netprofit_yoy.gt(0).mean()+v.tr_yoy.gt(0).mean());sectors.append(dict(signal=t,l1=l1,observed=len(v),members=len(g),coverage=coverage,evidence=evidence,profit_positive=v.dt_netprofit_yoy.gt(0).mean(),sales_positive=v.tr_yoy.gt(0).mean(),latest_ann=v.ann.max(),median_report_age_days=float((t-v.report_end).dt.days.median()),median_announcement_age_days=float((t-v.ann).dt.days.median()),dominant_report_period_share=float(v.report_end.value_counts(normalize=True).max())))
 sector=pd.DataFrame(sectors);sector.to_csv(OUT/'sector_evidence.csv',index=False);pd.DataFrame(audit).to_csv(OUT/'industry_coverage.csv',index=False);rows=[];pairs=[];cor=[];coverage=[]
 for (scope,period),g in panel.groupby(['scope','period']):
  g=g.copy();g['category']=g.code.map(cats[cats.year.eq(int(period[:4]))].drop_duplicates('code').set_index('code').category);g['l1']=g.category.map(MAP);g=g.merge(sector,on=['signal','l1'],how='inner');coverage.append(dict(scope=scope,period=period,n=len(g)))
  if len(g)<6:continue
  g=g.set_index('code').sort_index();top=g.A20.sort_values(ascending=False,kind='stable').head(5).index;baseline=g.loc[top,'future'].mean()-g.future.mean();cor.append(dict(scope=scope,period=period,rho=g.A20.corr(g.evidence,method='spearman'),n=len(g)))
  for name,s in [('A20',g.A20),('A_plus_earnings',g.A20.rank(pct=True)+g.evidence.rank(pct=True))]:
   chosen=s.sort_values(ascending=False,kind='stable').head(5).index;value=g.loc[chosen,'future'].mean()-g.future.mean();rows.append(dict(scope=scope,period=period,year=int(period[:4]),variant=name,n=len(g),excess=value,delta=value-baseline))
  selected=g.loc[top].sort_values('evidence',ascending=False,kind='stable');pairs.append(dict(scope=scope,period=period,difference=selected.iloc[:2].future.mean()-selected.iloc[-2:].future.mean(),A_difference=selected.iloc[:2].A20.mean()-selected.iloc[-2:].A20.mean()))
 z=pd.DataFrame(rows);pair=pd.DataFrame(pairs);z.to_csv(OUT/'paired_candidates.csv',index=False);pair.to_csv(OUT/'within_top5.csv',index=False);pd.DataFrame(cor).to_csv(OUT/'A_earnings_correlations.csv',index=False);pd.DataFrame(coverage).to_csv(OUT/'ETF_coverage.csv',index=False)
 calendar=pd.period_range('2020-01','2026-11',freq='M').astype(str);n=len(calendar);rng=np.random.default_rng(202611186);ids=((rng.integers(n,size=(5000,14))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def ci(g,col):
  if len(g)<12:return [np.nan,np.nan]
  a=g.set_index('period')[col].reindex(calendar).to_numpy();den=np.isfinite(a)[ids].sum(1);x=np.nan_to_num(a)[ids].sum(1)/np.maximum(den,1);return np.quantile(x[den>0],[.025,.975])
 summaries=[]
 if len(z):
  for (scope,name),g in z.groupby(['scope','variant']):
   lo,hi=ci(g,'delta');summaries.append(dict(scope=scope,variant=name,months=len(g),mean_ETFs=g.n.mean(),excess=g.excess.mean(),delta=g.delta.mean(),ci_low=lo,ci_high=hi))
  z.groupby(['scope','variant','year']).delta.agg(['size','mean']).to_csv(OUT/'yearly.csv')
 s=pd.DataFrame(summaries);s.to_csv(OUT/'summary.csv',index=False);ps=[]
 if len(pair):
  for scope,g in pair.groupby('scope'):
   lo,hi=ci(g,'difference');ps.append(dict(scope=scope,months=len(g),difference=g.difference.mean(),ci_low=lo,ci_high=hi,A_difference=g.A_difference.mean()))
 pd.DataFrame(ps).to_csv(OUT/'within_top5_summary.csv',index=False)
 lines=['# 引入独立业绩证据：覆盖审查与初检','','本轮先用已下载的发行人财务数据，避免继续从价格自身构造解释。数据是有限成分股样本，不是全A股；因此本轮为可行性初检，不得称作验证了全行业基本面机制。', '', '## 可用时点及定义','','ann_date严格早于信号日，不用当日未知发布时间公告；财报期末不晚于信号日，选已知最近财报期的最近披露版本，距公告≤180自然日。相同代码/公告日/报告期的冲突记录剔除。当前接口历史数据可能含后来修订，ann_date并不自动保证真实历史版本，保留此限制。', '', '行业依据历史归属，排除重叠冲突。有效股票需扣非净利润同比与营收同比同时非空；至少5只、覆盖行业股票数≥10%才进入。行业盈利证据E=0.5×(扣非利润同比>0比例+营收同比>0比例)。不是超预期，因为未与市场事前预期比较，也未控制公告选择性和样本选择偏差。', '', 'ETF只使用明确可映射一级行业，至少6只同时有证据才对比原A20与A排名+E排名、同池前五等权下一月开盘到末收盘。当前覆盖门槛较低，结果只作探索，不作为实盘筛选依据。', '', '## 探索结果','',s.to_string(index=False),'','## 原A前五内部盈利证据高2只减低2只','',pd.DataFrame(ps).to_string(index=False),'', '区间6日历月循环块5000次，旧样本、多轮探索未校正；无完整现金账户及费用整手，不报告账户指标，实盘不变。若覆盖或版本不能支持可靠推断，优先扩充全市场公告与历史版本，不将缺失当成业绩差。', '', '[行业覆盖](industry_coverage.csv) · [ETF覆盖](ETF_coverage.csv) · [业绩证据](sector_evidence.csv) · [逐年结果](yearly.csv)']
 (OUT/'独立业绩证据初检.md').write_text('\n'.join(lines).replace('覆盖行业股票数≥10%',f'覆盖行业股票数≥{args.coverage:.0%}'),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(coverage_threshold=args.coverage,expanded=args.expanded,source_stocks=int(fin.ts_code.nunique()),conflicting_keys_dropped=len(bad),eligible_sector_signals=len(sector),strict_announcement_before_signal=True,no_true_vintage_claim=True,no_live_change=True),indent=2));print('SOURCE STOCKS',fin.ts_code.nunique());print(pd.DataFrame(audit).coverage.describe().to_string());print(pd.DataFrame(coverage).groupby('scope').n.describe().to_string());print(s.to_string(index=False));print(pd.DataFrame(ps).to_string(index=False))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
