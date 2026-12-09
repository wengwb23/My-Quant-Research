"""Historical industry participation versus cap leadership; ETF proxy diagnostics."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
import numpy as np,pandas as pd
from a_share_store import AShareStore
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
MAP={'bank':'801780.SI','coal':'801950.SI','steel':'801040.SI','auto':'801880.SI','defense':'801740.SI','media':'801760.SI','realestate':'801180.SI','telecom':'801770.SI','electronics':'801080.SI','appliances':'801110.SI','agriculture':'801010.SI','transport':'801170.SI','chemicals':'801030.SI','healthcare':'801150.SI','utilities':'801160.SI','metals':'801050.SI','environment':'801970.SI','industry_machinery':'801890.SI'}
OUT=ROOT/'research/results/research_A_industry_participation_results'

def main():
 OUT.mkdir(exist_ok=True)
 meta=pd.read_csv(ROOT/'research/results/research_A_failure_states_results/monthly_diagnostics.csv',parse_dates=['signal','entry','exit'])
 details=pd.read_csv(ROOT/'research/results/research_A_failure_states_results/industry_details.csv')
 periods=pd.read_csv(ROOT/'research/results/research_etf_time_scales_results/periods.csv',parse_dates=['prior'])
 members=pd.read_parquet(ROOT/'data/industry/membership_history.parquet');members['start']=pd.to_datetime(members.in_date);members['end']=pd.to_datetime(members.out_date)
 store=AShareStore();sectorrows=[];audit=[]
 for year,ms in meta[meta.scope.eq('annual_pool')].groupby(meta.signal.dt.year):
  bars=store.bars(start=f'{max(2020,year-1)}-12-01' if year>2020 else '2020-01-01',end=f'{year}-10-31' if year==2026 else f'{year}-12-31',columns=['ts_code','date','close','adj_factor'])
  bars['px']=bars.close*bars.adj_factor;px=bars.pivot(index='date',columns='ts_code',values='px').sort_index()
  for q in ms.itertuples():
   prior=periods[(periods.scope=='annual_pool')&periods.scale.eq('month')&periods.period.eq(q.period)].iloc[0].prior
   if prior not in px.index or q.signal not in px.index:
    audit.append(dict(period=q.period,status='stock_endpoint_missing'));continue
   rr=px.loc[q.signal]/px.loc[prior]-1
   # Freeze members and weights at prior month-end; no end-of-month constituent replacement.
   mem=members[members.start.lt(prior)&(members.end.isna()|members.end.gt(prior))].copy()
   ambiguous=mem.groupby('ts_code').l1_code.nunique();mem=mem[~mem.ts_code.isin(ambiguous[ambiguous>1].index)].drop_duplicates(['ts_code','l1_code'])
   capfile=ROOT/f'data/limitup_flow/daily_basic/{prior:%Y%m%d}.parquet'
   if not capfile.exists():audit.append(dict(period=q.period,status='prior_cap_missing'));continue
   caps=pd.read_parquet(capfile,columns=['ts_code','circ_mv']).set_index('ts_code').circ_mv
   mem['r']=mem.ts_code.map(rr);mem['cap']=mem.ts_code.map(caps)
   for sector,g in mem.groupby('l1_code'):
    v=g[g.r.notna()&g.cap.gt(0)];coverage=len(v)/len(g)
    if len(v)<20 or coverage<.8:continue
    w=v.cap/v.cap.sum();pos=(w*v.r).clip(lower=0);leaders=v.nlargest(5,'cap');rest=v.drop(leaders.index)
    sectorrows.append(dict(period=q.period,signal=q.signal,l1=sector,stocks=len(v),coverage=coverage,participation=v.r.gt(0).mean(),median_stock_return=v.r.median(),equal_return=v.r.mean(),cap_return=float(w@v.r),cap_premium=float(w@v.r-v.r.mean()),top5_cap_positive_share=float(pos.loc[leaders.index].sum()/pos.sum()) if pos.sum()>0 else np.nan,leader_rest_gap=leaders.r.mean()-rest.r.mean()))
   print('MONTH',q.period,flush=True)
 sector=pd.DataFrame(sectorrows);sector.to_csv(OUT/'industry_internals.csv',index=False);pd.DataFrame(audit).to_csv(OUT/'exclusions.csv',index=False)
 details['l1']=details.category.map(MAP);z=details.merge(sector,on=['period','l1'],how='left',validate='many_to_one');z.to_parquet(OUT/'ETF_proxy_panel.parquet',index=False)
 trials=[];properties=[];coverage=[]
 for (scope,period),g in z.groupby(['scope','period']):
  v=g.dropna(subset=['participation','top5_cap_positive_share']).set_index('code');coverage.append(dict(scope=scope,period=period,original_n=len(g),mapped_n=len(v)))
  if len(v)<6:continue
  future=v.future_return;top=v.A.sort_values(ascending=False,kind='stable').head(5).index;base=future[top].mean()-future.mean()
  # Three fixed independent candidate rankings, no optimized coefficients or thresholds.
  scores={'A':v.A,'A_plus_participation':v.A.rank(pct=True)+v.participation.rank(pct=True),'A_plus_diffuse_cap':v.A.rank(pct=True)+(-v.top5_cap_positive_share).rank(pct=True),'A_plus_equal_lead':v.A.rank(pct=True)+(-v.cap_premium).rank(pct=True)}
  for name,score in scores.items():
   chosen=score.sort_values(ascending=False,kind='stable').head(5).index;value=future[chosen].mean()-future.mean();trials.append(dict(scope=scope,period=period,year=int(period[:4]),variant=name,n=len(v),excess=value,delta=value-base,selected=','.join(chosen)))
  for feature,asc in [('participation',False),('top5_cap_positive_share',True),('cap_premium',True)]:
   order=v.loc[top].sort_values(feature,ascending=asc,kind='stable');hi=order.iloc[:2];lo=order.iloc[-2:]
   properties.append(dict(scope=scope,period=period,feature=feature,high_minus_low=hi.future_return.mean()-lo.future_return.mean()))
 a=pd.DataFrame(trials);prop=pd.DataFrame(properties);a.to_csv(OUT/'paired_variants.csv',index=False);prop.to_csv(OUT/'within_A_top5.csv',index=False);pd.DataFrame(coverage).to_csv(OUT/'ETF_mapping_coverage.csv',index=False)
 calendar=pd.period_range('2020-01','2026-11',freq='M').astype(str);n=len(calendar);rng=np.random.default_rng(202611174);ids=((rng.integers(n,size=(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def ci(g,col):
  t=g.groupby('period')[col].agg(['sum','count']).reindex(calendar,fill_value=0);den=t['count'].to_numpy()[ids].sum(1);x=t['sum'].to_numpy()[ids].sum(1)/np.maximum(den,1);return np.quantile(x[den>0],[.025,.975])
 summaries=[]
 for (scope,name),g in a.groupby(['scope','variant']):
  lo,hi=ci(g,'delta');summaries.append(dict(scope=scope,variant=name,months=len(g),mean_pool_n=g.n.mean(),excess=g.excess.mean(),delta=g.delta.mean(),ci_low=lo,ci_high=hi))
 summary=pd.DataFrame(summaries);summary.to_csv(OUT/'summary.csv',index=False)
 pp=[]
 for (scope,f),g in prop.groupby(['scope','feature']):
  lo,hi=ci(g,'high_minus_low');pp.append(dict(scope=scope,feature=f,n=len(g),difference=g.high_minus_low.mean(),ci_low=lo,ci_high=hi))
 ps=pd.DataFrame(pp);ps.to_csv(OUT/'property_summary.csv',index=False);a.groupby(['scope','variant','year']).agg(months=('delta','size'),delta=('delta','mean')).to_csv(OUT/'yearly.csv')
 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(figsize=(10,5),constrained_layout=True);names=['A_plus_participation','A_plus_diffuse_cap','A_plus_equal_lead']
 for j,scope in enumerate(['annual_pool','common10']):
  v=summary[summary.scope.eq(scope)].set_index('variant').reindex(names);ax.errorbar(np.arange(3)+j*.1,v.delta*100,yerr=[(v.delta-v.ci_low)*100,(v.ci_high-v.delta)*100],fmt='o',capsize=3,label=scope)
 ax.set_xticks(np.arange(3),['A+上涨参与度','A+非权重集中贡献','A+等权相对强势']);ax.axhline(0,color='grey');ax.set_ylabel('每月相对同池原A增量（百分点）');ax.set_title('历史行业内部结构代理｜非实际ETF持仓归因，未扣成本');ax.legend();fig.savefig(OUT/'industry_quality.png',dpi=150);plt.close(fig)
 lines=['# 高A来自共同上涨还是大市值拉动？','','本轮用历史申万一级行业成员作为ETF行业代理，按上月末成员冻结。当月末复权价/上月末复权价−1作为个股收益，权重为上月末流通市值占比。历史归属为当前下载的起止日期档案，非逐日历史版本库，不能完全排除分类修订。不是ETF真实成分与权重归因。',
 '', '参与度B_i=上涨个股数/有效个股数；等权收益EW=mean(r_j)；市值加权收益CW=Σw_jr_j；大市值溢价G=CW−EW；贡献集中度C=期初市值前5股票的Σmax(w_jr_j,0)/全行业Σmax(w_jr_j,0)。无正贡献时C缺失。C高仅说明大市值股票占正贡献多，不等于资金净流入或操纵。',
 '', '成员起始日期严格早于期初，结束日期空或晚于期初；冲突行业归属剔除，需≥20只有效且股数覆盖≥80%。不补价格、不用期末市值。该门槛为质量约束非收益优化，尚未做门槛敏感性。2020年1月缺上年末全市场端点而排除。',
 '', '只纳入明确可映射行业；消费、软件、证券等无足够精确的一级匹配者不强映射。主池至少6只ETF，所有候选都与同一个映射子池的原A前五比较，不能和原完整池收益直接比较。共同10行业对照经映射后进一步缩小，并非完整10只。',
 '', '候选分别将A百分位名次与参与度、−C、−G百分位名次等系数相加，独立测试，不择优组合；下一月开盘至末收盘、前五等权。未加入正式广度切换和倾斜配权。',
 '', '| 池 | 候选 | 月数 | 平均ETF数 | 相对原A增量 | 95%区间 |','|---|---|---:|---:|---:|---|']
 for q in summary.itertuples():lines.append(f'| {q.scope} | {q.variant} | {q.months} | {q.mean_pool_n:.1f} | {q.delta:+.2%} | [{q.ci_low:+.2%},{q.ci_high:+.2%}] |')
 lines+=['','## 原A前五内部对照','','每期取参与度最高2只减最低2只；另取C或G最低2只减最高2只，均为下一期收益差。未控制A值、行业差异和风险暴露。', '', '| 池 | 性质 | 月数 | 收益差 | 95%区间 |','|---|---|---:|---:|---|']
 for q in ps.itertuples():lines.append(f'| {q.scope} | {q.feature} | {q.n} | {q.difference:+.2%} | [{q.ci_low:+.2%},{q.ci_high:+.2%}] |')
 lines+=['','6日历月区块5000次，未作多重检验校正，重复旧历史非独立样本外。行业代理粗糙且池变小，需要实际历史成分权重进一步验证。个股期末缺报价可能带来选择偏差，已报告覆盖、未把停牌填为零；收益差不能解释为因果或资金目的。', '', '本轮是排序诊断，不是含交易成本/整手的账户回测，不报告账户夏普、年化、alpha/beta、回撤或换手。原实盘规则不变。', '', '[图表](industry_quality.png) · [映射覆盖](ETF_mapping_coverage.csv) · [逐月对照](paired_variants.csv) · [逐年结果](yearly.csv) · [行业内部数据](industry_internals.csv)']
 (OUT/'A与行业内部参与度.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(historical_start_members=True,start_cap_weights=True,adjusted_stock_endpoints=True,no_live_change=True,sector_rows=len(sector),ETF_month_pairs=len(a)//4,excluded_endpoint_months=len(audit)),indent=2));print(summary.to_string(index=False));print(ps.to_string(index=False))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
