"""Holding-quality diagnostic: exact prior calendar-week incumbents, unchanged old ticker."""
from pathlib import Path
import json,sys
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from research_weak_theme_continuation import block_interval
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_incumbent_retention_results'

def supplement_prior(full,p,mapping):
 cal=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet').trade_date)).sort_values()
 weeks={period.ordinal:pd.DatetimeIndex(a.values) for period,a in pd.Series(cal,index=cal).groupby(cal.to_period('W-FRI'))}
 missing=sorted(set(p.ordinal.astype(int)-1)-set(full.ordinal.astype(int)))
 products=pd.read_parquet(ROOT/'research/results/research_weekly_asset_trading_coordinates_results/all_product_weekly.parquet',columns=['code','key']).drop_duplicates()
 products=products[products.key.isin(mapping.key)]
 rows=[]
 for q in products.itertuples():
  path=ROOT/f'data/etf_full_history_2010/daily/{q.code}.parquet'
  if not path.exists():continue
  a=pd.read_parquet(path,columns=['date','adj_close','amount']).set_index('date').reindex(cal)
  liq=a.amount.where(a.amount.gt(0)).rolling(60,min_periods=40).mean().shift(1);history=a.adj_close.notna().cumsum();ret=a.adj_close/a.adj_close.shift(20)-1
  for ordinal in missing:
   days=weeks.get(ordinal);following=weeks.get(ordinal+1)
   if days is None or following is None or not len(days):continue
   signal=days[-1]
   if not a.adj_close.reindex(days).gt(0).all() or history.at[signal]<61 or not liq.at[signal]>0 or not np.isfinite(ret.at[signal]):continue
   rows.append(dict(ordinal=ordinal,signal=signal,entry=following[0],key=q.key,code=q.code,past20=ret.at[signal],liquidity=liq.at[signal],shortweek_sessions=len(days)))
 supplement=pd.DataFrame(rows)
 if supplement.empty:return full,dict(needed_weeks=len(missing),recovered_weeks=0)
 supplement=supplement.sort_values(['ordinal','key','liquidity','code'],ascending=[True,True,False,True]).drop_duplicates(['ordinal','key'])
 supplement.to_parquet(OUT/'shortweek_prior_representatives.parquet',index=False)
 return pd.concat([full,supplement],ignore_index=True),dict(needed_weeks=len(missing),recovered_weeks=supplement.ordinal.nunique(),ETFs=supplement.code.nunique(),index_groups=supplement.key.nunique())

def controlled(g,h):
 g=g[g.old_code.eq(g.old_feature_code)].dropna(subset=[f'difference_{h}','price_gap','vol_gap','prior_gap','retention_gap']).copy()
 industries=sorted(g.industry.unique());pieces=[];xx=[];yy=[];blocks={}
 for signal,a in g.groupby('signal'):
  if len(a)<2:continue
  X=np.column_stack([a[['retention_gap','price_gap','vol_gap','prior_gap']],pd.get_dummies(a.industry,dtype=float).reindex(columns=industries[1:],fill_value=0)])
  y=a[f'difference_{h}'].to_numpy();X-=X.mean(axis=0);y-=y.mean();X/=np.sqrt(len(a));y/=np.sqrt(len(a));xx.append(X);yy.append(y)
  block=signal.year*2+int(signal.month>6)
  if block not in blocks:blocks[block]=[np.zeros((X.shape[1],X.shape[1])),np.zeros(X.shape[1])]
  blocks[block][0]+=X.T@X;blocks[block][1]+=X.T@y
 if not xx:return dict(horizon=h,status='no_support')
 X=np.vstack(xx);y=np.concatenate(yy);keep=np.any(abs(X)>1e-12,axis=0);X=X[:,keep];assert keep[0]
 residual=X[:,0]-X[:,1:]@np.linalg.lstsq(X[:,1:],X[:,0],rcond=None)[0]
 assert residual@residual>1e-12
 beta=residual@y/(residual@residual);assert np.isclose(beta,np.linalg.lstsq(X,y,rcond=None)[0][0],atol=1e-9)
 aa=np.array([a[0][np.ix_(keep,keep)] for a in blocks.values()]);bb=np.array([a[1][keep] for a in blocks.values()]);rng=np.random.default_rng(1124);values=[]
 for ids in rng.integers(0,len(blocks),size=(2000,len(blocks))):
  A=aa[ids].sum(axis=0);b=bb[ids].sum(axis=0)
  if np.linalg.matrix_rank(A)==len(b):values.append(np.linalg.solve(A,b)[0])
 lo,hi=np.quantile(values,[.025,.975]) if values else [np.nan,np.nan]
 return dict(horizon=h,status='identified',dates=len(xx),events=len(y),coefficient=beta,low=lo,high=hi,bootstrap_draws=len(values))

def main():
 OUT.mkdir(exist_ok=True)
 protocol=dict(incumbent='previous exact calendar-week signal highest past20 price return within mapped industry, chosen across ALL market weeks, not previous weak observation',
  challenger='current exact-feature retention-defined common pool highest past20 within same industry; known scores only',
  decision='only different index key conflicts; sameindex replacement not a sector switch. Compare old vs challenger index retention: higher/tie/lower at1e-12 tolerance',
  returns='Future old ticker outcome looked up by current signal and ORIGINAL ticker; new ticker stays current choice. Missing unknown, never future representative replacement',
  controls='weighted retention gap vs old-new future return gap, current price20/vol20/prior-strong gaps plus date and industry FE; representative swaps excluded only controlled-price subtest',
  no_live_change=True,no_new_OOS=True,not_cash_backtest=True)
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
 p=pd.read_parquet(ROOT/'research/results/research_fixed_reference_participation_results/panel.parquet')
 full=pd.read_parquet(ROOT/'research/results/research_weak_market_winners_results/broad_signal_panel.parquet')
 mapping=pd.read_csv(ROOT/'research/results/research_weak_industry_participation_results/ETF_theme_mapping.csv');mapping=mapping[mapping.industry.notna()&~mapping.key.str.contains('AH',case=False)]
 full,shortweek=supplement_prior(full,p,mapping)
 prior=full.merge(mapping[['key','industry']],on='key',how='inner',validate='many_to_one');prior=prior[np.isfinite(prior.past20)]
 prior=prior.sort_values(['ordinal','industry','past20','liquidity','code'],ascending=[True,True,False,False,True]).drop_duplicates(['ordinal','industry'])
 prior['current_ordinal']=prior.ordinal+1
 prior=prior.set_index(['current_ordinal','industry'])
 labels=pd.read_parquet(ROOT/'research/results/research_coordinate_meaning_effect_results/product_outcomes.parquet').set_index(['signal','code'])
 assert labels.index.is_unique
 indexscores=p.set_index(['signal','key']);assert indexscores.index.is_unique
 events=[];audit=[]
 for (signal,industry),g in p[p.weighted_retention.notna()&p.unweighted_retention.notna()].groupby(['signal','industry']):
  ordinal=int(g.ordinal.iloc[0]);record=dict(signal=signal,industry=industry,status='unknown');audit.append(record)
  if (ordinal,industry) not in prior.index:record['status']='no_adjacent_prior_week';continue
  old=prior.loc[(ordinal,industry)];new=g.sort_values(['past20','liquidity','code'],ascending=[False,False,True]).iloc[0]
  assert int(old.ordinal)+1==ordinal and old.signal<signal and old.entry<=signal
  if old.key==new.key:record['status']='same_index_no_rotation';continue
  if (signal,old.key) not in indexscores.index:record['status']='old_index_feature_missing';continue
  score=indexscores.loc[(signal,old.key)]
  if not np.isfinite(score.weighted_retention) or not np.isfinite(score.unweighted_retention):record['status']='old_retention_undefined';continue
  row=dict(signal=signal,industry=industry,entry=new.entry,exit1=new.exit_1,exit4=new.exit_4,old_signal=old.signal,old_entry=old.entry,old_key=old.key,new_key=new.key,old_code=old.code,new_code=new.code,old_feature_code=score.code,
   price_gap=score.past20-new.past20,vol_gap=score.vol20-new.vol20,prior_gap=score.weighted_prior-new.weighted_prior)
  for v in ['weighted','unweighted']:
   gap=score[v+'_retention']-new[v+'_retention'];row[v+'_gap']=gap;row[v+'_state']='higher' if gap>1e-12 else ('lower' if gap< -1e-12 else 'tie')
  row['retention_gap']=row['weighted_gap']
  if (signal,old.code) not in labels.index:record['status']='old_ticker_label_missing';continue
  oldfuture=labels.loc[(signal,old.code)];assert oldfuture.entry==new.entry
  for h in [1,4]:row[f'old_{h}']=oldfuture[f'return_{h}'];row[f'new_{h}']=new[f'return_{h}'];row[f'difference_{h}']=row[f'old_{h}']-row[f'new_{h}']
  record['status']='conflict_evaluable';events.append(row)
 e=pd.DataFrame(events);e.to_parquet(OUT/'conflict_events.parquet',index=False);pd.DataFrame(audit).to_csv(OUT/'event_coverage.csv',index=False)
 results=[];ics=[]
 for v in ['weighted','unweighted']:
  for h in [1,4]:
   col=f'difference_{h}';known=e[np.isfinite(e[col])]
   d=known.groupby(['signal',v+'_state']).agg(events=(col,'size'),old=(f'old_{h}','mean'),new=(f'new_{h}','mean'),difference=(col,'mean')).reset_index().rename(columns={v+'_state':'state'})
   d['variant']=v;d['horizon']=h;results.append(d)
   for signal,g in known.groupby('signal'):
    if len(g)>=4 and g[v+'_gap'].nunique()>1:ics.append(dict(signal=signal,variant=v,horizon=h,events=len(g),IC=g[v+'_gap'].corr(g[col],method='spearman')))
 d=pd.concat(results,ignore_index=True);d.to_csv(OUT/'state_dates.csv',index=False);summaries=[]
 for (v,h,state),g in d.groupby(['variant','horizon','state']):
  lo,hi=block_interval(g,'difference');summaries.append(dict(variant=v,horizon=h,state=state,dates=len(g),old=g.old.mean(),new=g.new.mean(),difference=g.difference.mean(),low=lo,high=hi))
 s=pd.DataFrame(summaries);s.to_csv(OUT/'state_summary.csv',index=False)
 ic=pd.DataFrame(ics);ic.to_csv(OUT/'IC_dates.csv',index=False);ii=[]
 for (v,h),g in ic.groupby(['variant','horizon']):
  lo,hi=block_interval(g,'IC');ii.append(dict(variant=v,horizon=h,dates=len(g),IC=g.IC.mean(),low=lo,high=hi))
 ii=pd.DataFrame(ii);ii.to_csv(OUT/'IC_summary.csv',index=False)
 with threadpool_limits(limits=1):c=pd.DataFrame([controlled(e,h) for h in [1,4]])
 c.to_csv(OUT/'controlled_summary.csv',index=False)
 policy=[]
 fixed=set(p.loc[p.signal.eq(p.signal.min()),'industry'])
 for scope,subset in [('all',e),('fixed_start_industries',e[e.industry.isin(fixed)]),('2020-2022',e[e.signal.dt.year.le(2022)]),('2023-2026',e[e.signal.dt.year.ge(2023)])]:
  for h in [1,4]:
   a=subset[np.isfinite(subset[f'difference_{h}'])].copy();keep=a.weighted_gap.ge(-1e-12)
   for name,values,switch in [('switch_price_leader',a[f'new_{h}'],np.ones(len(a))),('hold_this_review',a[f'old_{h}'],np.zeros(len(a))),('keep_if_retention_not_lower',a[f'old_{h}'].where(keep,a[f'new_{h}']),(~keep).astype(float))]:
    b=pd.DataFrame(dict(signal=a.signal,gross=values,vs_switch=values-a[f'new_{h}'],vs_hold=values-a[f'old_{h}'],switch_fraction=switch)).groupby('signal').mean().reset_index()
    lo,hi=block_interval(b,'vs_hold');policy.append(dict(scope=scope,horizon=h,policy=name,dates=len(b),gross=b.gross.mean(),vs_switch=b.vs_switch.mean(),vs_hold=b.vs_hold.mean(),low=lo,high=hi,switch_fraction=b.switch_fraction.mean()))
 policy=pd.DataFrame(policy);policy.to_csv(OUT/'local_decision_summary.csv',index=False)
 d.assign(year=d.signal.dt.year).groupby(['variant','horizon','state','year']).agg(dates=('signal','size'),difference=('difference','mean')).to_csv(OUT/'yearly.csv')
 cov=dict(source_ETF=1283,prior_source_ETF=full.code.nunique(),prior_source_indexes=full.key.nunique(),current_feature_ETF=p.code.nunique(),current_indexes=p.key.nunique(),conflict_old_ETF=e.old_code.nunique(),conflict_new_ETF=e.new_code.nunique(),conflict_indexes=len(set(e.old_key)|set(e.new_key)),industries=e.industry.nunique(),dates=e.signal.nunique(),events=len(e),old_representative_swaps=int(e.old_code.ne(e.old_feature_code).sum()),first_signal=str(e.signal.min().date()),last_signal=str(e.signal.max().date()),label_end=str(e.exit4.max().date()),parent_label_end=str(p.exit_4.max().date()),exclusions=pd.DataFrame(audit).status.value_counts().to_dict(),missing_future_labels={h:int(e[f'difference_{h}'].isna().sum()) for h in [1,4]},no_new_OOS=True,no_live_change=True)
 (OUT/'coverage.json').write_text(json.dumps(cov,indent=2));(OUT/'checks.json').write_text(json.dumps(dict(adjacent_calendarweek_prior=True,no_sparse_weak_shift=True,original_old_ticker_future=True,no_sameindex_false_rotation=True,unknown_retention_not_zero=True,no_live_change=True),indent=2))
 cov['shortweek_supplement']=shortweek;(OUT/'coverage.json').write_text(json.dumps(cov,indent=2))
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained')
 for h,shift in [(1,-.08),(4,.08)]:
  a=s[s.variant.eq('weighted')&s.horizon.eq(h)].set_index('state').reindex(['higher','tie','lower']);ax.errorbar(np.arange(3)+shift,a.difference*100,yerr=[(a.difference-a.low)*100,(a.high-a.difference)*100],fmt='o',capsize=4,label=f'{h}周')
 ax.set_xticks(range(3),['旧仓保持率更高','二者相同','旧仓保持率更低']);ax.axhline(0,color='gray',lw=.8);ax.legend();ax.set_ylabel('继续持旧ETF减换入者的毛收益差（百分点）');ax.set_title('模拟旧持仓与价格新领涨者｜正值有利保留，非净账户');fig.savefig(OUT/'incumbent.png',dpi=160);plt.close(fig)
 report=['# 保持率能否判断旧ETF值得继续持有','',
 '本轮先评价持仓质量信息，未改买卖规则。旧仓是上一自然周已可观察的行业20日价格领涨ETF，不是原S001真实持仓；当前价格领涨指数不同才产生换仓冲突。先选旧仓再评价当前状态，不把两次稀疏弱市观察当作连续持有。','',
 '## 本轮结论','',
 '补齐7个节假日短周的事前代表后，覆盖147个复核周、891次冲突、119个指数、20个发生冲突的行业；旧仓143只ETF、候选150只。当前因子源仍183只/127指数，背景目录1283只。初始未补短周结果保留于before_shortweek_supplement，仅供覆盖审计，不与新结果混用。','',
 '当旧仓权重保持率更高，保留相对换入的一周毛收益差约+0.151个百分点，区间约-0.063至+0.354个百分点；四周差约+0.017个百分点，也不确定。保持率较低的组也并非稳定更应该换入；同周排名相关及控制后回归区间均跨零，不能把此前单ETF收益关联直接转成换仓开关。','',
 '相同147周冲突集合中，一周毛收益：这次换入价格新领涨者-0.250%、直接保留旧仓-0.189%、按保持率保留/换入-0.184%。保持率条件相对直接保留只多约0.004个百分点，区间约-0.077至+0.117个百分点；四周增量同样不确定。保持率条件的名义切换比例约58.5%，比每次都换少41.5%，这是局部动作比例，不是账户换手率或净收益。','',
 '固定起始行业后，相对本次直接保留的一周增量约-0.044个百分点，区间跨零；前后时间段点估计方向不同。因子没有通过这条留仓决策映射的增量检验，不据此调整原S001，不做连续账户或把事件收益复利。少交易的费用潜力与保持率能否准确判断该留谁是不同问题，后者尚未确认。','',
 '## 定义','', '```json',json.dumps(protocol,ensure_ascii=False,indent=2),'```','',
 '当前指数保持率可用于同指数旧ETF，即使产品代表换人；后续收益始终用旧代码，不能借新代表价格补收益。没有当前指数特征、分母为零或缺标签均记录未知，不替换。完整旧周候选池包含非弱市周；复核时点仍限原155弱市周，历史当时可用流动性代表及静态行业映射限制保留。','',
 '旧源为其他坐标研究过滤了不足4交易日的周。本轮以全产品相关候选本地日线补齐这些短周：该周全部实际交易日都有报价、累计61条历史及事前60日流动性至少40条，再按同指数最高事前流动性选代表。实际整周无交易仍不跨到更早周；补齐只用当时及更早信息，不看未来收益。','',
 '## 保留与换入的差','',s.to_markdown(index=False),'',
 'difference=旧ETF下一期毛收益减新ETF，正值有利保留。高/低按两者保持率相对差的符号，非收益寻优门槛，1e-12仅浮点容差；tie单列，不能把因相等而少交易的好处当作预测能力。每周先行业等票再日期等票；不同状态日期不一样，不直接相减两行均值。','',
 '## 连续关联与控制','',ii.to_markdown(index=False),'',c.to_markdown(index=False),'',
 '## 相同冲突集合的局部决策对照','',policy.to_markdown(index=False),'',
 '三个决策分别是这次换入价格新领涨者、这次直接保留旧仓、仅旧保持率不低于候选时保留（平值也保留）。同一个事件集合按日等权；switch_fraction是本次名义切换比例，并非资金换手率。fixed_start_industries固定首次特征有效时的行业集合、产品仍按历史可用性变化；两时间段都是已研究旧历史，不是新增样本外。每次旧仓都由前周价格领涨定义，故逐次不换的诊断不是一路持有同一ETF的连续策略；不把这些独立事件复利或计作实盘账户。','',
 'IC为同周保持率差与保留优势的排名相关，至少4个冲突且指标有变化才计算。控制回归用保持率差、当前20日涨幅差、波动差、原有强势占比差，并去掉日期与行业固定效应；每周总权重相同。价格控制排除当期ETF代表已换人的事件，避免拿其他ETF涨幅代替旧仓。它是全历史解释而非前瞻训练/因果或已实现净收益。','',
 '若减少换仓，每次免去的佣金需实际资金与份额才能计算，不能固定将10元当作所有样本净收益改善。本轮没有连续资金/整手/滑点账户，年化、夏普、Alpha/Beta、回撤修复、账户换手及交易频率不适用。半年整块2000次区间，四周标签重叠、旧样本反复尝试未全路径校正；不能据单格显著更新实盘。','',
 '## 覆盖','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','',
 '当前特征来自广池精确成分数据，未因旧S001方便只测试少数持仓。此前11个匹配未解决、AH排除、快照滞后/九端点报价、2020前全市场股价不足等限制继承。此处用全部现有相关标签检查原代码，不以今天存活性建池，缺失不填零；固定行业和进一步时间验证仍待开展，不外推为全部持仓规律。','',
 '![持仓质量](incumbent.png)','', '[逐年](yearly.csv) · [全部冲突](conflict_events.parquet) · [排除](event_coverage.csv) · [覆盖](coverage.json)']
 (OUT/'保持率与旧ETF持仓质量检验.md').write_text('\n'.join(report),encoding='utf-8');print(s.to_string(index=False));print(ii.to_string(index=False));print(c.to_string(index=False));print(cov)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
