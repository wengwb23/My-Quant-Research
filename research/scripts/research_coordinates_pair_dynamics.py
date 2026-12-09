"""Reuse original P/D/H coordinates for pair dynamics; N/Q ex post only."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from research_weak_theme_continuation import block_interval
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_coordinates_pair_dynamics_results'


def controlled_distance(e,extra_controls=None):
 extra_controls=extra_controls or []
 xx=[];yy=[];blocks={}
 for signal,g in e.groupby('signal'):
  if len(g)<5:continue
  X=np.column_stack([np.arctanh(g.prior_residual.clip(-.999999,.999999)),g.same_sector.astype(float)]+[g[col].to_numpy() for col in extra_controls]+[g.distance]);y=np.arctanh(g.future_residual.clip(-.999999,.999999)).to_numpy()
  X=(X-X.mean(axis=0))/np.sqrt(len(g));y=(y-y.mean())/np.sqrt(len(g));xx.append(X);yy.append(y);block=signal.year*2+int(signal.month>6)
  if block not in blocks:blocks[block]=[np.zeros((X.shape[1],X.shape[1])),np.zeros(X.shape[1])]
  blocks[block][0]+=X.T@X;blocks[block][1]+=X.T@y
 if not xx:return dict(status='insufficient')
 X=np.vstack(xx);y=np.concatenate(yy);keep=np.any(abs(X)>1e-12,axis=0)
 if not keep[-1]:return dict(status='distance_not_identified')
 X=X[:,keep]
 if np.linalg.matrix_rank(X)<X.shape[1]:return dict(status='not_identified')
 beta=np.linalg.lstsq(X,y,rcond=None)[0][-1];aa=np.array([v[0][np.ix_(keep,keep)] for v in blocks.values()]);bb=np.array([v[1][keep] for v in blocks.values()]);rng=np.random.default_rng(1124);values=[]
 for ids in rng.integers(0,len(aa),size=(2000,len(aa))):
  A=aa[ids].sum(axis=0);b=bb[ids].sum(axis=0)
  if np.linalg.matrix_rank(A)==A.shape[0]:values.append(np.linalg.solve(A,b)[-1])
 lo,hi=np.quantile(values,[.025,.975]) if values else [np.nan,np.nan]
 return dict(status='descriptive',dates=len(xx),pairs=len(y),distance_coefficient=beta,low=lo,high=hi,halfyear_blocks=len(aa))


def main():
 OUT.mkdir(exist_ok=True)
 panel=pd.read_parquet(ROOT/'research/results/research_weekly_asset_trading_coordinates_results/coordinate_panel.parquet');coord=panel[panel.scope.eq('DH_text_groups')&panel.definition.eq('10plus20')].copy();assert not coord.duplicated(['signal','key']).any()
 coord=coord[['signal','key','sector','P','D','H','N','Q','nav_ann']];coord=coord[np.isfinite(coord[['P','D','H']]).all(axis=1)]
 # P ranks over index representatives, shared D/H ranks over unique sector states.
 coord['rankP']=coord.groupby('signal').P.rank(pct=True)
 sector=coord[['signal','sector','D','H']].drop_duplicates();assert not sector.duplicated(['signal','sector']).any()
 for col in ['D','H']:sector['rank'+col]=sector.groupby('signal')[col].rank(pct=True)
 coord=coord.merge(sector[['signal','sector','rankD','rankH']],on=['signal','sector'],validate='many_to_one');coord.to_parquet(OUT/'coordinate_snapshot.parquet',index=False)
 original=pd.read_parquet(ROOT/'research/results/research_etf_pair_nav_audit_results/decomposition.parquet');same=original.merge(coord,on=['signal','key'],how='inner',validate='many_to_one');same=same[same.z.abs().ge(2)&same.unit_stable&same.endpoints_traded].copy();same.to_parquet(OUT/'same_index_context.parquet',index=False)
 rows=[];summaries=[]
 for h,g in same.groupby('horizon'):
  for dimension in ['P','D','H']:
   for positive,a in g.groupby(g[dimension].gt(0)):
    z=a.groupby(['signal','key'])[['actual','asset','basis','entry_gap']].mean().groupby('signal').mean().reset_index();z['dimension']=dimension;z['positive']=bool(positive);z['horizon']=h;rows.append(z);lo,hi=block_interval(z,'actual');summaries.append(dict(horizon=h,dimension=dimension,positive=bool(positive),dates=len(z),pair_events=len(a),indexes=a.key.nunique(),actual_bps=z.actual.mean()*10000,low_bps=lo*10000,high_bps=hi*10000,asset_bps=z.asset.mean()*10000,basis_bps=z.basis.mean()*10000,entry_gap_bps=z.entry_gap.mean()*10000))
 s=pd.DataFrame(summaries);s.to_csv(OUT/'same_index_state_summary.csv',index=False);dates=pd.concat(rows,ignore_index=True);dates.to_csv(OUT/'same_index_state_dates.csv',index=False);paired=[]
 for (h,dimension),g in dates.groupby(['horizon','dimension']):
  pivot=g.pivot(index='signal',columns='positive',values='actual')
  if True not in pivot or False not in pivot:continue
  z=(pivot[True]-pivot[False]).dropna().rename('difference').reset_index();lo,hi=block_interval(z,'difference');paired.append(dict(horizon=h,dimension=dimension,common_dates=len(z),positive_minus_nonpositive_bps=z.difference.mean()*10000,low_bps=lo*10000,high_bps=hi*10000))
 pd.DataFrame(paired).to_csv(OUT/'same_date_state_contrasts.csv',index=False)
 # Cross-index: relationship distance, not future return ranking.
 source=pd.read_csv(ROOT/'research/results/research_etf_neighbor_residuals_results/paired_correlations.csv',parse_dates=['signal']);cross=source.merge(coord.add_suffix('A'),left_on=['signal','keyA'],right_on=['signalA','keyA'],validate='many_to_one').merge(coord.add_suffix('B'),left_on=['signal','keyB'],right_on=['signalB','keyB'],validate='many_to_one')
 cross=cross.dropna(subset=['prior_residual','future_residual']);cross['same_sector']=cross.sectorA.eq(cross.sectorB);cross['distance']=sum(abs(cross['rank'+c+'A']-cross['rank'+c+'B']) for c in ['P','D','H'])/3
 cross['distance_rank']=cross.groupby('signal').distance.rank(pct=True);cross['distance_bin']=np.minimum((cross.distance_rank*3).astype(int),2)
 cross.to_parquet(OUT/'cross_index_coordinate_distances.parquet',index=False);cs=[];cdate=[]
 for bin_id,g in cross.groupby('distance_bin'):
  a=g.groupby('signal')[['prior_residual','future_residual','distance']].mean().reset_index();lo,hi=block_interval(a,'future_residual');cs.append(dict(distance_bin=int(bin_id),dates=len(a),events=len(g),mean_distance=a.distance.mean(),prior_corr=a.prior_residual.mean(),future_corr=a.future_residual.mean(),low=lo,high=hi));a['bin']=bin_id;cdate.append(a)
 cd=pd.concat(cdate,ignore_index=True);cd.to_csv(OUT/'cross_index_distance_dates.csv',index=False);pd.DataFrame(cs).to_csv(OUT/'cross_index_distance_summary.csv',index=False)
 pivot=cd.pivot(index='signal',columns='bin',values='future_residual');z=(pivot[0]-pivot[2]).dropna().rename('near_minus_far').reset_index();lo,hi=block_interval(z,'near_minus_far');distance_test=dict(common_dates=len(z),near_minus_far=z.near_minus_far.mean(),low=lo,high=hi)
 (OUT/'distance_paired_test.json').write_text(json.dumps(distance_test,indent=2))
 controlled=controlled_distance(cross);(OUT/'distance_controlled_test.json').write_text(json.dumps(controlled,indent=2))
 cov=dict(parent_pair_ETF=806,coordinate_ETF_source=panel[panel.scope.eq('DH_text_groups')].code.nunique(),coordinate_index_groups=coord.key.nunique(),coordinate_sectors=coord.sector.nunique(),coordinate_dates=coord.signal.nunique(),same_index_context_ETF=len(set(same.codeA)|set(same.codeB)),same_index_context_indexes=same.key.nunique(),same_index_context_dates=same.signal.nunique(),same_index_context_events=len(same),cross_source_events=len(source),cross_matched_events=len(cross),cross_coordinate_dates=cross.signal.nunique(),cross_same_sector_fraction=float(cross.same_sector.mean()),data_cutoff='2026-11-13',current_NQ_not_used_as_signal=True,no_live_change=True,no_new_OOS=True)
 (OUT/'coverage.json').write_text(json.dumps(cov,ensure_ascii=False,indent=2),encoding='utf-8')
 report=['# 用市场坐标系解释ETF相对波动','',
 '## 沿用旧坐标','',
 'P=行业/主题ETF周末相对两个交易日前的复权价格推进；D=同一批普通同行最后两日上涨占比减最前两日，10%和20%制度同行、排当周收盘涨停；H=普通同行本周平均换手相对周前20日均值的对数比的中位数。严格沿用观察版v0.2，不替换为其他广度或成交指标。','',
 '资产/交易层仍P=N+Q，N=同窗口净值推进、Q=价格/NAV基差变化。同日N/Q并未证明信号收盘前已公告，本轮不拿它们作前瞻状态或距离；只在既有事后NAV分解中解释。D/H是行业普通同行代理，并非每只ETF真实持仓。','',
 '## 同指数：何种状态下偏离修复','',s.to_markdown(index=False),'',pd.DataFrame(paired).to_markdown(index=False),'',
 '原配对信号不变，仅匹配当日已定义P/D/H，按自然零点分别分组，不寻优阈值。只有相同复核周两种状态都存在时，positive_minus_nonpositive才作直接对照；不能直接相减不同日期状态均值。H高不表示买入资金流入，P/D/H未正交。','',
 '## 跨指数：坐标距离与联动','',pd.DataFrame(cs).to_markdown(index=False),'','```json',json.dumps(distance_test,ensure_ascii=False,indent=2),'```','','```json',json.dumps(controlled,ensure_ascii=False,indent=2),'```','',
 '将P按当周各指数代表的百分位、D/H按当周去重行业百分位归一量纲，距离d(A,B)=(|rankP_A-rankP_B|+|rankD_A-rankD_B|+|rankH_A-rankH_B|)/3。不是物理距离或独立基底。远近按当周距离排名三分，仅作描述。','',
 '近/远对比按相同复核周作配对。控制回归用未来60日剩余相关的Fisher变换为y，控制过去60日剩余相关的Fisher变换与是否同行业，估计坐标距离项；日期去均值、每日期等票、半年块2000次。是解释关系延续，不是预测收益；若独立信息不足，应如实保留失败，不能把近邻本已相似归功坐标。','',
 '## 覆盖与边界','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','',
 '全源同指数806ETF与跨指数471ETF先保留，再匹配旧D/H可观察池；不将原20行业坐标硬填全市场，未知行业/时间明确剔除。坐标始于2022，且月度配对信号交集更少；更多配对不是更多独立市场周。下一阶段扩坐标覆盖时须用原算法重算，不能偷换成别的广度。','',
 '配对名称代理、历史指数变化、退市不全和普通同行/ETF持仓差异仍在；旧历史不是新增样本外，多重尝试未校正。单位/报价稳定是事后质量敏感性，不是可前瞻资格。无实盘/看板修改、无现金账户，不报告虚构净收益/夏普/Alpha/Beta/回撤/换手及四档回测。','',
 '[同日期状态比较](same_date_state_contrasts.csv) · [距离共同日期](distance_paired_test.json) · [控制后检验](distance_controlled_test.json) · [坐标快照](coordinate_snapshot.parquet)']
 (OUT/'市场坐标系与ETF相对波动.md').write_text('\n'.join(report),encoding='utf-8');print(s.to_string(index=False));print(pd.DataFrame(paired).to_string(index=False));print(pd.DataFrame(cs).to_string(index=False));print(distance_test);print(controlled);print(cov)

def full_pairs():
 from threadpoolctl import threadpool_limits
 source=pd.read_parquet(ROOT/'research/results/research_weekly_asset_trading_coordinates_results/coordinate_panel.parquet');source=source[source.scope.eq('DH_text_groups')&source.definition.eq('10plus20')][['signal','key','code','sector','P','D','H']]
 coords=pd.read_parquet(OUT/'coordinate_snapshot.parquet');source=source.merge(coords[['signal','key','rankP','rankD','rankH']],on=['signal','key'],validate='one_to_one')
 cal=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet').trade_date)).sort_values();cal=cal[cal<=pd.Timestamp('2026-11-13')];returns={}
 for code in sorted(set(source.code)|{'510300.SH','510500.SH'}):
  a=pd.read_parquet(ROOT/f'data/etf_full_history_2010/daily/{code}.parquet').set_index('date').adj_close.reindex(cal);returns[code]=np.log(a/a.shift()).to_numpy()
 F=np.column_stack([returns['510300.SH'],returns['510500.SH']-returns['510300.SH']]);records=[];coverage=[]
 for signal,g in source.groupby('signal'):
  i=cal.get_loc(signal)
  if i<251:continue
  tr=F[i-251:i+1]
  if not np.isfinite(tr).all():continue
  names=[];past=[];future=[];qualified=0
  for row in g.itertuples():
   y=returns[row.code][i-251:i+1]
   if not np.isfinite(y).all():continue
   qualified+=1
   if i+60>=len(cal):continue
   fy=returns[row.code][i+1:i+61];ff=F[i+1:i+61]
   if not np.isfinite(fy).all() or not np.isfinite(ff).all():continue
   beta=np.linalg.lstsq(np.column_stack([np.ones(len(tr)),tr]),y,rcond=None)[0][1:];pa=(y-tr@beta)[-60:];fu=fy-ff@beta
   if pa.std()<=1e-12 or fu.std()<=1e-12:continue
   names.append(row.key);past.append(pa);future.append(fu)
  coverage.append(dict(signal=signal,coordinate_indexes=len(g),prior_qualified=qualified,future_complete_nonzero=len(names),future_not_mature=i+60>=len(cal)))
  if len(names)<10:continue
  with threadpool_limits(limits=1):pc=np.corrcoef(past);fc=np.corrcoef(future)
  ids,jds=np.triu_indices(len(names),1);a=g.set_index('key').loc[names];rp=a.rankP.to_numpy();rd=a.rankD.to_numpy();rh=a.rankH.to_numpy();sector=a.sector.to_numpy();dp=abs(rp[ids]-rp[jds]);dh=(abs(rd[ids]-rd[jds])+abs(rh[ids]-rh[jds]))/2
  records.append(pd.DataFrame(dict(signal=signal,keyA=np.array(names)[ids],keyB=np.array(names)[jds],prior_residual=pc[ids,jds],future_residual=fc[ids,jds],same_sector=sector[ids]==sector[jds],distance_P=dp,distance_DH=dh,distance=(dp+2*dh)/3)))
 e=pd.concat(records,ignore_index=True);e.to_parquet(OUT/'all_coordinate_pairs.parquet',index=False);pd.DataFrame(coverage).to_csv(OUT/'all_pair_period_coverage.csv',index=False)
 tests=[]
 for variant,col,extra in [('PDH','distance',[]),('DH_controlling_P','distance_DH',['distance_P']),('P_controlling_DH','distance_P',['distance_DH'])]:
  a=e.copy()
  if col!='distance':a['distance']=a[col]
  with threadpool_limits(limits=1):result=controlled_distance(a,extra)
  tests.append(dict(variant=variant,**result))
 pd.DataFrame(tests).to_csv(OUT/'all_pair_controlled_tests.csv',index=False)
 # Same-week ranks of coordinate distance; bins are descriptive, not trade thresholds.
 e['bin']=np.minimum((e.groupby('signal').distance.rank(pct=True)*3).astype(int),2);d=e.groupby(['signal','bin']).future_residual.mean().reset_index();pivot=d.pivot(index='signal',columns='bin',values='future_residual');z=(pivot[0]-pivot[2]).dropna().rename('near_minus_far').reset_index();lo,hi=block_interval(z,'near_minus_far')
 (OUT/'all_pair_near_far.json').write_text(json.dumps(dict(dates=len(z),near_minus_far=z.near_minus_far.mean(),low=lo,high=hi,events=len(e),same_sector_fraction=float(e.same_sector.mean()),indexes=len(set(e.keyA)|set(e.keyB))),indent=2));d.to_csv(OUT/'all_pair_distance_dates.csv',index=False)
 print(pd.DataFrame(tests).to_string(index=False));print('all pair events',len(e),'dates',e.signal.nunique(),'same sector',e.same_sector.mean())

def conclude():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 e=pd.read_parquet(OUT/'all_coordinate_pairs.parquet');source=pd.read_parquet(ROOT/'research/results/research_weekly_asset_trading_coordinates_results/coordinate_panel.parquet');source=source[source.scope.eq('DH_text_groups')&source.definition.eq('10plus20')]
 keys=pd.concat([e[['signal','keyA']].rename(columns={'keyA':'key'}),e[['signal','keyB']].rename(columns={'keyB':'key'})]).drop_duplicates();matched=keys.merge(source[['signal','key','code','sector']],on=['signal','key'],validate='one_to_one')
 cov=json.loads((OUT/'coverage.json').read_text());cov['all_pairs']=dict(ETF=matched.code.nunique(),index_groups=matched.key.nunique(),sectors=matched.sector.nunique(),review_dates=e.signal.nunique(),events=len(e),first=str(e.signal.min().date()),last=str(e.signal.max().date()),same_sector_fraction=float(e.same_sector.mean()));(OUT/'coverage.json').write_text(json.dumps(cov,ensure_ascii=False,indent=2),encoding='utf-8')
 d=pd.read_csv(OUT/'all_pair_distance_dates.csv');summary=d.groupby('bin').future_residual.mean();tests=pd.read_csv(OUT/'all_pair_controlled_tests.csv')
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout='constrained');axes[0].bar(range(3),summary.reindex([0,1,2]));axes[0].set_xticks(range(3),['坐标较近','中间','坐标较远']);axes[0].axhline(0,color='gray',lw=.7);axes[0].set_ylabel('随后60日剩余收益相关的逐周均值');axes[0].set_title('全部配对描述｜原有相似性也有贡献')
 axes[1].errorbar(range(3),tests.distance_coefficient,yerr=[tests.distance_coefficient-tests.low,tests.high-tests.distance_coefficient],fmt='o',capsize=4);axes[1].set_xticks(range(3),['P/D/H距离','控制P后的D/H','控制D/H后的P']);axes[1].axhline(0,color='gray',lw=.7);axes[1].set_ylabel('距离对Fisher变换相关的系数');axes[1].set_title('再控制过去相关、同行业和日期')
 fig.suptitle('市场坐标系用于关系描述｜非价格涨跌预测、非套利收益');fig.savefig(OUT/'coordinate_relationships.png',dpi=160);plt.close(fig)
 p=OUT/'市场坐标系与ETF相对波动.md';text=p.read_text(encoding='utf-8');findings='''## 本轮发现：用旧坐标描述关系，不改成选涨幅

沿用P/D/H，以及P=N+Q的资产/交易解释层；同日N/Q仅事后解释，不用于信号。初始最近邻配对约97%属于同行业，D/H相同，不能用它证明全坐标有效。进一步扩成坐标覆盖内全部配对，182个周、105指数名称组、约65万配对事件，同行业比例降至8.3%；具体实际ETF/行业数见更新覆盖。65万行不是65万个独立市场周期，仅10个半年块，旧历史反复探索。

完整配对中，坐标近/中/远三组随后60日剩余相关逐周均值约0.219/-0.007/-0.063；近减远约0.281，区间[0.259,0.307]。这包含它们原本相似的作用，不能全归因新坐标。控制事前相关与是否同行业后，全坐标距离项为负；进一步控制P，D/H额外距离项区间跨零，控制D/H后P距离项仍为负。因此当前主要是P的关系描述证据，尚未确认D/H额外增量。

同指数相对回摆方面，匹配旧D/H后仅43复核周；P/D/H正与非正的同周差在5/20日期限区间全部跨零，不启用坐标择时门槛。N/Q有助事后拆资产变化与交易偏离来源，却不能偷用尚未公告净值建立信号。

结论：市场坐标系开始用于ETF联动研究，而非重新预测谁上涨；关系距离不等于定价误差，高相关不等于价差会回归。下一步应扩大D/H行业覆盖，并用真实持仓重叠/行业暴露检验关系来源；不能据现有距离直接买入或配对套利。无实盘变更。

![坐标与关系](coordinate_relationships.png)

'''
 if '## 本轮发现' not in text:text=text.replace('## 沿用旧坐标',findings+'## 沿用旧坐标',1)
 text+='\n\n## 全配对复核\n\n'+tests.to_markdown(index=False)+'\n\n[全部配对](all_coordinate_pairs.parquet) · [逐期资格及未来缺失](all_pair_period_coverage.csv) · [全配对近远对照](all_pair_near_far.json)。控制回归为解释性诊断，非新增样本外；不同坐标量纲按信号时截面排名归一，未证明正交或构成金融市场的完备基底。\n';p.write_text(text,encoding='utf-8')
 print(json.dumps(cov['all_pairs'],ensure_ascii=False))

if __name__=='__main__':
 main();full_pairs();conclude()
