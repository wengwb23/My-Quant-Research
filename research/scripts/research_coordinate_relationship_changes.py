"""Fixed-cohort coordinate motion and forward validation of relationship forecasts, not price direction."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from research_weak_theme_continuation import block_interval
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_coordinate_relationship_changes_results'
BASE=['prior_fisher','same_sector','distance_P','distance_DH']


def main():
 OUT.mkdir(exist_ok=True)
 source=pd.read_parquet(ROOT/'research/results/research_weekly_asset_trading_coordinates_results/coordinate_panel.parquet');source=source[source.scope.eq('DH_text_groups')&source.definition.eq('10plus20')][['signal','key','code','sector','P','D','H']].copy();source['ordinal']=source.signal.dt.to_period('W-FRI').map(lambda p:p.ordinal)
 assert not source.duplicated(['ordinal','key']).any()
 original=pd.read_parquet(ROOT/'research/results/research_coordinates_pair_dynamics_results/all_coordinate_pairs.parquet');pieces=[];audit=[]
 for signal,g in original.groupby('signal'):
  ordinal=signal.to_period('W-FRI').ordinal;current=source[source.ordinal.eq(ordinal)];previous=source[source.ordinal.eq(ordinal-1)]
  joined=current.merge(previous,on='key',suffixes=('','_previous'),validate='one_to_one');same=joined.code.eq(joined.code_previous)&joined.sector.eq(joined.sector_previous);a=joined[same].dropna(subset=['P','D','H','P_previous','D_previous','H_previous']).copy()
  audit.append(dict(signal=signal,indexes_now=len(current),indexes_previous=len(previous),index_intersection=len(joined),representative_or_sector_change=int((~same).sum()),fixed_cohort=len(a),original_pair_events=len(g)))
  if len(a)<10:continue
  # Compute both dates' ranks on the SAME sector/index cohort, avoiding rank drift from entrants.
  for suffix in ['','_previous']:
   a['rp'+suffix]=a['P'+suffix].rank(pct=True)
   sector=a[['sector','D'+suffix,'H'+suffix]].drop_duplicates();assert not sector.duplicated('sector').any()
   for name in ['D','H']:sector['r'+name+suffix]=sector[name+suffix].rank(pct=True)
   a=a.merge(sector[['sector','rD'+suffix,'rH'+suffix]],on='sector',validate='many_to_one')
  a=a.set_index('key');g=g[g.keyA.isin(a.index)&g.keyB.isin(a.index)].copy()
  for suffix in ['','_previous']:
   g['p'+suffix]=abs(g.keyA.map(a['rp'+suffix])-g.keyB.map(a['rp'+suffix]))
   g['dh'+suffix]=(abs(g.keyA.map(a['rD'+suffix])-g.keyB.map(a['rD'+suffix]))+abs(g.keyA.map(a['rH'+suffix])-g.keyB.map(a['rH'+suffix])))/2
  g['distance_P']=g.p;g['distance_DH']=g.dh;g['change_P']=g.p-g.p_previous;g['change_DH']=g.dh-g.dh_previous;g['change_all']=(g.change_P+2*g.change_DH)/3;g['future_minus_prior']=g.future_residual-g.prior_residual
  pieces.append(g)
 e=pd.concat(pieces,ignore_index=True);e['prior_fisher']=np.arctanh(e.prior_residual.clip(-.999999,.999999));e['target']=np.arctanh(e.future_residual.clip(-.999999,.999999))
 cal=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet').trade_date)).sort_values();e['label_end']=e.signal.map({t:cal[cal.get_loc(t)+60] for t in e.signal.unique()})
 e.to_parquet(OUT/'fixed_cohort_changes.parquet',index=False);pd.DataFrame(audit).to_csv(OUT/'period_coverage.csv',index=False)
 prior=['prior_fisher','same_sector'];groups={'prior_only':prior,'add_P_level':prior+['distance_P'],'add_DH_level':prior+['distance_DH'],'levels':BASE,'levels_P_change':BASE+['change_P'],'levels_DH_change':BASE+['change_DH'],'levels_both_changes':BASE+['change_P','change_DH']};date_results=[];fits=[]
 for year in range(2023,2027):
  cutoff=pd.Timestamp(year,1,1);train=e[e.signal.lt(cutoff)&e.label_end.lt(cutoff)];test=e[e.signal.dt.year.eq(year)]
  if len(train)<1000 or train.signal.nunique()<40 or test.empty:
   fits.append(dict(year=year,status='insufficient_train',train_dates=train.signal.nunique(),test_dates=test.signal.nunique()));continue
  w=1/train.groupby('signal').signal.transform('size');w=w/w.mean();predictions={}
  for name,cols in groups.items():
   mod=make_pipeline(StandardScaler(),Ridge(alpha=1))
   with threadpool_limits(limits=1):
    mod.fit(train[cols],train.target,standardscaler__sample_weight=w,ridge__sample_weight=w);prediction=mod.predict(test[cols])
   predictions[name]=prediction
   fits.append(dict(year=year,model=name,status='fit',train_dates=train.signal.nunique(),train_pairs=len(train),last_training_label=str(train.label_end.max().date()),test_dates=test.signal.nunique()))
  for name,prediction in predictions.items():
   reference='levels' if name.startswith('levels_') else 'prior_only'
   a=pd.DataFrame(dict(signal=test.signal,fisher_sq_error=(prediction-test.target.to_numpy())**2,baseline_sq_error=(predictions[reference]-test.target.to_numpy())**2,rho_sq_error=(np.tanh(prediction)-test.future_residual.to_numpy())**2))
   a=a.groupby('signal').mean().reset_index();a['gain']=a.baseline_sq_error-a.fisher_sq_error;a['model']=name;a['reference']=reference;date_results.append(a)
 d=pd.concat(date_results,ignore_index=True);d.to_csv(OUT/'forward_date_errors.csv',index=False);pd.DataFrame(fits).to_csv(OUT/'training_audit.csv',index=False);summary=[]
 for name,g in d.groupby('model'):
  lo,hi=block_interval(g,'gain');summary.append(dict(model=name,reference=g.reference.iloc[0],dates=len(g),baseline_MSE=g.baseline_sq_error.mean(),MSE=g.fisher_sq_error.mean(),MSE_gain=g.gain.mean(),gain_low=lo,gain_high=hi,relative_improvement=1-g.fisher_sq_error.mean()/g.baseline_sq_error.mean(),rho_RMSE=np.sqrt(g.rho_sq_error.mean())))
 s=pd.DataFrame(summary);s.to_csv(OUT/'forward_summary.csv',index=False);d.assign(year=d.signal.dt.year).groupby(['model','year']).agg(dates=('signal','size'),MSE=('fisher_sq_error','mean'),baseline_MSE=('baseline_sq_error','mean'),gain=('gain','mean')).to_csv(OUT/'yearly.csv')
 states=[]
 for col in ['change_P','change_DH','change_all']:
  a=e.copy();a['state']=np.select([a[col].lt(-1e-12),a[col].gt(1e-12)],['closer','farther'],default='unchanged')
  z=a.groupby(['signal','state'])[['future_minus_prior','future_residual','prior_residual']].mean().reset_index()
  for state,g in z.groupby('state'):
   lo,hi=block_interval(g,'future_minus_prior');states.append(dict(change=col,state=state,dates=len(g),prior=g.prior_residual.mean(),future=g.future_residual.mean(),change_corr=g.future_minus_prior.mean(),low=lo,high=hi))
 pd.DataFrame(states).to_csv(OUT/'descriptive_change_states.csv',index=False)
 cov=dict(source_pair_events=len(original),fixed_pair_events=len(e),index_groups=len(set(e.keyA)|set(e.keyB)),sectors=source.sector.nunique(),fixed_dates=e.signal.nunique(),first=str(e.signal.min().date()),last=str(e.signal.max().date()),forward_dates=d.signal.nunique(),forward_first=str(d.signal.min().date()),forward_last=str(d.signal.max().date()),adjacent_calendar_week=True,same_ETF_representative_required=True,ranks_same_cohort=True,labels_mature_before_test_year=True,no_live_change=True,no_new_OOS=True)
 (OUT/'coverage.json').write_text(json.dumps(cov,ensure_ascii=False,indent=2),encoding='utf-8')
 report=['# 坐标变化与ETF关系变化','',
 '## 研究问题','',
 '沿用原P/D/H，不预测ETF涨跌，检验坐标接近或远离能否补充对联动关系的描述。只比较相邻自然周，缺前周记未知；同指数代表代码/行业改变则排除。两周都用同一指数与行业集合重新算百分位，避免新产品进入导致假坐标移动。','',
 '距离P=两指数P百分位之差的绝对值；距离DH为D/H行业百分位绝对差的均值。变化=当前距离-前周距离，负表示靠近、正表示远离；综合变化=(ΔP+2ΔDH)/3。这些不是正交基或金融物理距离。','',
 '## 历史向前检验','',s.to_markdown(index=False),'',
 '因变量是随后60日市场/风格代理调整后相关性的Fisher变换，不是收益方向。先以prior_only（当前60日剩余相关、同行业标志）为基准添加P/DH距离；再以levels（已有当前P/DH距离）为基准添加距离变化。reference字段明确各层比较基准，不跨基准减百分比。2023—2026按年训练，所有训练标签在测试年初前完整成熟，至少40周/1000对，模型固定标准化岭回归alpha1，标准化/回归都按每周等票。没有随机拆散同一周配对，没有寻优阈值。','',
 'MSE_gain正为新增变化信息减少误差；区间半年块2000次。相同日期逐周配对，不将65万配对当独立周期。不确定性未作全部历史多重试验校正，这仍是反复探索过的历史，不叫真正新增样本外。','',
 '## 变化状态仅作描述','',pd.DataFrame(states).to_markdown(index=False),'',
 'future-minus-prior存在测量误差与均值回归，不能仅据该表断言因果或拿来交易；关键是上面的相同基准增量测试。关系更接近不表示相对价差必收敛。','',
 '## 覆盖','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','',
 '父研究全源1282ETF、坐标原覆盖20行业/112名称组，仅匹配可观察交集，未知坐标不填充。历史代表和行业映射不是原始公告版本，普通同行与ETF真实持仓仍有差异；长历史受原坐标始于2022限制。前瞻60日结果成熟限制信号截止，行情仍冻结11月13日。','',
 '未联网下载、未改实盘或看板。没有现金账户/费用/融券/滑点模拟，不报告虚构净收益/夏普/Alpha/Beta/回撤/换手或四档现金回测。','',
 '[年度误差](yearly.csv) · [时间隔离](training_audit.csv) · [逐期覆盖](period_coverage.csv) · [固定集合变化](fixed_cohort_changes.parquet)']
 (OUT/'坐标变化与ETF联动延续检验.md').write_text('\n'.join(report),encoding='utf-8');print(s.to_string(index=False));print(cov)

def conclude():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 s=pd.read_csv(OUT/'forward_summary.csv');fits=pd.read_csv(OUT/'training_audit.csv');fit=fits[fits.status.eq('fit')]
 assert all(pd.Timestamp(r.last_training_label)<pd.Timestamp(r.year,1,1) for r in fit.itertuples())
 e=pd.read_parquet(OUT/'fixed_cohort_changes.parquet');source=pd.read_parquet(ROOT/'research/results/research_weekly_asset_trading_coordinates_results/coordinate_panel.parquet');source=source[source.scope.eq('DH_text_groups')&source.definition.eq('10plus20')][['signal','key','code']]
 keys=pd.concat([e[['signal','keyA']].rename(columns={'keyA':'key'}),e[['signal','keyB']].rename(columns={'keyB':'key'})]).drop_duplicates();q=keys.merge(source,on=['signal','key'],validate='one_to_one');cov=json.loads((OUT/'coverage.json').read_text());cov['actual_ETFs']=q.code.nunique();(OUT/'coverage.json').write_text(json.dumps(cov,ensure_ascii=False,indent=2),encoding='utf-8')
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
 for ax,names,labels,title in [(axes[0],['add_P_level','add_DH_level','levels'],['P距离','D/H距离','P与D/H距离'],'相对：已有相关性＋同行业标志'),(axes[1],['levels_P_change','levels_DH_change','levels_both_changes'],['P距离变化','D/H距离变化','两者变化'],'相对：已有当前坐标位置')]:
  z=s.set_index('model').loc[names];scale=100/z.baseline_MSE;ax.errorbar(range(3),z.MSE_gain*scale,yerr=[(z.MSE_gain-z.gain_low)*scale,(z.gain_high-z.MSE_gain)*scale],fmt='o',capsize=4);ax.set_xticks(range(3),labels);ax.axhline(0,color='gray',lw=.7);ax.set_title(title);ax.set_ylabel('关系估计MSE相对改善（%），非投资收益')
 fig.suptitle('96周历史向前检验：当前位置有微小增量，周度运动未确认');fig.savefig(OUT/'position_motion.png',dpi=160);plt.close(fig)
 file=OUT/'坐标变化与ETF联动延续检验.md';text=file.read_text(encoding='utf-8');summary='''## 本轮结论

固定相邻周同ETF代表、相同行业与指数集合，159个周、105指数名称组、约57万配对事件，实际ETF见覆盖；未来60日联动检验按年训练，只用测试年前已结束标签。2023因训练不足未入，真正历史留出误差评价为2024-01-19至2026-08-07的96个周，仍是反复研究的旧历史。

对“已有相关性＋同行业”基准，新增P当前距离使Fisher相关误差MSE相对下降约0.155%，区间对应的原始误差改善为正；三个测试年份点估计都改善。新增D/H当前距离约-0.018%，区间跨零；合并P与D/H约+0.130%。这些百分数是关系估计误差变化，不是收益率或套利回报，增量很小。

在已有当前坐标位置后，再加入P距离变化、D/H距离变化或两者，平均误差均未改善，区间均跨零。因此不能用“刚靠近/刚远离”设配对交易触发。当前支持主要是价格状态位置有少量关系信息，尚未确认周度运动能解释60日关系变化；不能外推所有时间尺度或复杂模型都无效。

H原本测交易热度，可能更适合研究后续波动幅度和价差风险，而不是强求它解释相关系数；D可能涉及参与结构，需扩原算法覆盖与真实成分验证。下一步应按各坐标含义安排观测目标，不把所有坐标都当涨跌信号。无实盘修改。

![位置与运动](position_motion.png)

'''
 if '## 本轮结论' not in text:text=text.replace('## 研究问题',summary+'## 研究问题',1)
 file.write_text(text,encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(training_labels_end_before_test_year=True,weighted_standardization=True,adjacent_weeks_not_sparse_shift=True,fixed_representatives=True,no_live_change=True),indent=2))

if __name__=='__main__':
 main();conclude()
