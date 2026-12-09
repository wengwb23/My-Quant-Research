"""Freeze weekly three-coordinate states before checking subsequent outcomes."""
from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_weekly_three_coordinates_results'

def main():
 OUT.mkdir(exist_ok=True)
 (OUT/'protocol.json').write_text(json.dumps(dict(price='P=log Friday(lastsession)close /close two trading sessions earlier, positive means lateweek price advancement; P<=0 is nonadvance, includes decline, not automatically consolidation.',diffusion='D=last2day nonlimit-peer positive fraction minus first2day, frozen same stocks. D>0 expanding.',heat='Primary H=log peer meanweekturnover /prior20mean, >0 active. Parallel sensitivity H=weeklimitdensity-prior4weekmean >0. Do not blend units or select better result.',states='2x2x2 frozen natural zero thresholds. P0D1H1 divergence vs P1D1H1 agreement; within sameweek matched state means, min1primary and min2sensitivity. Statevsother sectors secondary.',outcomes='Nextweek firstopen-lastclose gross ETFreturn; worstclose vsentry and perETF dailyclosemaxDD. Weekly state average is average individualETF risk, not portfolio risk. No future features.',inference='5000 circular6calendarmonth blocks, previous2022+ sample, multiple exploratory tests unadjusted, no OOS/live edits.'),indent=2))
 z=pd.read_parquet(ROOT/'research/results/research_weekly_peer_diffusion_results/weekly_panel.parquet');p=pd.read_parquet(ROOT/'research/results/research_etf_A_time_scales_results/input_prices.parquet');px=p.pivot(index='date',columns='ts_code',values='adj_close').sort_index();op=p.pivot(index='date',columns='ts_code',values='open').reindex_like(px);cl=p.pivot(index='date',columns='ts_code',values='close').reindex_like(px);metrics=[];missing_weeks=set()
 for q in z.itertuples():
  t=px.index.get_loc(q.signal);late=np.log(px.iloc[t][q.code]/px.iloc[t-2][q.code]);entry=px.index.get_loc(q.entry);exit=px.index.get_loc(q.exit);path=px.iloc[entry:exit+1][q.code]/(px.iloc[entry][q.code]*op.iloc[entry][q.code]/cl.iloc[entry][q.code]);v=np.r_[1,path.to_numpy()]
  if not np.isfinite(v).all():missing_weeks.add((q.scope,q.period));continue
  assert np.isclose(v[-1]-1,q.next_return)
  metrics.append(dict(scope=q.scope,period=q.period,code=q.code,late_progress=late,forward_worst=v.min()-1,forward_DD=np.max(1-v/np.maximum.accumulate(v)),future_sessions=len(path)))
 z=z.merge(pd.DataFrame(metrics),on=['scope','period','code'],validate='one_to_one');z=z[~pd.MultiIndex.from_frame(z[['scope','period']]).isin(list(missing_weeks))];pd.DataFrame(sorted(missing_weeks),columns=['scope','period']).to_csv(OUT/'excluded_path_weeks.csv',index=False);z['P']=z.late_progress>0;z['D']=z['diffusion']>0
 frames=[]
 for heat in ['activity','heat_change']:
  g=z.copy();g['heat_definition']=heat;g['H']=g[heat]>0;g['state']='P'+g.P.astype(int).astype(str)+'D'+g.D.astype(int).astype(str)+'H'+g.H.astype(int).astype(str);frames.append(g)
 full=pd.concat(frames,ignore_index=True);full.to_parquet(OUT/'state_panel.parquet',index=False);groups=[];pairs=[]
 for (heat,scope,period),g in full.groupby(['heat_definition','scope','period']):
  for state,v in g.groupby('state'):
   groups.append(dict(heat_definition=heat,scope=scope,period=period,signal=g.signal.iloc[0],year=g.year.iloc[0],state=state,n=len(v),return_relative=v.next_return.mean()-g.next_return.mean(),return_absolute=v.next_return.mean(),worst=v.forward_worst.mean(),DD=v.forward_DD.mean()))
  divergence=g[(~g.P)&g.D&g.H];agreement=g[g.P&g.D&g.H]
  for minimum in [1,2]:
   if min(len(divergence),len(agreement))<minimum:continue
   pairs.append(dict(heat_definition=heat,scope=scope,period=period,signal=g.signal.iloc[0],year=g.year.iloc[0],minimum=minimum,n_divergence=len(divergence),n_agreement=len(agreement),return_difference=divergence.next_return.mean()-agreement.next_return.mean(),worst_difference=divergence.forward_worst.mean()-agreement.forward_worst.mean(),DD_difference=divergence.forward_DD.mean()-agreement.forward_DD.mean()))
 g=pd.DataFrame(groups);pair=pd.DataFrame(pairs);g.to_csv(OUT/'weekly_state_outcomes.csv',index=False);pair.to_csv(OUT/'paired_divergence_vs_agreement.csv',index=False);cal=pd.period_range('2022-01','2026-11',freq='M').astype(str);n=len(cal);rng=np.random.default_rng(202611194);ids=((rng.integers(n,size=(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def ci(v,col):
  if len(v)<12:return [np.nan,np.nan]
  t=v.assign(month=v.signal.dt.to_period('M').astype(str)).groupby('month')[col].agg(['sum','count']).reindex(cal,fill_value=0);den=t['count'].to_numpy()[ids].sum(1);b=t['sum'].to_numpy()[ids].sum(1)/np.maximum(den,1);return np.quantile(b[den>0],[.025,.975])
 sums=[]
 for keys,v in g.groupby(['heat_definition','scope','state']):
  for col in ['return_relative','return_absolute','worst','DD']:
   lo,hi=ci(v,col);sums.append(dict(heat_definition=keys[0],scope=keys[1],state=keys[2],metric=col,weeks=len(v),mean_ETFs=v.n.mean(),mean=v[col].mean(),ci_low=lo,ci_high=hi))
 s=pd.DataFrame(sums);s.to_csv(OUT/'state_summary.csv',index=False);ps=[]
 for keys,v in pair.groupby(['heat_definition','scope','minimum']):
  for col in ['return_difference','worst_difference','DD_difference']:
   lo,hi=ci(v,col);ps.append(dict(heat_definition=keys[0],scope=keys[1],minimum=keys[2],metric=col,weeks=len(v),mean=v[col].mean(),ci_low=lo,ci_high=hi))
 ps=pd.DataFrame(ps);ps.to_csv(OUT/'paired_summary.csv',index=False);pair.groupby(['heat_definition','scope','minimum','year']).agg(weeks=('return_difference','size'),return_difference=('return_difference','mean'),DD_difference=('DD_difference','mean')).to_csv(OUT/'yearly_pairs.csv');g.groupby(['heat_definition','scope','state','year']).agg(weeks=('return_relative','size'),return_relative=('return_relative','mean')).to_csv(OUT/'yearly_states.csv')
 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False;fig,ax=plt.subplots(figsize=(11,5),constrained_layout=True);states=['P0D0H0','P0D0H1','P0D1H0','P0D1H1','P1D0H0','P1D0H1','P1D1H0','P1D1H1']
 for j,heat in enumerate(['activity','heat_change']):
  v=s[s.scope.eq('annual_pool')&s.heat_definition.eq(heat)&s.metric.eq('return_relative')].set_index('state').reindex(states);ax.errorbar(np.arange(8)+j*.1,v['mean']*100,yerr=[(v['mean']-v.ci_low)*100,(v.ci_high-v['mean'])*100],fmt='o',capsize=3,label=heat)
 ax.axhline(0,color='grey');ax.set_xticks(np.arange(8),states,rotation=30);ax.set_ylabel('下一周相对同池收益（百分点）');ax.set_title('P价格推进 D普通同行扩散 H交易热度｜1上升，0未上升');ax.legend();fig.savefig(OUT/'three_coordinates.png',dpi=150);plt.close(fig)
 lines=['# 周度三坐标：一致与背离','','固定三个坐标，不调整门槛找最高收益。研究范围沿用2022起、至少4交易日、10%涨停带行业日表和明确映射ETF子池；原实盘不变。', '', '## 坐标定义','','P=ETF周末收盘相对前两个交易日收盘的对数变化，P>0为推进，P≤0为未推进（包括下跌，不能直接叫横盘）。D=固定普通同行最后2日上涨比例均值−最前2日均值，>0为参与面扩散。同行剔除本周所有收盘涨停者，覆盖及缺失规则继承前轮。', '', 'H主定义为普通同行本周相对之前20交易日平均换手的对数比，>0为升温；平行对照用本周涨停密度减前4周均值。两者均报告，不混合不同量纲，H为0含持平和下降。', '', 'P0D1H1是价格未推进、参与扩散、热度升高；P1D1H1为三者一致上升。状态均在信号日已知。未来路径中间缺报价时整周池排除，不只删除缺失ETF，不填价格；排除明细留档，这仍可能产生观察选择偏差。', '', '## 同周背离减一致：直接配对','',ps.to_string(index=False),'', '相对收益差为负且回撤差为正才符合背离更弱的方向，但需检查区间和跨池一致性。主对比每组至少1只，同步保留至少2只敏感性；组少、行业和风险暴露不同，不是严格因果匹配。', '', '## 八种状态完整结果','','每周先对该状态ETF等权平均，再按周平均，relative减去同周可用池均值；状态没有出现的周不填零。各状态单独显著不代表状态间差异。完整状态与逐年留档，不选择收益最优状态。', '', '下周首日开盘至末收盘；最差收盘相对入场和收盘最大回撤基于每只ETF路径、含开盘起点1，再取状态平均，不是组合账户最大回撤。价格只能观察收盘，不能代表日内极端。区间6日历月循环块5000次，多重探索未校正、旧样本非新增样本外。', '', '无交易费用整手和完整账户，不报告账户年化/夏普/alpha/beta/回撤修复/换手或调仓频率；条件均值不是可交易策略，实盘不变。', '', '[八状态图](three_coordinates.png) · [状态完整统计](state_summary.csv) · [背离配对](paired_summary.csv) · [逐年配对](yearly_pairs.csv) · [定义与面板](state_panel.parquet)']
 (OUT/'周度三坐标的背离检验.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(ETF_week_rows=len(z),state_rows=len(full),next_open_paths_reproduce_labels=True,features_signal_known=True,no_live_change=True),indent=2));print(ps.to_string(index=False));print(s[s.scope.eq('annual_pool')&s.metric.eq('return_relative')].to_string(index=False))

if __name__=='__main__':
 import sys
 sys.stdout.reconfigure(encoding='utf-8');main()
