"""Week-internal heat timing, then Friday leader/peer follow-through."""
from pathlib import Path
import json
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_weekly_heat_timing_results'

def main():
 OUT.mkdir(exist_ok=True)
 (OUT/'protocol.json').write_text(json.dumps(dict(timing='At least4 market sessions currentweek; first2 vs last2 nonoverlap. Density=sumup/sumeligible, late-minus-early. All known signalclose. Not timing of firstever hotspot.',outcome='Same nextweek ETF open-close labels. Friday limit leaders and fixednonlimit peers next5 use existingcache, strict100%cohortcoverage. Only nextweek exactly5market sessions for joint follow-through.',controls='Within-week rankpartial timing vs nextreturn control currentweek heat,ETFreturn,efficiency,vol; >=8ETF. Group earlydominant vs latedominant descriptive, ties separate. No future labels used as signals.',inference='2022+primary; sixcalendar month blocks5000. Oldhistory no multiple adjustment/live changes.10%band only. Leader price diagnostic may not be executable.'),indent=2))
 base=ROOT/'research/results/research_weekly_ETF_limit_heat_results';z=pd.read_parquet(base/'weekly_panel.parquet');daily=pd.read_parquet(base/'daily_industry_heat_input.parquet');daily['period']=daily.date.dt.to_period('W-FRI').astype(str);prices=pd.read_parquet(ROOT/'research/results/research_etf_A_time_scales_results/input_prices.parquet');calendar=pd.DatetimeIndex(sorted(prices.date.unique()));features=[]
 for (sector,period),g in daily.groupby(['sector','period']):
  g=g.sort_values('date');label=pd.Period(period,'W-FRI');expected=calendar[(calendar>=label.start_time)&(calendar<=label.end_time)]
  if len(expected)<4 or set(g.date)!=set(expected):continue
  early=g.iloc[:2];late=g.iloc[-2:];e=early.up.sum()/early.eligible.sum();l=late.up.sum()/late.eligible.sum();features.append(dict(sector=sector,period=period,early_heat=e,late_heat=l,timing=l-e,phase='late_dominant' if l>e else 'early_dominant' if e>l else 'flat',days=len(g)))
 f=pd.DataFrame(features);f.to_csv(OUT/'timing_features.csv',index=False);z=z.merge(f,on=['sector','period'],how='inner',validate='many_to_one');z=z.groupby(['scope','period']).filter(lambda g:len(g)>=6);z['relative_next']=z.next_return-z.groupby(['scope','period']).next_return.transform('mean');z.to_parquet(OUT/'weekly_timing_panel.parquet',index=False)
 metrics=[];groups=[]
 for (scope,period),g in z.groupby(['scope','period']):
  partial=np.nan
  if len(g)>=8:
   rank=g[['timing','heat','week_return','efficiency','week_vol','next_return']].rank(pct=True);x=np.column_stack([np.ones(len(g)),rank[['heat','week_return','efficiency','week_vol']]]);a=rank.timing-x@np.linalg.lstsq(x,rank.timing,rcond=None)[0];b=rank.next_return-x@np.linalg.lstsq(x,rank.next_return,rcond=None)[0];partial=np.corrcoef(a,b)[0,1] if min(a.std(),b.std())>1e-12 else np.nan
  metrics.append(dict(scope=scope,period=period,signal=g.signal.iloc[0],year=g.year.iloc[0],n=len(g),timing_IC=g.timing.corr(g.next_return,method='spearman'),partial_IC=partial))
  for phase,v in g.groupby('phase'):groups.append(dict(scope=scope,period=period,signal=g.signal.iloc[0],year=g.year.iloc[0],phase=phase,n=len(v),relative_next=v.relative_next.mean()))
 m=pd.DataFrame(metrics);group=pd.DataFrame(groups);m.to_csv(OUT/'weekly_information.csv',index=False);group.to_csv(OUT/'timing_groups.csv',index=False)
 original=pd.read_parquet(ROOT/'research/results/research_limitup_spillover_results/sector_peer_panel.parquet');leaders=pd.read_parquet(ROOT/'research/results/research_limitup_leaders_results/cohort_components.parquet');joined=original[original.date.dt.year.ge(2022)&original.band.eq('10%')].copy();joined=joined.join(leaders.drop(columns=['peer_next5'],errors='ignore'),how='left',validate='one_to_one');valid=joined.leader_count.notna();assert np.allclose(joined.loc[valid,'leader_count'],joined.loc[valid,'up']);joined=joined.rename(columns={'date':'signal'});follow=z[z.year.ge(2022)&z.signal.dt.dayofweek.eq(4)].merge(joined[['signal','sector','leader_count','leader_next5','peer_next5','leader_coverage','peer_coverage','leader_entry_at_limit']],on=['signal','sector'],how='left',validate='many_to_one');follow['future_days']=follow.apply(lambda r:int(((calendar>=r.entry)&(calendar<=r.exit)).sum()),axis=1);follow=follow[follow.future_days.eq(5)&follow.leader_count.gt(0)&follow.leader_coverage.eq(1)&follow.peer_coverage.eq(1)];follow['leader_minus_peer']=follow.leader_next5-follow.peer_next5;follow.to_csv(OUT/'Friday_follow_through.csv',index=False)
 cal=pd.period_range('2020-01','2026-11',freq='M').astype(str);n=len(cal);rng=np.random.default_rng(202611192);ids=((rng.integers(n,size=(5000,14))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def ci(g,col):
  if g[col].notna().sum()<12:return [np.nan,np.nan]
  t=g.assign(month=g.signal.dt.to_period('M').astype(str)).groupby('month')[col].agg(['sum','count']).reindex(cal,fill_value=0);den=t['count'].to_numpy()[ids].sum(1);v=t['sum'].to_numpy()[ids].sum(1)/np.maximum(den,1);return np.quantile(v[den>0],[.025,.975])
 summaries=[]
 for scope,g in m.groupby('scope'):
  for sample,v in [('all',g),('2022plus',g[g.year>=2022])]:
   for col in ['timing_IC','partial_IC']:
    lo,hi=ci(v,col);summaries.append(dict(scope=scope,sample=sample,metric=col,weeks=int(v[col].notna().sum()),mean=v[col].mean(),ci_low=lo,ci_high=hi))
 s=pd.DataFrame(summaries);s.to_csv(OUT/'summary.csv',index=False);gs=[];contrasts=[]
 for (scope,phase),g in group[group.year>=2022].groupby(['scope','phase']):
  lo,hi=ci(g,'relative_next');gs.append(dict(scope=scope,phase=phase,weeks=len(g),mean=g.relative_next.mean(),ci_low=lo,ci_high=hi))
 for scope,g in group[group.year>=2022].groupby('scope'):
  pivot=g.pivot(index=['period','signal'],columns='phase',values='relative_next').dropna(subset=['early_dominant','late_dominant']).reset_index();pivot['difference']=pivot.early_dominant-pivot.late_dominant;lo,hi=ci(pivot,'difference');contrasts.append(dict(scope=scope,weeks=len(pivot),early_minus_late=pivot.difference.mean(),ci_low=lo,ci_high=hi))
 gs=pd.DataFrame(gs);gs.to_csv(OUT/'group_summary.csv',index=False);cs=pd.DataFrame(contrasts);cs.to_csv(OUT/'paired_early_late.csv',index=False);fs=[]
 for (scope,phase),g in follow.groupby(['scope','phase']):
  dates=g.groupby(['period','signal'])[['leader_next5','peer_next5','next_return','leader_entry_at_limit','leader_minus_peer']].mean().reset_index()
  for metric in ['leader_next5','peer_next5','next_return','leader_entry_at_limit','leader_minus_peer']:
   lo,hi=ci(dates,metric);fs.append(dict(scope=scope,phase=phase,metric=metric,weeks=len(dates),mean=dates[metric].mean(),ci_low=lo,ci_high=hi))
 fs=pd.DataFrame(fs);fs.to_csv(OUT/'follow_summary.csv',index=False);m.groupby(['scope','year']).agg(weeks=('timing_IC','size'),timing_IC=('timing_IC','mean'),partial_IC=('partial_IC','mean')).to_csv(OUT/'yearly.csv')
 lines=['# 周初还是周末形成的热度？','','固定每周前2个交易日与后2个交易日比较，要求当前周至少4个交易日且每日行业数据完整；不混入20%及其他涨停带。它描述热度在周内的位置，不证明热点首次出现，也不直接推断资金身份。', '', 'timing=后2日涨停股票日密度−前2日密度；正为周末偏热，负为周初偏热，相等单列flat。涨停按实际涨停价识别，行业日数据沿用既有筛选，非全市场无筛选口径。', '', '主标签为下周ETF首日开盘至末收盘；控制本周总体热度、涨幅、路径效率及波动后取偏排名相关，仅在至少8只ETF时计算。较小对照池不强行计算，缺值不填0。', '', '## 信息检验','',s.to_string(index=False),'','## 同周早热减晚热：配对差','',cs.to_string(index=False),'', '分组条件均值只描述下一周，不以单组显著代替配对差检验。', '', '## 周五涨停者与未涨停同行后续','',fs.to_string(index=False),'', '仅限周五有涨停者、整个固定股票组5日均可观察，且下周恰好5个交易日。行业股票先各组平均、再每周等权，避免把股票当独立样本。leader不是已证明领涨龙头，仅指周五收盘涨停组。它们可能次日开盘封板，leader_entry_at_limit留档，诊断收益不可直接视为可成交利润。同行组亦有原有先验数据筛选及退出可观察偏差。', '', '两种形态在不同市场周出现不均，配对差只在同周两类均存在时计算；风格和行业仍可能混杂。区间6日历月循环块5000次，未作全研究路径多重校正；旧样本非新增样本外。未来股票表现只作结果，不进入分组。', '', '未含现金账户/交易费用/整手/仓位，不报告账户绩效，实盘不改。', '', '[主统计](summary.csv) · [同周早晚对比](paired_early_late.csv) · [股票与ETF后续](follow_summary.csv) · [逐年](yearly.csv) · [每日到每周特征](timing_features.csv)']
 (OUT/'周内热度时序验证.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(weekly_information_rows=len(m),Friday_cohort_rows=len(follow),same_signal_leader_counts_verified=True,early_late_nonoverlap=True,nextweek5sessions_for_joint_outcomes=True,no_live_change=True),indent=2));print(s.to_string(index=False));print(cs.to_string(index=False));print(gs.to_string(index=False));print(fs[fs.scope.eq('annual_pool')].to_string(index=False))

if __name__=='__main__':
 import sys
 sys.stdout.reconfigure(encoding='utf-8');main()
