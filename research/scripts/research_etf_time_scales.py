"""Fixed W/M/Q slices and next-open continuation; no live rule changes."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np,pandas as pd
from research_etf_frozen_validation import context
from download_etf_full_history import DEST
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=ROOT/'research/results/research_etf_time_scales_results'
FREQ={'week':'W-FRI','month':'M','quarter':'Q-DEC'}

def main():
 OUT.mkdir(exist_ok=True);base,groups,_,_=context();baskets={y:groups[int(np.flatnonzero(base.entry.dt.year.eq(y))[0])] for y in range(2020,2027)};common=set.intersection(*(set(g.category) for g in baskets.values()));cut=pd.Timestamp('2026-11-17')
 protocol=dict(date='2026-11-17',scope='Same preyear original historical industry ETF pool, fixed code each year.2020-2026; common10 categories sensitivity.',frequencies=FREQ,
  timing='Weekly Saturday-Friday calendar grouping; cross-calendar-year weeks excluded. Month/quarter by calendar. A period is complete only calendar end<=cutoff; unfinished periods kept separately. No across-year rank pairs due basket change.',
  primary='All-industry Spearman adjacent period ranks. Next-open price diagnostics: select top5/bottom5 using period close ranks, observe next period first market session open to last session close, subtract same-pool mean. Excludes signal-close-to-next-open move. No fees/lot account and not net strategy.',
  state='Breadth=current-period positive fraction. Majority up>0.5 vs otherwise descriptive natural split, not optimized or current strategy70%threshold. Endpoints require all original names; missing quotes not filled or replaced.',
  inference='5000 circular6calendar-month block resamples of paired observations, retaining counts per month; exploratory multiple correlated tests, no multiplicity adjustment, not newOOS. Quarterly sample small.')
 (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 periods=[];pairs=[]
 for year,g in baskets.items():
  frames=[]
  for code in g.index:
   d=pd.read_parquet(DEST/f'daily/{code}.parquet');d=d[d.date.between(f'{year-1}-12-01',f'{year}-12-31')]
   if year==2026:
    tail=pd.read_parquet(ROOT/'research/results/review_etf_2026_results/fixed_etf_quotes.parquet');d=pd.concat([d,tail[tail.ts_code.eq(code)]],ignore_index=True).drop_duplicates(['ts_code','date'],keep='last')
   frames.append(d)
  d=pd.concat(frames);d=d[d.date.le(cut)];px=d.pivot(index='date',columns='ts_code',values='adj_close').sort_index();op=d.pivot(index='date',columns='ts_code',values='open').reindex_like(px);cl=d.pivot(index='date',columns='ts_code',values='close').reindex_like(px)
  for scope,cats in [('annual_pool',set(g.category)),('common10',common)]:
   codes=g[g.category.isin(cats)].index;x=px[codes]
   for scale,freq in FREQ.items():
    units=[]
    calendar=x.index[x.index.year==year]
    for label,dates in pd.Series(calendar,index=calendar).groupby(calendar.to_period(freq)):
     ds=pd.DatetimeIndex(dates.values);start=ds[0];end=ds[-1];before=x.index[x.index<start]
     if not len(before):continue
     prior=before[-1];r=x.loc[end]/x.loc[prior]-1
     complete=label.end_time.normalize()<=cut
     sameyear=label.start_time.year==year and label.end_time.year==year
     valid=bool(r.notna().all() and np.isfinite(r).all())
     record=dict(year=year,scope=scope,scale=scale,period=str(label),start=start,end=end,prior=prior,n=len(codes),complete=complete,same_year=sameyear,valid=valid,breadth=float(r.gt(0).sum()/len(codes)) if valid else np.nan,median=float(r.median()) if valid else np.nan)
     periods.append(record);units.append((label,record,r))
    for (label,a,r),(nextlabel,b,s) in zip(units[:-1],units[1:]):
     if not(a['complete'] and b['complete'] and a['same_year'] and b['same_year'] and a['valid'] and b['valid']):continue
     if nextlabel.ordinal!=label.ordinal+1:continue  # An entirely closed holiday week is not a one-week continuation.
     assert b['start']>a['end']
     entry=b['start'];exit=b['end'];future=x.loc[exit]/x.loc[entry]*(cl.loc[entry,codes]/op.loc[entry,codes])-1
     if not(np.isfinite(future).all() and op.loc[entry,codes].gt(0).all()):continue
     top=r.sort_values(ascending=False,kind='stable').head(5).index;bottom=r.sort_values(ascending=True,kind='stable').head(5).index;nexttop=set(s.sort_values(ascending=False,kind='stable').head(5).index);overlap=len(set(top)&nexttop);expected=25/len(codes)
     pairs.append(dict(year=year,scope=scope,scale=scale,period=a['period'],next_period=b['period'],signal=a['end'],entry=entry,exit=exit,breadth=a['breadth'],n=len(codes),rank_ic=float(r.corr(s,method='spearman')),overlap=overlap,excess_overlap=(overlap-expected)/(5-expected),top_next_excess=float(future[top].mean()-future.mean()),bottom_next_excess=float(future[bottom].mean()-future.mean()),top_minus_bottom=float(future[top].mean()-future[bottom].mean()),signal_top5=','.join(top)))
 p=pd.DataFrame(periods);z=pd.DataFrame(pairs);p.to_csv(OUT/'periods.csv',index=False);z.to_parquet(OUT/'paired_periods.parquet',index=False)
 # Units on different scales are not independent evidence; same calendar block reference.
 months=pd.period_range('2020-01','2026-11',freq='M').astype(str);n=len(months);rng=np.random.default_rng(20261117);ix=((rng.integers(0,n,(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 z['signal_month']=z.signal.dt.to_period('M').astype(str)
 def ci(s,col):
  a=s.groupby('signal_month')[col].agg(['sum','count']).reindex(months,fill_value=0);den=a['count'].to_numpy()[ix].sum(1);vals=a['sum'].to_numpy()[ix].sum(1)/np.maximum(den,1)
  return np.quantile(vals[den>0],[.025,.975]) if len(s)>=12 else [np.nan,np.nan]
 summary=[]
 for (scope,scale),group in z.groupby(['scope','scale']):
  for state,s in [('all',group),('majority_up',group[group.breadth>.5]),('not_majority_up',group[group.breadth<=.5])]:
   for metric in ['rank_ic','top_next_excess','bottom_next_excess','top_minus_bottom','excess_overlap']:
    lo,hi=ci(s,metric);summary.append(dict(scope=scope,scale=scale,state=state,metric=metric,pairs=len(s),mean=s[metric].mean(),median=s[metric].median(),positive_fraction=s[metric].gt(0).mean(),ci_low=lo,ci_high=hi))
 summary=pd.DataFrame(summary);summary.to_csv(OUT/'summary.csv',index=False)
 yearly=z.groupby(['scope','scale','year']).agg(pairs=('rank_ic','size'),rank_ic=('rank_ic','mean'),top_next_excess=('top_next_excess','mean'),top_minus_bottom=('top_minus_bottom','mean')).reset_index();yearly.to_csv(OUT/'yearly.csv',index=False)
 assert (z.entry>z.signal).all();assert not z.duplicated(['scope','scale','period']).any();assert p.loc[p.complete,'end'].le(cut).all()
 (OUT/'checks.json').write_text(json.dumps(dict(next_entry_strictly_after_signal=True,no_duplicate_scale_periods=True,complete_periods_only_for_pairs=True,cutoff=str(cut.date()),period_rows=len(p),pair_rows=len(z)),indent=2),encoding='utf-8')
 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(1,3,figsize=(16,5),constrained_layout=True)
 for i,metric in enumerate(['rank_ic','top_next_excess','top_minus_bottom']):
  for j,scope in enumerate(['annual_pool','common10']):
   s=summary[(summary.scope==scope)&summary.state.eq('all')&summary.metric.eq(metric)].set_index('scale').reindex(FREQ)
   mul=1 if metric=='rank_ic' else 100
   ax[i].errorbar(np.arange(3)+(j-.5)*.15,s['mean']*mul,yerr=np.array([(s['mean']-s.ci_low)*mul,(s.ci_high-s['mean'])*mul]),fmt='o',capsize=4,label=scope)
  ax[i].set_xticks(range(3),['周','月','季']);ax[i].axhline(0,color='grey');ax[i].set_title(metric);ax[i].set_ylabel('相关系数' if metric=='rank_ic' else '每个窗口百分点');ax[i].legend(fontsize=8)
 fig.suptitle('多尺度行业ETF延续诊断｜2020—2026-11-17\n误差线为条件区块区间；窗口长短不同，不能按每期收益差直接选交易频率',fontsize=13);fig.savefig(OUT/'time_scales.png',dpi=150);plt.close(fig)
 lines=['# 周、月、季度的行业ETF行情检验','','2020—2026-11-17，沿用每年年初已知的固定行业代表，并以共同10行业重复比较。只探索价格结构，原策略未改。',
 '', '周以周五为界，月和季度按自然日历。跨年的周和跨年的排名配对排除，避免切换代表造成假轮动；年初第一个完整窗口的收益起点为其前一市场收盘。期末未结束窗口只进periods.csv，不参与推断。任何原始成员端点缺报价均不填补，相关窗口/配对排除。',
 '', '当前窗口上涨比例为广度；>50%只是“多数行业上涨”的自然描述，不是原策略70%阈值。rank_ic为相邻窗口行业收益排名Spearman相关；top_next_excess为本期前五在下一窗口首交易日开盘至末日收盘的平均价格收益，减同池平均。bottom同理；top_minus_bottom为两组差。次期开盘起算排除了信号公布前不可捕获的跳空。',
 '', '| 池 | 尺度 | 状态 | 指标 | 配对数 | 均值 | 条件95%区间 |','|---|---|---|---|---:|---:|---|']
 for r in summary.itertuples():
  if r.metric not in ['rank_ic','top_next_excess','top_minus_bottom']:continue
  mul=1 if r.metric=='rank_ic' else 100;unit='' if mul==1 else '个百分点'
  lines.append(f'| {r.scope} | {r.scale} | {r.state} | {r.metric} | {r.pairs} | {r.mean*mul:+.3f}{unit} | [{r.ci_low*mul:+.3f},{r.ci_high*mul:+.3f}] |')
 lines+=['','## 解释边界','','周、月、季来自同一价格路径，不能把三尺度方向相同当成三次独立验证。每期收益差不能直接跨尺度比较：季度承担更长时间暴露。这里没有交易成本、整手和连续账户，不能称为净收益、夏普、alpha或最优频率。',
 '', '区间按6个日历月循环分块5000次，保留每月配对数量；季度观察少，有效样本更少，区间仅为探索条件区间。多种状态与指标未作全研究路径的多重校正；旧历史不变，不是新的样本外。',
 '', '每年行业池从10扩到27，原始前五重合度不可直接横比；报告中归一化超额重合以随机25/N作参考，并用共同10行业对照，仍未剥离全部行业/风格暴露。',
 '', '[多尺度图](time_scales.png) · [按年结果](yearly.csv) · [窗口明细与完整标记](periods.csv) · [完整统计](summary.csv)']
 (OUT/'多尺度行情检验.md').write_text('\n'.join(lines),encoding='utf-8');print(summary[(summary.state=='all')&summary.metric.isin(['rank_ic','top_next_excess','top_minus_bottom'])].to_string(index=False));print(yearly.to_string(index=False))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
