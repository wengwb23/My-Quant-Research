"""Industry peers without any closing limit-up this week: breadth and turnover."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,pandas as pd
from a_share_store import AShareStore
OUT=ROOT/'research/results/research_weekly_peer_diffusion_results'

def main():
 global OUT
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--all-sectors',action='store_true');args=parser.parse_args()
 if args.all_sectors:OUT=ROOT/'research/results/research_allsector_peer_coordinates_results'
 OUT.mkdir(exist_ok=True)
 (OUT/'protocol.json').write_text(json.dumps(dict(scope='2022+ weeklytimingpanel, currentweek>=4sessions,10%industryheat;ETFsamehistoricalpool. Friday fixednonlimit peers from existingcache; additionally remove any quoted closing-limit earlier thisweek.',features='Fixed remaining stocks, weekly adjusted return positive fraction; last2day average positive-stock fraction minus first2; median log(meanweek turnover /prior20session mean) >=15prior. Valid feature coverage>=80%,>=5stocks. No future peer filtering.',tests='Crosssection nextweek ETFreturn rankIC; partial diffusion controls ETFweekreturn,heat,vol,requires>=8ETF; weekmedian breadth x turnover groups descriptive. No optimized strategy.',inference='5000 circular6calendarmonthblocks, reusedhistory and multiple tests unadjusted; no causal or capital-flow claim, no live changes.'),indent=2))
 z=pd.read_parquet(ROOT/'research/results/research_weekly_heat_timing_results/weekly_timing_panel.parquet');z=z[z.year>=2022];orig=pd.read_parquet(ROOT/'research/results/research_limitup_spillover_results/sector_peer_panel.parquet',columns=['date','sector','band','peer_codes']);orig=orig[orig.band.eq('10%')].rename(columns={'date':'signal'});unique=z[['signal','period','sector']].drop_duplicates().merge(orig[['signal','sector','peer_codes']],on=['signal','sector'],how='left',validate='one_to_one');features=[];audit=[];store=AShareStore()
 if args.all_sectors:
  signals=z[['signal','period']].drop_duplicates();unique=signals.merge(orig[['signal','sector','peer_codes']],on='signal',how='inner',validate='one_to_many')
 for year,u in unique.groupby(unique.signal.dt.year):
  end=min(pd.Timestamp(f'{year}-12-31'),pd.Timestamp('2026-11-13'));d=store.bars(start=f'{year-1}-10-01',end=str(end.date()),columns=['ts_code','date','close','pre_close','adj_factor','up_limit','turnover_rate']);d['adjusted']=d.close*d.adj_factor
  px=d.pivot(index='date',columns='ts_code',values='adjusted').sort_index();turn=d.pivot(index='date',columns='ts_code',values='turnover_rate').reindex_like(px);close=d.pivot(index='date',columns='ts_code',values='close').reindex_like(px);pre=d.pivot(index='date',columns='ts_code',values='pre_close').reindex_like(px);lim=d.pivot(index='date',columns='ts_code',values='up_limit').reindex_like(px);calendar=px.index
  for q in u.itertuples():
   if not isinstance(q.peer_codes,str):continue
   t=calendar.get_loc(q.signal);label=pd.Period(q.period,'W-FRI');dates=calendar[(calendar>=label.start_time)&(calendar<=q.signal)];start=calendar.get_loc(dates[0]);codes=pd.Index(q.peer_codes.split(','));codes=codes.intersection(px.columns);original_n=len(codes)
   known=close.loc[dates,codes].notna().all()&lim.loc[dates,codes].gt(0).all();hit=((close.loc[dates,codes]*100).round()==(lim.loc[dates,codes]*100).round()).any();eligible=codes[known&~hit];den=len(eligible)
   if not den:continue
   r=px.loc[q.signal,eligible]/px.iloc[start-1][eligible]-1;daily=close.loc[dates,eligible]/pre.loc[dates,eligible]-1;baseline=turn.iloc[start-20:start][eligible];bmean=baseline.mean().where(baseline.notna().sum()>=15);weekturn=turn.loc[dates,eligible];activity=np.log(weekturn.mean().where(weekturn.notna().all())/bmean).replace([np.inf,-np.inf],np.nan);valid=r.notna()&daily.notna().all()&activity.notna();validcodes=eligible[valid];coverage=len(validcodes)/den;audit.append(dict(signal=q.signal,sector=q.sector,original_peers=original_n,price_known=len(codes[known]),excluded_weekly_limits=int((known&hit).sum()),nonlimit_peers=den,valid=len(validcodes),coverage=coverage))
   if len(validcodes)<5 or coverage<.8:continue
   breadth=r[validcodes].gt(0).mean();early=daily.iloc[:2][validcodes].gt(0).mean(axis=1).mean();late=daily.iloc[-2:][validcodes].gt(0).mean(axis=1).mean();features.append(dict(signal=q.signal,sector=q.sector,period=q.period,peer_breadth=breadth,early_up=early,late_up=late,diffusion=late-early,activity=activity[validcodes].median(),valid_peers=len(validcodes),coverage=coverage))
  print('YEAR',year,flush=True)
 f=pd.DataFrame(features);f.to_csv(OUT/'peer_features.csv',index=False);pd.DataFrame(audit).to_csv(OUT/'coverage_audit.csv',index=False)
 if args.all_sectors:
  (OUT/'checks.json').write_text(json.dumps(dict(sectors=int(f.sector.nunique()),industry_weeks=len(f),no_future_features=True,no_live_change=True),indent=2));print('ALL SECTORS',f.sector.nunique(),len(f));return
 z=z.merge(f.drop(columns='period'),on=['signal','sector'],how='inner',validate='many_to_one');z=z.groupby(['scope','period']).filter(lambda g:len(g)>=6);z.to_parquet(OUT/'weekly_panel.parquet',index=False);metrics=[];states=[]
 for (scope,period),g in z.groupby(['scope','period']):
  record=dict(scope=scope,period=period,signal=g.signal.iloc[0],year=g.year.iloc[0],n=len(g))
  for col in ['peer_breadth','diffusion','activity']:record[col+'_IC']=g[col].corr(g.next_return,method='spearman')
  partial=np.nan
  if len(g)>=8:
   ranks=g[['diffusion','next_return','heat','week_return','week_vol']].rank(pct=True);x=np.column_stack([np.ones(len(g)),ranks[['heat','week_return','week_vol']]]);a=ranks.diffusion-x@np.linalg.lstsq(x,ranks.diffusion,rcond=None)[0];b=ranks.next_return-x@np.linalg.lstsq(x,ranks.next_return,rcond=None)[0];partial=np.corrcoef(a,b)[0,1] if min(a.std(),b.std())>1e-12 else np.nan
  record['partial_diffusion_IC']=partial;metrics.append(record)
  # Current weekly peer breadth relative to other eligible sectors, positive activity means above prior20.
  for b in [True,False]:
   for a in [True,False]:
    v=g[((g.peer_breadth>g.peer_breadth.median())==b)&((g.activity>0)==a)]
    if len(v):states.append(dict(scope=scope,period=period,signal=g.signal.iloc[0],state=f'breadth{int(b)}_activity{int(a)}',n=len(v),relative_next=v.next_return.mean()-g.next_return.mean()))
 m=pd.DataFrame(metrics);st=pd.DataFrame(states);m.to_csv(OUT/'weekly_information.csv',index=False);st.to_csv(OUT/'states.csv',index=False);cal=pd.period_range('2022-01','2026-11',freq='M').astype(str);n=len(cal);rng=np.random.default_rng(202611193);ids=((rng.integers(n,size=(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def ci(g,col):
  if g[col].notna().sum()<12:return [np.nan,np.nan]
  a=g.assign(month=g.signal.dt.to_period('M').astype(str)).groupby('month')[col].agg(['sum','count']).reindex(cal,fill_value=0);den=a['count'].to_numpy()[ids].sum(1);v=a['sum'].to_numpy()[ids].sum(1)/np.maximum(den,1);return np.quantile(v[den>0],[.025,.975])
 summary=[]
 for scope,g in m.groupby('scope'):
  for col in ['peer_breadth_IC','diffusion_IC','activity_IC','partial_diffusion_IC']:
   lo,hi=ci(g,col);summary.append(dict(scope=scope,metric=col,weeks=int(g[col].notna().sum()),mean=g[col].mean(),ci_low=lo,ci_high=hi))
 s=pd.DataFrame(summary);s.to_csv(OUT/'summary.csv',index=False);ss=[]
 for (scope,state),g in st.groupby(['scope','state']):
  lo,hi=ci(g,'relative_next');ss.append(dict(scope=scope,state=state,weeks=len(g),relative_next=g.relative_next.mean(),ci_low=lo,ci_high=hi))
 ss=pd.DataFrame(ss);ss.to_csv(OUT/'state_summary.csv',index=False);m.groupby(['scope','year']).agg(weeks=('diffusion_IC','size'),diffusion_IC=('diffusion_IC','mean'),activity_IC=('activity_IC','mean')).to_csv(OUT/'yearly.csv')
 import statsmodels.api as sm
 fixed=[]
 for scope,g in z.groupby('scope'):
  cols=['diffusion','week_return','heat','week_vol','activity','next_return'];v=g.groupby('period')[cols].rank(pct=True)
  for iteration in range(100):
   previous=v.to_numpy(copy=True)
   for group in [g.period,g.sector]:v-=v.groupby(group).transform('mean')
   if np.max(abs(v.to_numpy()-previous))<1e-10:break
  fit=sm.OLS(v.next_return,v[['diffusion','week_return','heat','week_vol','activity']]).fit(cov_type='cluster',cov_kwds={'groups':g.signal.dt.to_period('M').astype(str)})
  for name in ['diffusion','activity']:
   lo,hi=fit.conf_int().loc[name];fixed.append(dict(scope=scope,feature=name,ETF_weeks=len(g),weeks=g.period.nunique(),sectors=g.sector.nunique(),coefficient=fit.params[name],ci_low=lo,ci_high=hi))
 pd.DataFrame(fixed).to_csv(OUT/'industry_week_controls.csv',index=False)
 lines=['# 涨停之外：普通同行的周度扩散','','主样本2022起，沿用10%带行业热度与明确一级行业映射的ETF周度池。信号在本周末，下一周首日开盘至末收盘收益。当前周至少4交易日。', '', '## 固定同行与排除涨停','','取周末既有缓存的未涨停同行代码，再剔除本周任何交易日收盘等于实际涨停价者。价格与涨停价缺失者不视为未涨停。整个当前周使用同一公司组，不因未来表现改变。有效同行≥5只，价格/成交数据有效覆盖≥80%。原缓存同行还受到历史数据筛选，不代表整个行业无偏样本。', '', '## 含义','','peer_breadth：这些普通同行本周复权收益为正的比例。diffusion：最后2交易日平均上涨比例减最前2日，正值表示近期上涨参与面较强，不证明持续趋势。activity：逐股本周平均换手/本周开始前20交易日平均换手的对数，再取同行中位数；历史至少15条有效且本周完整。不是成交额流入，也不是净资金流。', '', '## 下周信息','',s.to_string(index=False),'', '偏排名相关控制本周ETF涨幅、总体涨停热度与波动，至少8只ETF才计算；小对照池不足时缺失而非0。','', '## 参与面×成交活跃','',ss.to_string(index=False),'', '参与面高低以本周同池中位数划分，activity>0表示比自身历史活跃。条件均值不是组间显著差异，不据此制定规则。可用行业和ETF数量会变化，已保存覆盖明细。', '', '6日历月循环块5000次，未经全研究路径多重校正，旧历史非新增样本外。行业版本、固定同行筛选、缺失和退出观测偏差仍在。10%样本不能推广20%板；涨停和换手不识别主力行为。无现金账户交易成本整手，不报告账户指标，实盘不变。', '', '[完整统计](summary.csv) · [普通同行特征](peer_features.csv) · [覆盖审计](coverage_audit.csv) · [逐年](yearly.csv)']
 lines+=['','行业/周固定效应补检：同周变量排名剔除行业和周均值，标准误按自然月聚类，未充分处理跨月依赖，仍为探索。',pd.DataFrame(fixed).to_string(index=False)]
 (OUT/'普通同行扩散检验.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(feature_sector_weeks=len(f),ETF_weeks=len(z),exclude_any_weekly_closing_limit=True,no_future_peer_selection=True,no_live_change=True),indent=2));print(s.to_string(index=False));print(ss.to_string(index=False))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
