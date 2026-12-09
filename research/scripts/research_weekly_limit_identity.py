"""Distinguish repeated limit-up names from weekly recruitment of new names."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,pandas as pd
from a_share_store import AShareStore
OUT=ROOT/'research/results/research_weekly_limit_identity_results'

def main():
 OUT.mkdir(exist_ok=True)
 (OUT/'protocol.json').write_text(json.dumps(dict(universe='2022+10%actualclosinglimit, historicaldailyindustry intervals, oldeligibleweeklyETFpanel. Stock identity source rawlocalwarehouse, cached industry counts reconciled.',features='Eventcount is stockdays,unique distinctcodes, repeat_share=1-unique/events. Late_new_share=last2daycodes absent first2 /last2daycodes, missing if no late limits. Priorweek setretention needs exactcalendaradjacency.',tests='Prespecified eventminimum3 primary5sensitivity; at least6ETF per week. Partialrepeat rankIC controls currentETFreturn,weeklylimitdensity,eventcount,peer_diffusion; at least10ETF. Observe futureETF not trade limitstocks.',limits='Nominations turnover not capital flows/newinvestors, repeat_share is not consecutiveboardcount. Historicalmembershipversion uncertain, oldsample multipletests unadjusted; no live change.'),indent=2))
 store=AShareStore();mem=pd.read_parquet(ROOT/'data/industry/membership_history.parquet');mem['start']=pd.to_datetime(mem.in_date);mem['finish']=pd.to_datetime(mem.out_date);eventframes=[];countframes=[];daycal=[]
 for year in range(2022,2027):
  end=min(pd.Timestamp(f'{year}-12-31'),pd.Timestamp('2026-11-13'));d=store.bars(start=f'{year}-01-01',end=str(end.date()),columns=['ts_code','date','close','pre_close','up_limit','down_limit']);daycal.extend(d.date.unique());valid=d.up_limit.gt(0)&d.down_limit.gt(0)&d.up_limit.gt(d.down_limit)&d.pre_close.gt(0);band=((d.up_limit/d.pre_close-1-.1).abs()<=.005/d.pre_close+.0001);isup=(d.close*100).round().eq((d.up_limit*100).round());d=d[valid&band&isup][['ts_code','date']].copy();d=d[d.ts_code.str.match(r'^(?:00|30)\d{4}\.SZ$|^6\d{5}\.SH$|^\d{6}\.BJ$')]
  joined=d.merge(mem[['ts_code','l1_code','start','finish']],on='ts_code',how='inner');joined=joined[joined.start.lt(joined.date)&(joined.finish.isna()|joined.finish.gt(joined.date))];amb=joined.groupby(['date','ts_code']).l1_code.nunique();bad=amb[amb>1].index;joined=joined[~pd.MultiIndex.from_frame(joined[['date','ts_code']]).isin(bad)].drop_duplicates(['date','ts_code']);eventframes.append(joined[['date','ts_code','l1_code']]);print('YEAR',year,'limitstockdays',len(joined),flush=True)
 events=pd.concat(eventframes).rename(columns={'l1_code':'sector'});events['period']=events.date.dt.to_period('W-FRI').astype(str);events.to_parquet(OUT/'closing_limit_events.parquet',index=False);calendar=pd.DatetimeIndex(sorted(set(daycal)));cache=pd.read_parquet(ROOT/'research/results/research_weekly_ETF_limit_heat_results/daily_industry_heat_input.parquet');cache=cache[cache.date.dt.year>=2022];counts=events.groupby(['date','sector']).size().rename('replayed_up');reconcile=cache[['date','sector','up']].merge(counts,on=['date','sector'],how='left');reconcile['replayed_up']=reconcile.replayed_up.fillna(0);reconcile['matches']=reconcile.up.eq(reconcile.replayed_up);reconcile.to_csv(OUT/'daily_count_reconciliation.csv',index=False)
 assert reconcile.matches.all(),'Newstockidentitysource differs from oldindustrycounts; do not combine silently'
 features=[];sets={}
 for (sector,period),g in events.groupby(['sector','period']):
  label=pd.Period(period,'W-FRI');days=calendar[(calendar>=label.start_time)&(calendar<=label.end_time)]
  if len(days)<4:continue
  known=cache[cache.sector.eq(sector)&cache.date.isin(days)]
  if set(known.date)!=set(days):continue
  counts=g.ts_code.value_counts();early=set(g[g.date.isin(days[:2])].ts_code);late=set(g[g.date.isin(days[-2:])].ts_code);allcodes=set(g.ts_code);sets[(sector,period)]=allcodes;features.append(dict(sector=sector,period=period,event_count=len(g),unique_stocks=len(allcodes),repeat_share=1-len(allcodes)/len(g),top1_share=counts.iloc[0]/len(g),late_new_share=len(late-early)/len(late) if late else np.nan,early_count=len(early),late_count=len(late)))
 f=pd.DataFrame(features)
 for i,q in f.iterrows():
  prev=str(pd.Period(q.period,'W-FRI')-1);old=sets.get((q.sector,prev));current=sets[(q.sector,q.period)];f.loc[i,'priorweek_retention']=len(current&old)/len(current|old) if old else np.nan
 f.to_csv(OUT/'identity_features.csv',index=False);base=pd.read_parquet(ROOT/'research/results/research_weekly_peer_diffusion_results/weekly_panel.parquet');z=base.merge(f,on=['sector','period'],how='inner',validate='many_to_one');z.to_parquet(OUT/'identity_weekly_panel.parquet',index=False);rows=[]
 for minimum in [3,5]:
  for (scope,period),g in z[z.event_count>=minimum].groupby(['scope','period']):
   if len(g)<6:continue
   row=dict(minimum=minimum,scope=scope,period=period,signal=g.signal.iloc[0],year=g.year.iloc[0],n=len(g))
   for col in ['repeat_share','late_new_share','priorweek_retention','top1_share']:row[col+'_IC']=g[col].corr(g.next_return,method='spearman')
   partial=np.nan
   if len(g)>=10:
    rank=g[['repeat_share','next_return','week_return','heat','event_count','diffusion']].rank(pct=True);x=np.column_stack([np.ones(len(g)),rank[['week_return','heat','event_count','diffusion']]]);a=rank.repeat_share-x@np.linalg.lstsq(x,rank.repeat_share,rcond=None)[0];b=rank.next_return-x@np.linalg.lstsq(x,rank.next_return,rcond=None)[0];partial=np.corrcoef(a,b)[0,1] if min(a.std(),b.std())>1e-12 else np.nan
   row['partial_repeat_IC']=partial;rows.append(row)
 m=pd.DataFrame(rows);m.to_csv(OUT/'weekly_information.csv',index=False);cal=pd.period_range('2022-01','2026-11',freq='M').astype(str);n=len(cal);rng=np.random.default_rng(202611196);ids=((rng.integers(n,size=(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n];sums=[]
 for (minimum,scope),g in m.groupby(['minimum','scope']):
  for col in ['repeat_share_IC','late_new_share_IC','priorweek_retention_IC','top1_share_IC','partial_repeat_IC']:
   t=g.assign(month=g.signal.dt.to_period('M').astype(str)).groupby('month')[col].agg(['sum','count']).reindex(cal,fill_value=0);den=t['count'].to_numpy()[ids].sum(1);b=t['sum'].to_numpy()[ids].sum(1)/np.maximum(den,1);lo,hi=np.quantile(b[den>0],[.025,.975]) if g[col].notna().sum()>=12 else [np.nan,np.nan];sums.append(dict(minimum=minimum,scope=scope,metric=col,weeks=int(g[col].notna().sum()),mean=g[col].mean(),ci_low=lo,ci_high=hi,mean_ETFs=g.n.mean()))
 s=pd.DataFrame(sums);s.to_csv(OUT/'summary.csv',index=False);m.groupby(['minimum','scope','year']).agg(weeks=('repeat_share_IC','size'),repeat_IC=('repeat_share_IC','mean'),new_IC=('late_new_share_IC','mean')).to_csv(OUT/'yearly.csv')
 lines=['# 周度热度的股票身份：重复还是换人？','','实际收盘涨停价按分匹配，只保留约10%涨停带，历史行业归属按当日区间判断。2022至2026-11-13本地股票数据，分析仍限既有周度ETF配对及行业映射。逐日行业涨停数与原缓存精确对账，不匹配就停止。', '', '## 指标含义','','repeat_share=1−周内涨停股票去重数/涨停股票日数。它衡量重复出现，不等于连续涨停或同一主力反复操作。top1_share为出现最多的一只占股票日数比例。late_new_share为后2个交易日涨停名单中未在前2日出现的比例；不是首次涨停率，也可能是中间一天出现过的股票。跨周留存为本周与上周名单交集/并集，要求精确相邻日历周，没有上周事件时缺失，不补零。', '', '当前周需至少4交易日、行业每日缓存完整。事件数至少3为主、至少5为固定敏感性；只在至少6只ETF有相应事件特征时计算，不能推广到无涨停或冷门行业。', '', '## 下周ETF信息','',s.to_string(index=False),'', '未来收益下周开盘至末收盘；先每周截面排名相关，再按周平均。偏相关控制本周ETF涨幅、涨停密度、总事件数与普通同行扩散，至少10只ETF。部分子池不够，不强行计算。旧历史探索、多指标未全路径多重校正，6日历月循环块5000次，非真正新样本外。', '', '重复程度和换人程度可反映样本结构、行业规模、波动制度或信息传播，并不直接识别资金身份。少量事件时指标离散且噪声大，保留门槛敏感性，不选择收益最高门槛。无费用整手现金账户，不报告账户绩效，实盘不改。', '', '[逐周身份指标](identity_features.csv) · [每日对账](daily_count_reconciliation.csv) · [完整统计](summary.csv) · [逐年](yearly.csv)']
 (OUT/'热度的重复与换人检验.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(limit_stockdays=len(events),daily_counts_reconcile=True,identity_sector_weeks=len(f),weekly_information_rows=len(m),no_live_change=True),indent=2));print(s.to_string(index=False))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
