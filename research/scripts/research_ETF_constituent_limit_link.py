"""Benchmark constituent-weight transmission, with stale-snapshot bounds."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,pandas as pd
from a_share_store import AShareStore
OUT=ROOT/'research/results/research_ETF_constituent_limit_link_results'
INDEX={'159930.SZ':'000928.SH','515220.SH':'399998.SZ','512980.SH':'399971.SZ','515050.SH':'931079.CSI','159766.SZ':'930633.CSI','515250.SH':'399976.SZ'}

def main():
 OUT.mkdir(exist_ok=True)
 (OUT/'protocol.json').write_text(json.dumps(dict(scope='Six existing exactETF-benchmark pairs fixed before this round,2022+weekly. Selected mechanismsample, not fullETFmarket.',weights='Quarterly indexweights proxy, snapshot<=signalweekstart-31calendar days, age<=150days. Frozen through week. Not actualfundholdings or verified publicationvintage; lag does not prove availability. No currentweights applied to history.',limits='Actualclose-upprice matched10%primary vs10or20%parallel. Sameconstituents countdensity vs snapshot-weightdensity; incomplete quote/limit coverage missing, >=95%weight/80%names required every day. Normalize by validquotedweight, disclose.',test='Sameweek price association vs nextweek open-close rankIC. Same-date sixETF panels>=4; weightedheat partial controlling countheat/currentETFreturn >=5. Fixed grossdiagnostics no livechange.'),indent=2))
 w=pd.read_parquet(ROOT/'research/results/research_etf_three_drivers_v2_results/index_weights.parquet');w['date']=pd.to_datetime(w.trade_date);codes=sorted(w.con_code.unique());store=AShareStore();bars=store.bars(codes=codes,start='2022-01-01',end='2026-11-13',columns=['ts_code','date','close','pre_close','up_limit','down_limit']);close=bars.pivot(index='date',columns='ts_code',values='close').sort_index();pre=bars.pivot(index='date',columns='ts_code',values='pre_close').reindex_like(close);up=bars.pivot(index='date',columns='ts_code',values='up_limit').reindex_like(close);down=bars.pivot(index='date',columns='ts_code',values='down_limit').reindex_like(close)
 frames=[]
 for code in list(INDEX)+['510300.SH']:
  d=pd.read_parquet(ROOT/f'data/etf_full_history_2010/daily/{code}.parquet');frames.append(d[['ts_code','date','adj_close','open','close']])
 etf=pd.concat(frames);px=etf.pivot(index='date',columns='ts_code',values='adj_close').sort_index();op=etf.pivot(index='date',columns='ts_code',values='open').reindex_like(px);cl=etf.pivot(index='date',columns='ts_code',values='close').reindex_like(px);cal=px.index[(px.index>=pd.Timestamp('2022-01-01'))&(px.index<=pd.Timestamp('2026-11-13'))];weeks=[(label,pd.DatetimeIndex(d)) for label,d in pd.Series(cal,index=cal).groupby(cal.to_period('W-FRI'))];rows=[];audit=[];daily=[]
 for (label,ds),(nextlabel,ns) in zip(weeks[:-1],weeks[1:]):
  if nextlabel.ordinal!=label.ordinal+1 or len(ds)<4 or label.start_time.year!=label.end_time.year:continue
  before=px.index[px.index<ds[0]][-1];signal=ds[-1];entry=ns[0];exit=ns[-1]
  for code,index in INDEX.items():
   choices=w[w.index_code.eq(index)&w.date.le(ds[0]-pd.Timedelta(days=31))];date=choices.date.max()
   if pd.isna(date) or (ds[0]-date).days>150:continue
   ww=choices[choices.date.eq(date)].drop_duplicates('con_code').set_index('con_code').weight/100;assert .98<=ww.sum()<=1.02;ww=ww/ww.sum();cc=ww.index;ct=close.reindex(index=ds,columns=cc);pr=pre.reindex(index=ds,columns=cc);ul=up.reindex(index=ds,columns=cc);dl=down.reindex(index=ds,columns=cc);valid=ct.notna()&pr.gt(0)&ul.gt(dl)&dl.gt(0);weightcoverage=valid@ww;namecoverage=valid.mean(axis=1);good=weightcoverage.ge(.95).all() and namecoverage.ge(.8).all();audit.append(dict(code=code,index=index,period=str(label),weight_date=date,signal=signal,age_days=(ds[0]-date).days,weight_sum=ww.sum(),min_weight_coverage=weightcoverage.min(),min_name_coverage=namecoverage.min(),eligible=bool(good)))
   if not good:continue
   hit=(ct*100).round().eq((ul*100).round())&valid;ratio=ul/pr-1;tol=.005/pr+.0001;band10=(ratio-.1).abs()<=tol;band20=(ratio-.2).abs()<=tol
   values=px.loc[[before,signal,entry,exit],code]
   if not values.notna().all() or pd.isna(op.loc[entry,code]):continue
   now=px.loc[signal,code]/px.loc[before,code]-1;future=px.loc[exit,code]/px.loc[entry,code]*cl.loc[entry,code]/op.loc[entry,code]-1
   for definition,mask in [('10pct',hit&band10),('10plus20',hit&(band10|band20))]:
    countdensity=(mask.sum(axis=1)/valid.sum(axis=1)).mean();weighted=((mask@ww)/weightcoverage).mean();ever=mask.any();everweight=ww[ever].sum();events=int(mask.to_numpy().sum());rows.append(dict(code=code,index=index,period=str(label),signal=signal,entry=entry,exit=exit,year=signal.year,definition=definition,constituents=len(cc),countdensity=countdensity,weighted_heat=weighted,ever_limit_weight=everweight,unique_limits=int(ever.sum()),events=events,week_return=now,next_return=future,weight_age=(ds[0]-date).days))
    for day in ds:daily.append(dict(code=code,date=day,period=str(label),definition=definition,limit_count=int(mask.loc[day].sum()),limit_snapshot_weight=float(mask.loc[day]@ww),quoted_weight=weightcoverage.loc[day]))
 z=pd.DataFrame(rows);z.to_csv(OUT/'weekly_constituent_heat.csv',index=False);pd.DataFrame(daily).to_csv(OUT/'daily_weighted_heat.csv',index=False);pd.DataFrame(audit).to_csv(OUT/'weight_audit.csv',index=False);info=[]
 for (definition,period),g in z.groupby(['definition','period']):
  if len(g)<4:continue
  row=dict(definition=definition,period=period,signal=g.signal.iloc[0],n=len(g),count_IC=g.countdensity.corr(g.next_return,method='spearman'),weighted_IC=g.weighted_heat.corr(g.next_return,method='spearman'),contemporaneous_IC=g.weighted_heat.corr(g.week_return,method='spearman'));row['IC_difference']=row['weighted_IC']-row['count_IC'];partial=np.nan
  if len(g)>=5:
   r=g[['weighted_heat','countdensity','week_return','next_return']].rank(pct=True);x=np.column_stack([np.ones(len(g)),r[['countdensity','week_return']]]);a=r.weighted_heat-x@np.linalg.lstsq(x,r.weighted_heat,rcond=None)[0];b=r.next_return-x@np.linalg.lstsq(x,r.next_return,rcond=None)[0];partial=np.corrcoef(a,b)[0,1] if min(a.std(),b.std())>1e-12 else np.nan
  row['partial_weighted_IC']=partial;info.append(row)
 m=pd.DataFrame(info);m.to_csv(OUT/'weekly_information.csv',index=False);cal=pd.period_range('2022-01','2026-11',freq='M').astype(str);n=len(cal);rng=np.random.default_rng(202611197);ids=((rng.integers(n,size=(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n];sums=[]
 for definition,g in m.groupby('definition'):
  for metric in ['count_IC','weighted_IC','IC_difference','partial_weighted_IC','contemporaneous_IC']:
   t=g.assign(month=g.signal.dt.to_period('M').astype(str)).groupby('month')[metric].agg(['sum','count']).reindex(cal,fill_value=0);den=t['count'].to_numpy()[ids].sum(1);v=t['sum'].to_numpy()[ids].sum(1)/np.maximum(den,1);lo,hi=np.quantile(v[den>0],[.025,.975]);sums.append(dict(definition=definition,metric=metric,weeks=int(g[metric].notna().sum()),mean=g[metric].mean(),ci_low=lo,ci_high=hi))
 s=pd.DataFrame(sums);s.to_csv(OUT/'summary.csv',index=False);z.groupby(['definition','code']).agg(weeks=('period','size'),mean_countdensity=('countdensity','mean'),mean_weighted_heat=('weighted_heat','mean'),mean_ever_limit_weight=('ever_limit_weight','mean'),mean_weight_age=('weight_age','mean')).to_csv(OUT/'ETF_summary.csv');m.assign(year=m.signal.dt.year).groupby(['definition','year']).agg(weeks=('weighted_IC','size'),weighted_IC=('weighted_IC','mean'),count_IC=('count_IC','mean')).to_csv(OUT/'yearly.csv')
 lines=['# 涨停股到ETF：指数成分权重传导','','六只固定且指数精确匹配ETF：159930/000928、515220/399998、512980/399971、515050/931079、159766/930633、515250/399976。这是此前研究选择的机制样本，不是全市场或原行业代表池，不能与此前收益直接比较。', '', '## 权重边界','','使用历史季度指数权重，日期不晚于信号周开始前31日、年龄≤150日，整周冻结。它不是ETF每日真实持仓，也不是已验证的原始发布版本；滞后31日不能自动证明当时可获取。再平衡、价格漂移及现金可能造成差异。', '', '每个交易日需≥95%快照权重且≥80%成分股具有有效行情/涨停价，权重完整性98%—102%后归一化。缺失不当作没涨停。权重热度=收盘涨停成分权重/有效报价权重的周内日均值；家数密度=涨停家数/有效报价家数的周内日均值，两者同成分同日期比较。另留周内曾涨停成分的去重权重。', '', '## 10%与20%涨停带','','按实际涨停价识别，分别报告10%以及10%+20%；不使用固定涨幅门槛代替。股票涨停只表示事件，权重热度才接近其在指数中的影响，但不能据此推断资金净流入或计算真实贡献。', '', '## 信息结果','',s.to_string(index=False),'', '未来标签下周开盘至末收盘，至少4只ETF有完整特征；偏相关至少5只，同时控制家数密度和当周ETF收益，截面很小。同期相关只说明热点与已经发生的ETF变化是否同步，不是预测。', '', '6日历月循环块5000次，重复旧历史、多指标未全路径校正，非新样本外。样本少、ETF选择、旧快照与成员变化限制仍在。未模拟账户、交易成本及整手，不报告账户绩效，实盘不变。', '', '[成分周热度](weekly_constituent_heat.csv) · [权重年龄与覆盖](weight_audit.csv) · [逐ETF](ETF_summary.csv) · [逐年](yearly.csv)']
 (OUT/'涨停与ETF成分权重传导.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(weekly_ETF_definition_rows=len(z),weight_age_upper=150,minimum_snapshot_lag_days=31,actual_index_proxy_not_ETF_holdings=True,no_live_change=True),indent=2));print(s.to_string(index=False));print(z.groupby('definition')[['countdensity','weighted_heat','ever_limit_weight','weight_age']].mean().to_string())

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
