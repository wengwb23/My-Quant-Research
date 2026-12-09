"""Validate absolute versus market-relative meaning without claiming new rank alpha."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,pandas as pd
from a_share_store import AShareStore
OUT=ROOT/'research/results/research_coordinate_market_reference_results'

def main():
 OUT.mkdir(exist_ok=True)
 (OUT/'protocol.json').write_text(json.dumps(dict(universe='Same broad354ETF/112textgroups/20industry matched10plus20 panel;193weeklysignals2022-2026. Market stock reference all locally observed eligible10or20% ordinary stocks, not only mapped20sectors.',reference='P:300ETF same2daylogreturn,500ETF sensitivity. D/H:allmarketnonlimitpeers, samealgorithm and thresholds as sectorcoordinates. Both references known signalclose.',identity='P_rel=P-Pmarket,D_rel=D-Dmarket,H_rel=H-Hmarket. Sameweek commonconstants leave crosssection ranks and nextreturn rankIC EXACTLY unchanged. Meaning validation not new factor optimization.',limits='Market-relative not beta-neutral or statistical orthogonality; proxies and exclusions shape results. Oldhistory no OOS or livechanges.'),indent=2))
 source=ROOT/'research/results/research_coordinates_limit_regime_coverage_results';allp=pd.read_parquet(source/'matched_product_panel.parquet');p=allp[allp.definition.eq('10plus20')].copy();signals=p[['signal','period']].drop_duplicates();store=AShareStore();rows=[]
 for year,u in signals.groupby(signals.signal.dt.year):
  end=min(pd.Timestamp(f'{year}-12-31'),pd.Timestamp('2026-11-13'));d=store.bars(start=f'{year-1}-10-01',end=str(end.date()),columns=['ts_code','date','close','pre_close','up_limit','down_limit','turnover_rate'])
  def wide(col):return d.pivot(index='date',columns='ts_code',values=col).sort_index()
  cl=wide('close');pr=wide('pre_close');up=wide('up_limit');dn=wide('down_limit');turn=wide('turnover_rate');calendar=cl.index
  for q in u.itertuples():
   week=calendar[(calendar>=pd.Period(q.period,'W-FRI').start_time)&(calendar<=q.signal)];start=calendar.get_loc(week[0]);ratio=up.loc[q.signal]/pr.loc[q.signal]-1;tol=.005/pr.loc[q.signal]+.0001;band=((ratio-.1).abs()<=tol)|((ratio-.2).abs()<=tol);candidate=cl.columns[band&(up.loc[q.signal]>dn.loc[q.signal])&(dn.loc[q.signal]>0)&(pr.loc[q.signal]>0)];known=cl.loc[week,candidate].notna().all()&up.loc[week,candidate].gt(dn.loc[week,candidate]).all()&dn.loc[week,candidate].gt(0).all();hit=((cl.loc[week,candidate]*100).round()==(up.loc[week,candidate]*100).round()).any();codes=candidate[known&~hit];daily=cl.loc[week,codes]/pr.loc[week,codes]-1;prior=turn.iloc[start-20:start][codes];avg=prior.mean().where(prior.notna().sum()>=15);cur=turn.loc[week,codes];h=np.log(cur.mean().where(cur.notna().all())/avg).replace([np.inf,-np.inf],np.nan);valid=daily.notna().all()&h.notna();cc=codes[valid];coverage=len(cc)/len(codes)
   assert len(cc)>=5 and coverage>=.8
   rows.append(dict(signal=q.signal,period=q.period,candidate_n=len(candidate),nonlimit_n=len(codes),valid_n=len(cc),coverage=coverage,D_market=daily.iloc[-2:][cc].gt(0).mean().mean()-daily.iloc[:2][cc].gt(0).mean().mean(),H_market=h[cc].median()))
  print('YEAR',year,flush=True)
 market=pd.DataFrame(rows);raw=pd.read_parquet(ROOT/'research/results/research_etf_A_time_scales_results/input_prices.parquet');px=raw.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
 for q in market.itertuples():
  t=px.index.get_loc(q.signal)
  for label,code in [('300','510300.SH'),('500','510500.SH')]:market.loc[q.Index,'P_market'+label]=np.log(px.iloc[t][code]/px.iloc[t-2][code])
 market.to_csv(OUT/'market_coordinates.csv',index=False);p=p.merge(market,on=['signal','period'],validate='many_to_one');p['P_relative']=p.P-p.P_market300;p['P_relative500']=p.P-p.P_market500;p['D_relative']=p.D-p.D_market;p['H_relative']=p.H-p.H_market;p.to_parquet(OUT/'absolute_relative_panel.parquet',index=False);representatives=p.sort_values(['signal','key','liquidity','code'],ascending=[True,True,False,True]).drop_duplicates(['signal','key']);sector=representatives.groupby(['signal','period','sector']).agg(P=('P','median'),D=('D','first'),H=('H','first'),next_return=('next_return','mean'),P_market300=('P_market300','first'),P_market500=('P_market500','first'),D_market=('D_market','first'),H_market=('H_market','first')).reset_index();changes=[];information=[];common=[]
 for scope,data in [('benchmark_text_groups',representatives),('sector_equal',sector)]:
  for name in ['P','D','H']:data[name+'_relative']=data[name]-data[{'P':'P_market300','D':'D_market','H':'H_market'}[name]]
  for signal,g in data.groupby('signal'):
   for name in ['P','D','H']:
    old=g[name].rank();new=g[name+'_relative'].rank();assert np.allclose(old,new);rawic=g[name].corr(g.next_return,method='spearman');relic=g[name+'_relative'].corr(g.next_return,method='spearman');assert np.isclose(rawic,relic,equal_nan=True);changes.append(dict(scope=scope,signal=signal,axis=name,positive_raw=g[name].gt(0).mean(),positive_relative=g[name+'_relative'].gt(0).mean(),label_changed=((g[name]>0)!=(g[name+'_relative']>0)).mean()));information.append(dict(scope=scope,signal=signal,axis=name,raw_IC=rawic,relative_IC=relic))
    common.append(dict(scope=scope,signal=signal,axis=name,industry_mean=g[name].mean(),market=g[{'P':'P_market300','D':'D_market','H':'H_market'}[name]].iloc[0]))
 c=pd.DataFrame(changes);i=pd.DataFrame(information);c.to_csv(OUT/'weekly_label_changes.csv',index=False);i.to_csv(OUT/'rank_invariance.csv',index=False);summary=c.groupby(['scope','axis']).agg(weeks=('signal','size'),positive_raw=('positive_raw','mean'),positive_relative=('positive_relative','mean'),label_changed=('label_changed','mean'));summary.to_csv(OUT/'label_summary.csv');common=pd.DataFrame(common);cs=[]
 for (scope,axis),g in common.groupby(['scope','axis']):cs.append(dict(scope=scope,axis=axis,weeks=len(g),time_correlation=g.industry_mean.corr(g.market)))
 pd.DataFrame(cs).to_csv(OUT/'market_common_relation.csv',index=False);refs=[]
 for signal,g in representatives.groupby('signal'):refs.append(dict(signal=signal,price_label_change_300_vs500=((g.P-g.P_market300>0)!=(g.P-g.P_market500>0)).mean()))
 pd.DataFrame(refs).to_csv(OUT/'benchmark_sensitivity.csv',index=False);c.assign(year=c.signal.dt.year).groupby(['scope','axis','year']).label_changed.mean().to_csv(OUT/'yearly_labels.csv')
 coverage=dict(products=int(p.code.nunique()),benchmark_text_groups=int(p.key.nunique()),industries=int(p.sector.nunique()),weeks=int(p.signal.nunique()),first_signal=str(p.signal.min().date()),last_signal=str(p.signal.max().date()),last_outcome=str(p.exit.max().date()),market_stock_n_mean=float(market.valid_n.mean()),market_stock_n_min=int(market.valid_n.min()),market_stock_n_max=int(market.valid_n.max()),market_coverage_min=float(market.coverage.min()));(OUT/'coverage.json').write_text(json.dumps(coverage,indent=2))
 lines=['# 三坐标有效性：绝对状态与相对市场状态','','沿用此前全目录审查后的同一ETF池，三坐标10%+20%观察定义不变。先区分测量/描述有效性与未来收益预测，不能将定义更清楚当作新增交易优势。','',json.dumps(coverage,ensure_ascii=False,indent=2),'', '## 全市场参照','','P_market为沪深300ETF同期最后2交易日对数收益，另用中证500作敏感性。它是宽基代理，不代表唯一真实市场因子。D/H_market以本地全市场真实10%或20%限幅候选股票计算，不限制在映射20个行业；排除本周任何收盘涨停者，与行业版使用同样的周内完整行情、换手和历史覆盖标准。它描述普通同行市场，不是含涨停者的全体A股。', '', '## 两套含义','','绝对坐标回答：价格是否上涨、普通同行末周参与面是否扩大、交易相对自身历史是否活跃。相对坐标为行业坐标减市场坐标，回答是否比参照更强；P_relative不是β对冲，D/H差不是统计正交。市场热与行业相对强可以同时存在，也可以相反。', '', summary.to_string(),'','## 排名不变是数学恒等式','','同一周从所有行业分数减同一个市场数，不会改变行业排名，故与下一周收益的截面排名相关完全不变。程序逐周验证。这不是新因子，更不能把“相对化”后的标签改变解释为预测力提升。', '', '## 共同变化的描述关联','',pd.DataFrame(cs).to_string(index=False),'', '这里是行业均值与市场参照的时间相关，重叠股票和共同价格会自然产生关联，不是外生机制证据，没有置信区间或因果识别。300换500的标签敏感性另存。', '', '股票数据至2026-11-13，非今天实时；有限ETF映射、退市/缺失及行业版本偏差仍存在。193周旧历史不是新增样本外。无账户交易成本整手，不报告账户绩效指标，实盘不改。', '', '[全市场坐标](market_coordinates.csv) · [标签改变](label_summary.csv) · [排名恒等式](rank_invariance.csv) · [300/500参照敏感性](benchmark_sensitivity.csv)']
 (OUT/'三坐标的绝对与相对有效性.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(rank_invariance_verified=True,IC_invariance_verified=True,market_weekly_coverage_verified=True,no_live_change=True),indent=2));print(coverage);print(summary.to_string());print(pd.DataFrame(cs).to_string(index=False));print('300vs500labelchange',pd.DataFrame(refs).price_label_change_300_vs500.mean())

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
