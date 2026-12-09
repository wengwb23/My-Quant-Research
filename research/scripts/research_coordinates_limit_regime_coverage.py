"""Like-for-like peer-coordinate recalculation with10% versus10%+20% stocks."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,pandas as pd
from a_share_store import AShareStore
OUT=ROOT/'research/results/research_coordinates_limit_regime_coverage_results'

def main():
 OUT.mkdir(exist_ok=True)
 (OUT/'protocol.json').write_text(json.dumps(dict(scope='Previous broad1870catalogscreen,354effectiveETF/112benchmarktextgroups/20sectors. Do not change ETFdefinition or P. Recalculate industryD/H on rawstocks with samealgorithm for10only and10+20.',cohort='Signal-date historicalmembers, conflictlabels removed. Candidate Friday actual limitband10 or20 from quoted prices. Both versions exclude anycurrentweek closingupperlimit, require entireweek prices/limitbounds and turnover; prior20mean>=15valid. >=5valid,>=80%pre-exclusion nonlimit candidates; unknownmissing not zero.',comparison='Both versions on exactly sameETFsignal intersection. Allproducts coverage only; laggedliquidity benchmarktextrepresentatives and sector-equal primary. Originalold10cache differs in filters, so not attribute all differences to adding20.',inference='6calendar month circularblocks5000, paired changes in meanrankIC. Old reusedhistory no multipleadjustment; no livechanges or account claims.'),indent=2))
 base=ROOT/'research/results/research_coordinates_broad_universe_results';products=pd.read_parquet(base/'all_product_panel.parquet');needed=products[['signal','period','sector']].drop_duplicates();mem=pd.read_parquet(ROOT/'data/industry/membership_history.parquet');mem['start']=pd.to_datetime(mem.in_date);mem['finish']=pd.to_datetime(mem.out_date);store=AShareStore();rows=[];audit=[]
 for year,u in needed.groupby(needed.signal.dt.year):
  end=min(pd.Timestamp(f'{year}-12-31'),pd.Timestamp('2026-11-13'));d=store.bars(start=f'{year-1}-10-01',end=str(end.date()),columns=['ts_code','date','close','pre_close','adj_factor','up_limit','down_limit','turnover_rate']);d['px']=d.close*d.adj_factor
  def wide(c):return d.pivot(index='date',columns='ts_code',values=c).sort_index()
  px=wide('px');cl=wide('close');pr=wide('pre_close');up=wide('up_limit');dn=wide('down_limit');turn=wide('turnover_rate');calendar=px.index
  for signal,group in u.groupby('signal'):
   period=group.period.iloc[0];week=calendar[(calendar>=pd.Period(period,'W-FRI').start_time)&(calendar<=signal)];start=calendar.get_loc(week[0]);ratio=up.loc[signal]/pr.loc[signal]-1;tol=.005/pr.loc[signal]+.0001;band10=(ratio-.1).abs()<=tol;band20=(ratio-.2).abs()<=tol;currentvalid=up.loc[signal].gt(dn.loc[signal])&dn.loc[signal].gt(0)&pr.loc[signal].gt(0)
   m=mem[mem.start.lt(signal)&(mem.finish.isna()|mem.finish.gt(signal))].copy();amb=m.groupby('ts_code').l1_code.nunique();m=m[~m.ts_code.isin(amb[amb>1].index)].drop_duplicates('ts_code');bysector=m.groupby('l1_code').ts_code.apply(list)
   for sector in group.sector:
    if sector not in bysector:continue
    codes=pd.Index(bysector[sector]).intersection(px.columns)
    for definition,band in [('10only',band10),('10plus20',band10|band20)]:
     cc=codes[(currentvalid&band).reindex(codes).fillna(False)];known=cl.loc[week,cc].notna().all()&up.loc[week,cc].gt(dn.loc[week,cc]).all()&dn.loc[week,cc].gt(0).all();hit=((cl.loc[week,cc]*100).round()==(up.loc[week,cc]*100).round()).any();cohort=cc[known&~hit];den=len(cohort)
     if not den:continue
     dayret=cl.loc[week,cohort]/pr.loc[week,cohort]-1;prior=turn.iloc[start-20:start][cohort];avg=prior.mean().where(prior.notna().sum()>=15);now=turn.loc[week,cohort];h=np.log(now.mean().where(now.notna().all())/avg).replace([np.inf,-np.inf],np.nan);valid=dayret.notna().all()&h.notna();validcodes=cohort[valid];coverage=len(validcodes)/den;audit.append(dict(signal=signal,sector=sector,definition=definition,band_candidates=len(cc),known_price=int(known.sum()),nonlimit_candidates=den,valid=len(validcodes),coverage=coverage))
     if len(validcodes)<5 or coverage<.8:continue
     early=dayret.iloc[:2][validcodes].gt(0).mean().mean();late=dayret.iloc[-2:][validcodes].gt(0).mean().mean();rows.append(dict(signal=signal,period=period,sector=sector,definition=definition,D=late-early,H=h[validcodes].median(),n=len(validcodes),coverage=coverage,added20=int(band20.reindex(validcodes).fillna(False).sum())))
  print('YEAR',year,flush=True)
 f=pd.DataFrame(rows);f.to_csv(OUT/'sector_peer_features.csv',index=False);pd.DataFrame(audit).to_csv(OUT/'stock_coverage_audit.csv',index=False);joined=products.drop(columns=['D','H']).merge(f,on=['signal','period','sector'],how='inner',validate='many_to_many');complete=f.groupby(['signal','sector']).definition.nunique();keys=complete[complete==2].index;joined=joined[pd.MultiIndex.from_frame(joined[['signal','sector']]).isin(keys)];joined.to_parquet(OUT/'matched_product_panel.parquet',index=False)
 records=[];coverage=[]
 for definition,z in joined.groupby('definition'):
  reps=z.sort_values(['signal','key','liquidity','code'],ascending=[True,True,False,True]).drop_duplicates(['signal','key']);sector=reps.groupby(['period','signal','sector']).agg(P=('P','median'),D=('D','first'),H=('H','first'),next_return=('next_return','mean')).reset_index()
  for scope,p in [('benchmark_text_groups',reps),('sector_equal',sector)]:
   for period,g in p.groupby('period'):
    if len(g)<6:continue
    r=dict(definition=definition,scope=scope,period=period,signal=g.signal.iloc[0],n=len(g))
    for a,b in [('P','D'),('P','H'),('D','H'),('P','next_return'),('D','next_return'),('H','next_return')]:r[a+'_'+b]=g[a].corr(g[b],method='spearman')
    records.append(r)
  coverage.append(dict(definition=definition,products=z.code.nunique(),text_groups=z.key.nunique(),sectors=z.sector.nunique(),weeks=z.period.nunique(),ETF_weeks=len(z),mean_peer_n=z.n.mean(),added20mean=z.added20.mean()))
 m=pd.DataFrame(records);m.to_csv(OUT/'weekly_information.csv',index=False);pd.DataFrame(coverage).to_csv(OUT/'coverage_summary.csv',index=False);cal=pd.period_range('2022-01','2026-11',freq='M').astype(str);n=len(cal);rng=np.random.default_rng(202611200);ids=((rng.integers(n,size=(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n];sums=[]
 def ci(g,col):
  t=g.assign(month=g.signal.dt.to_period('M').astype(str)).groupby('month')[col].agg(['sum','count']).reindex(cal,fill_value=0);den=t['count'].to_numpy()[ids].sum(1);b=t['sum'].to_numpy()[ids].sum(1)/np.maximum(den,1);return np.quantile(b[den>0],[.025,.975])
 for keys,g in m.groupby(['definition','scope']):
  for metric in ['P_D','P_H','D_H','P_next_return','D_next_return','H_next_return']:
   lo,hi=ci(g,metric);sums.append(dict(definition=keys[0],scope=keys[1],metric=metric,weeks=int(g[metric].notna().sum()),mean=g[metric].mean(),ci_low=lo,ci_high=hi))
 s=pd.DataFrame(sums);s.to_csv(OUT/'summary.csv',index=False);delta=[]
 for scope,g in m.groupby('scope'):
  a=g[g.definition.eq('10only')].set_index(['signal','period']);b=g[g.definition.eq('10plus20')].set_index(['signal','period']);common=a.index.intersection(b.index)
  for metric in ['P_D','P_H','D_H','D_next_return','H_next_return']:
   diff=(b.loc[common,metric]-a.loc[common,metric]).rename('difference').reset_index();lo,hi=ci(diff,'difference');delta.append(dict(scope=scope,metric=metric,weeks=len(diff),difference=diff.difference.mean(),ci_low=lo,ci_high=hi))
 pd.DataFrame(delta).to_csv(OUT/'paired_changes.csv',index=False);m.assign(year=m.signal.dt.year).groupby(['definition','scope','year']).agg(weeks=('period','size'),P_D=('P_D','mean'),D_IC=('D_next_return','mean'),H_IC=('H_next_return','mean')).to_csv(OUT/'yearly.csv')
 lines=['# 三坐标测量：加入20%制度股票','','保持价格P与前轮全目录筛选不变，从本地股票仓库重算两版D/H：仅10%制度、10%+20%制度。先取两版均有效的行业—周交集，再在完全相同ETF样本比较，防止把池变化当成测量改善。', '', '## 同一计算规则','','以信号日真实涨停价/昨收价识别10%或20%制度，按历史行业归属选候选；本周任一天收盘涨停者剔除，两版都要求周内价格/涨停边界有效，同行≥5、有效特征覆盖≥80%，换手历史20日至少15条。D=末2日上涨股票比例−前2日；H=逐股本周平均换手相对周前20日均值的对数，再取同行中位数。', '', '这两版都重新计算，因此不能将它们与旧10%缓存的全部差异归因20%：旧版还含不同先验历史筛选。制度改变、异常涨跌幅、IPO无涨跌幅、ST及30%板不在本轮对照内。行业代理仍不是ETF实际持仓。', '', '## 覆盖','',pd.DataFrame(coverage).to_string(index=False),'', '## 坐标关系与未来关系','',s.to_string(index=False),'', '## 同池加入20%的配对变化','',pd.DataFrame(delta).to_string(index=False),'', '全产品只报告覆盖。统计按基准文本代表与行业等权，文本组不是已核实指数代码；日期/行业相关不能因增加产品伪增样本。单周特征和下周收益分离，旧历史非新增样本外；6日历月区块5000次，未作全研究路径校正。无完整账户、费用整手，不报告账户绩效指标，实盘不变。', '', '[覆盖](coverage_summary.csv) · [股票审计](stock_coverage_audit.csv) · [配对变化](paired_changes.csv) · [逐年](yearly.csv) · [同行特征](sector_peer_features.csv)']
 (OUT/'三坐标的制度覆盖检验.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(same_ETF_sample_both_definitions=True,features_signal_known=True,no_live_change=True),indent=2));print(pd.DataFrame(coverage).to_string(index=False));print(s.to_string(index=False));print(pd.DataFrame(delta).to_string(index=False))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
