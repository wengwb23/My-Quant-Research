"""Wide ETF coverage, benchmark-text grouping and sector-equal coordinates."""
from pathlib import Path
import json,re
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_coordinates_broad_universe_results'
RULES=[('bank','801780.SI','银行'),('securities','801790.SI','证券|券商'),('healthcare','801150.SI','医药|医疗|生物|创新药'),('defense','801740.SI','军工|国防'),('media','801760.SI','传媒|游戏|影视|动漫'),('electronics','801080.SI','电子|半导体|芯片'),('software','801750.SI','软件|计算机'),('metals','801050.SI','有色|稀土'),('coal','801950.SI','煤炭'),('steel','801040.SI','钢铁'),('auto','801880.SI','汽车'),('appliances','801110.SI','家电'),('agriculture','801010.SI','农业|养殖|畜牧'),('realestate','801180.SI','房地产|地产'),('chemicals','801030.SI','化工'),('environment','801970.SI','环保'),('utilities','801160.SI','电力|公用事业'),('transport','801170.SI','交通运输|物流'),('telecom','801770.SI','通信'),('industry_machinery','801890.SI','机械')]

def main():
 OUT.mkdir(exist_ok=True)
 protocol=dict(universe='Scan1870ETFcatalog, retain historical-listed domestic stock sector/thematicETF with unambiguous L1textmap and observed peerfeatures. Current metadata is not historicalbenchmarkvintage; mapping proxy not exact holdings.',dedup='Normalize benchmarktext prefix before 指数, else full benchmarktext. Unknown keys isolated by code, not falsely deduped. This is textgroups, not certified unique indexcodes. Weekly representative highest prior60session meanamount,>=40valid; no future liquidity.',samecoordinates='P=last2ETFdailyclose logreturn; D/H retain frozen nonlimitpeer diffusion/activity from priorstudy, not substitute ETFvolume. Broader products do not add independent sector D/H. Primary2022+ inherited peercoverage.',samples='Allproducts for coverage/descriptive only; benchmarktext representatives weeklycrosssection; sector-equal aggregate mean representative returns and medianP. Fullcalendar/recentquotes no filling. Newlistings require>=60prior observations and listingasof; delisted retained until lastquote.',test='Contemporaneous P-D-H rankcorrelations and nextweek rankIC, paired sameweekly observations.6calendar monthblocks5000, oldsample no multiplicitycorrection, no livechanges.')
 (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 cat=pd.read_parquet(ROOT/'data/etf_full_history_2010/catalog.parquet');peer=pd.read_csv(ROOT/'research/results/research_allsector_peer_coordinates_results/peer_features.csv',parse_dates=['signal']);calendar=pd.read_parquet(ROOT/'research/results/research_etf_A_time_scales_results/input_prices.parquet');cal=pd.DatetimeIndex(sorted(calendar.date.unique()));cal=cal[(cal>=pd.Timestamp('2022-01-01'))&(cal<=pd.Timestamp('2026-11-13'))];weeks=[(label,pd.DatetimeIndex(v)) for label,v in pd.Series(cal,index=cal).groupby(cal.to_period('W-FRI'))];jobs=[]
 for (label,days),(nextlabel,future) in zip(weeks[:-1],weeks[1:]):
  if len(days)<4 or nextlabel.ordinal!=label.ordinal+1 or label.start_time.year!=label.end_time.year:continue
  jobs.append((str(label),days[-1],future[0],future[-1]))
 pairs=pd.DataFrame(jobs,columns=['period','signal','entry','exit']);catalog_audit=[];rows=[]
 for q in cat.itertuples():
  code=q.ts_code;name=q.name or '';bench=q.benchmark or '';text=name+' '+bench;reason='';sector=None;category=None
  if q.fund_type!='股票型':reason='non_stock_asset_class'
  elif re.search('QDII|恒生|香港|港股|沪港深|沪深港|纳斯达克|标普|美国|日本|德国|法国|海外|全球|韩国|中韩|亚太|越南|印度',text,re.I):reason='crossborder_or_mixed_market'
  elif re.search('增强|杠杆|反向|期货|期权',text):reason='special_structure_or_enhanced'
  else:
   matches=[r for r in RULES if re.search(r[2],bench or name)]
   if len(matches)!=1:reason='no_unambiguous_single_industry_proxy'
   else:category,sector,_=matches[0]
  path=ROOT/f'data/etf_full_history_2010/daily/{code}.parquet'
  if not reason and not path.exists():reason='no_daily_file'
  if not reason and sector not in set(peer.sector):reason='no_existing_peer_coordinate_for_industry'
  key=re.sub(r'\s+','',bench);key=key[:key.index('指数')+2] if '指数' in key else key;key=key or 'unknown:'+code
  audit=dict(code=code,category=category,sector=sector,benchmark=bench,benchmark_text_key=key,status=reason or 'candidate',list_date=q.list_date,delist_date=q.delist_date);catalog_audit.append(audit)
  if reason:continue
  d=pd.read_parquet(path,columns=['date','adj_close','open','close','amount']).set_index('date').sort_index();d=d[~d.index.duplicated(keep='last')];listing=pd.to_datetime(q.list_date,errors='coerce');delisting=pd.to_datetime(q.delist_date,errors='coerce');fundpeer=peer[peer.sector.eq(sector)].set_index('signal');validcount=0
  for p in pairs.itertuples():
   if p.signal not in fundpeer.index:continue
   if pd.isna(listing) or p.signal<listing or (pd.notna(delisting) and p.signal>=delisting):continue
   if not all(day in d.index for day in [p.signal,p.entry,p.exit]):continue
   past=d.loc[:p.signal].tail(61)
   if len(past)<61 or past.index[-1]!=p.signal:continue
   current=cal[(cal>=pd.Period(p.period,'W-FRI').start_time)&(cal<=p.signal)]
   if not set(current)<=set(d.index):continue
   # Actual market date two sessions before signal, never last available quote shortcut.
   pos=cal.get_loc(p.signal);prior2=cal[pos-2]
   if prior2 not in d.index:continue
   amount=d.loc[d.index<p.signal,'amount'].tail(60);liq=amount.mean() if amount.notna().sum()>=40 else np.nan
   if not np.isfinite(liq):continue
   values=d.loc[[p.signal,prior2,p.entry,p.exit],['adj_close','open','close']]
   if not np.isfinite(values).all().all() or (values<=0).any().any():continue
   feature=fundpeer.loc[p.signal];P=np.log(d.loc[p.signal,'adj_close']/d.loc[prior2,'adj_close']);nextreturn=d.loc[p.exit,'adj_close']/d.loc[p.entry,'adj_close']*d.loc[p.entry,'close']/d.loc[p.entry,'open']-1;rows.append(dict(code=code,category=category,sector=sector,key=key,period=p.period,signal=p.signal,entry=p.entry,exit=p.exit,year=p.signal.year,liquidity=liq,P=P,D=feature['diffusion'],H=feature.activity,next_return=nextreturn));validcount+=1
  audit['effective_weeks']=validcount
  if not validcount:audit['status']='candidate_but_no_eligible_week'
 a=pd.DataFrame(catalog_audit);a.to_csv(OUT/'catalog_audit.csv',index=False);z=pd.DataFrame(rows);z.to_parquet(OUT/'all_product_panel.parquet',index=False);representative=z.sort_values(['signal','key','liquidity','code'],ascending=[True,True,False,True]).drop_duplicates(['signal','key']);representative.to_parquet(OUT/'benchmark_text_representatives.parquet',index=False);sector=representative.groupby(['period','signal','entry','exit','year','sector']).agg(P=('P','median'),D=('D','first'),H=('H','first'),next_return=('next_return','mean'),products=('code','size')).reset_index();sector.to_parquet(OUT/'sector_equal_panel.parquet',index=False);metrics=[]
 for scope,data in [('benchmark_text_groups',representative),('sector_equal',sector)]:
  for period,g in data.groupby('period'):
   if len(g)<6:continue
   row=dict(scope=scope,period=period,signal=g.signal.iloc[0],year=g.year.iloc[0],n=len(g))
   for x,y in [('P','D'),('P','H'),('D','H'),('P','next_return'),('D','next_return'),('H','next_return')]:row[x+'_'+y]=g[x].corr(g[y],method='spearman')
   metrics.append(row)
 m=pd.DataFrame(metrics);m.to_csv(OUT/'weekly_information.csv',index=False);calmonths=pd.period_range('2022-01','2026-11',freq='M').astype(str);n=len(calmonths);rng=np.random.default_rng(202611198);ids=((rng.integers(n,size=(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n];sums=[]
 for scope,g in m.groupby('scope'):
  for col in ['P_D','P_H','D_H','P_next_return','D_next_return','H_next_return']:
   t=g.assign(month=g.signal.dt.to_period('M').astype(str)).groupby('month')[col].agg(['sum','count']).reindex(calmonths,fill_value=0);den=t['count'].to_numpy()[ids].sum(1);v=t['sum'].to_numpy()[ids].sum(1)/np.maximum(den,1);lo,hi=np.quantile(v[den>0],[.025,.975]);sums.append(dict(scope=scope,metric=col,weeks=int(g[col].notna().sum()),mean=g[col].mean(),ci_low=lo,ci_high=hi))
 s=pd.DataFrame(sums);s.to_csv(OUT/'summary.csv',index=False);z.groupby('year').agg(products=('code','nunique'),benchmark_text_groups=('key','nunique'),sectors=('sector','nunique'),weeks=('period','nunique'),ETF_weeks=('code','size')).to_csv(OUT/'coverage_yearly.csv');z.groupby('signal').agg(products=('code','nunique'),textgroups=('key','nunique'),sectors=('sector','nunique')).to_csv(OUT/'coverage_weekly.csv');m.groupby(['scope','year']).agg(weeks=('period','size'),P_D=('P_D','mean'),P_IC=('P_next_return','mean'),D_IC=('D_next_return','mean'),H_IC=('H_next_return','mean')).to_csv(OUT/'yearly_information.csv')
 coverage=dict(catalog=len(cat),daily_files=len(list((ROOT/'data/etf_full_history_2010/daily').glob('*.parquet'))),effective_products=int(z.code.nunique()),text_groups=int(z.key.nunique()),sectors=int(z.sector.nunique()),weeks=int(z.period.nunique()),ETF_weeks=len(z),first_signal=str(z.signal.min().date()),last_signal=str(z.signal.max().date()),last_outcome=str(z.exit.max().date()),exclusion_counts=a.status.value_counts().to_dict());(OUT/'coverage_summary.json').write_text(json.dumps(coverage,ensure_ascii=False,indent=2),encoding='utf-8')
 lines=['# 扩池验证：三坐标是否仍有同样含义？','','从全目录逐只审查，不只沿用每行业一只ETF。原坐标不改变：P为ETF最后2交易日收盘对数变动，D/H为同一历史行业普通同行扩散/换手活跃度。没有用ETF成交量替代缺失H，没有用未知成分虚构D。','',json.dumps(coverage,ensure_ascii=False,indent=2),'', '## 池与去重','','只纳入境内股票行业/主题、文本明确对应单一一级行业且既有同行坐标可用者。宽基、多行业、跨境、非股票和特殊结构分开列入排除审计；不能为增加数量混入。窄主题映射一级行业仍是代理，不代表真实成分，当前目录未验证历史基准版本，可能有分类/幸存信息偏差。油气等文本难以唯一映射者不强行并入。', '', '保留历史退市产品在退市前可用时段，新产品需至少61条当时日线；不以未来收益选择代表，要求标签端点可观察可能仍有退出观测偏差。每周基准文本组按此前60条成交额均值选代表（≥40有效）。文本组不等于已核实独立指数代码，未知基准按产品分开，报告为文本组而非指数数。', '', '同行特征已按同一算法扩充到原日缓存所有可用一级行业，证券/软件/家电不再因旧代表池缺失而排除。证券对应非银金融、软件对应计算机等，仍是宽行业代理，不能冒充真实ETF同成分。\n\n同一行业D/H被多个ETF共享，全部产品只用于覆盖审计；统计分别以基准文本组和行业等权计算，不将产品行数当独立样本。行业等权价格取代表ETF的中位推进、未来收益取代表ETF均值。两种口径都保留。', '', '## 坐标重复程度与下一周关系','',s.to_string(index=False),'', '6日历月循环块5000次，按周统计；多行业同时相关、旧历史探索未全路径校正，扩大旧池不等于真正新样本外。行业特征覆盖仅到既有股票库和早先筛选，不能声称全市场三坐标已计算。需继续扩实际基准映射和缺失行业股票特征。', '', '日线仓库截止2026-11-13，非今日实时行情；同行坐标继承此前2022起覆盖。未修改策略或看板，纯观察诊断无账户成本整手，不报告账户绩效指标。', '', '[目录排除审计](catalog_audit.csv) · [逐年覆盖](coverage_yearly.csv) · [逐周覆盖](coverage_weekly.csv) · [完整统计](summary.csv) · [逐年关系](yearly_information.csv)']
 (OUT/'三坐标扩池检验.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(historical_listing_filter=True,representatives_use_past_liquidity=True,no_duplicate_textgroup_per_signal=True,no_live_change=True),indent=2));print(json.dumps(coverage,ensure_ascii=False));print(s.to_string(index=False))

if __name__=='__main__':
 import sys
 sys.stdout.reconfigure(encoding='utf-8');main()
