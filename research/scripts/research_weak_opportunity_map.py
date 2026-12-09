"""Broad stock/industry/ETF opportunity map, hindsight winners separated from prior leaders."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from a_share_store import AShareStore
from research_weak_theme_continuation import block_interval
OUT=ROOT/'research/results/research_weak_opportunity_map_results'


def main():
 OUT.mkdir(exist_ok=True)
 market=pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet');market['date']=pd.to_datetime(market.trade_date);market=market.set_index('date').sort_index();cal=market.index;market['past20']=market.close/market.close.shift(20)-1
 weeks=pd.Series(cal,index=cal).groupby(cal.to_period('W-FRI')).agg(['first','last','size'])
 m=pd.read_parquet(ROOT/'data/industry/membership_history.parquet').copy();m['start']=pd.to_datetime(m.in_date);m['end']=pd.to_datetime(m.out_date)
 store=AShareStore();pieces=[]
 for year in range(2020,2027):pieces.append(store.bars(start=f'{year}-01-01',end=min(f'{year}-12-31','2026-11-13'),columns=['ts_code','date','open','close','adj_factor','amount']))
 b=pd.concat(pieces,ignore_index=True);b['c']=b.close*b.adj_factor;b['o']=b.open*b.adj_factor
 dates=cal[(cal>=b.date.min())&(cal<=b.date.max())];px=b.pivot(index='date',columns='ts_code',values='c').reindex(dates);op=b.pivot(index='date',columns='ts_code',values='o').reindex(dates);amount=b.pivot(index='date',columns='ts_code',values='amount').reindex(dates);del b,pieces
 prior20=px/px.shift(20)-1;history=px.notna().cumsum();sector_rows=[];coverage=[];stock_year=[];prediction=[];all_codes=set();all_industries=set();overlap=0
 # All observed future stock labels retained for descriptive rankings, not fed into selection.
 for week,w in weeks.iterrows():
  signal=w['last']
  if signal not in dates or w['size']<4 or market.at[signal,'past20']>=0 or week+1 not in weeks.index:continue
  membership=m[m.start.le(signal)&(m.end.isna()|m.end.gt(signal))].sort_values('start');overlap+=int(membership.ts_code.duplicated().sum());membership=membership.drop_duplicates('ts_code',keep='last').set_index('ts_code')
  eligible=px.loc[signal].gt(0)&amount.loc[signal].gt(0)&history.loc[signal].ge(60)&prior20.loc[signal].notna();codes=px.columns[eligible&px.columns.isin(membership.index)]
  if len(codes)<100:continue
  all_codes.update(codes);all_industries.update(membership.loc[codes,'l1_code']);entry=weeks.loc[week+1,'first']
  for h in [1,4]:
   if week+h not in weeks.index:continue
   exit=weeks.loc[week+h,'last']
   if exit not in dates or entry not in dates or entry>=exit:continue
   ret=px.loc[exit,codes]/op.loc[entry,codes]-1
   tradable_quote=amount.loc[entry,codes].gt(0)&amount.loc[exit,codes].gt(0)&op.loc[entry,codes].gt(0)&px.loc[exit,codes].gt(0);ret=ret.where(tradable_quote)
   a=pd.DataFrame(dict(code=codes,return_value=ret.to_numpy(),past20=prior20.loc[signal,codes].to_numpy(),industry=membership.loc[codes,'l1_code'].to_numpy(),industry_name=membership.loc[codes,'l1_name'].to_numpy(),name=membership.loc[codes,'name'].to_numpy()))
   market_future=market.at[exit,'close']/market.at[entry,'open']-1
   coverage.append(dict(signal=signal,horizon=h,eligible=len(a),known=a.return_value.notna().sum(),missing=a.return_value.isna().sum(),industries=a.industry.nunique(),future_market=market_future))
   for industry,g in a.groupby('industry'):
    # This selector is determined before examining future labels.
    chosen=g.sort_values(['past20','code'],ascending=[False,True]).head(int(np.ceil(len(g)*.2)))
    observed=g.dropna(subset=['return_value'])
    if len(observed)<10:continue
    sector_rows.append(dict(signal=signal,horizon=h,industry=industry,industry_name=g.industry_name.iloc[0],eligible=len(g),known=len(observed),missing=len(g)-len(observed),gross=observed.return_value.mean(),median=observed.return_value.median(),up_fraction=observed.return_value.gt(0).mean(),future_market=market_future,excess_price_index=observed.return_value.mean()-market_future))
    valid=g.return_value.notna().all()
    if valid:prediction.append(dict(signal=signal,horizon=h,industry=industry,leader_return=chosen.return_value.mean(),baseline=g.return_value.mean(),gain=chosen.return_value.mean()-g.return_value.mean(),eligible=len(g)))
   a['signal']=signal;a['year']=signal.year;a['horizon']=h;stock_year.append(a[['year','horizon','code','name','industry','industry_name','return_value']])
 f=pd.DataFrame(sector_rows);f.to_csv(OUT/'industry_dates.csv',index=False);c=pd.DataFrame(coverage);c.to_csv(OUT/'coverage_dates.csv',index=False);pr=pd.DataFrame(prediction);pr.to_csv(OUT/'prior_leader_industry_dates.csv',index=False)
 allstocks=pd.concat(stock_year,ignore_index=True);sg=allstocks.groupby(['year','horizon','code','name','industry','industry_name']).agg(observations=('return_value','count'),gross=('return_value','mean'),positive=('return_value',lambda x:x.gt(0).sum()/x.notna().sum() if x.notna().any() else np.nan)).reset_index();sg.to_csv(OUT/'stock_yearly.csv',index=False)
 sg[sg.observations.ge(8)].sort_values(['year','horizon','gross'],ascending=[True,True,False]).groupby(['year','horizon']).head(15).to_csv(OUT/'hindsight_stock_winners.csv',index=False)
 industry=f.assign(year=f.signal.dt.year).groupby(['year','horizon','industry','industry_name']).agg(dates=('signal','size'),gross=('gross','mean'),median=('median','mean'),up_fraction=('up_fraction','mean'),excess=('excess_price_index','mean')).reset_index();industry.to_csv(OUT/'industry_yearly.csv',index=False)
 leaders=pr.groupby(['signal','horizon'])[['leader_return','baseline','gain']].mean().reset_index();summary=[]
 for h,g in leaders.groupby('horizon'):
  lo,hi=block_interval(g,'gain');summary.append(dict(horizon=h,dates=len(g),leader_return=g.leader_return.mean(),baseline=g.baseline.mean(),gain=g.gain.mean(),low=lo,high=hi))
 pd.DataFrame(summary).to_csv(OUT/'prior_leader_summary.csv',index=False)
 # All existing A-share ETF index representatives; index groups deduplicated before future outcomes.
 etf=pd.read_parquet(ROOT/'research/results/research_weak_market_winners_results/broad_signal_panel.parquet');etf=etf[etf.weak&~etf.key.str.contains('AH',case=False)].copy();etf['year']=etf.signal.dt.year;ep=[]
 for h in [1,4]:
  g=etf.groupby(['year','key']).agg(observations=(f'return_{h}','count'),gross=(f'return_{h}','mean'),positive=(f'return_{h}',lambda x:x.gt(0).sum()/x.notna().sum() if x.notna().any() else np.nan),ETF=('code','nunique')).reset_index();g['horizon']=h;ep.append(g)
 eg=pd.concat(ep,ignore_index=True);eg.to_csv(OUT/'ETF_yearly.csv',index=False);eg[eg.observations.ge(8)].sort_values(['year','horizon','gross'],ascending=[True,True,False]).groupby(['year','horizon']).head(15).to_csv(OUT/'hindsight_ETF_winners.csv',index=False)
 cov=dict(stock_source_codes=px.shape[1],eligible_stocks=len(all_codes),industries=len(all_industries),stock_signal_dates=c.signal.nunique(),stock_first_signal=str(c.signal.min().date()),stock_last_signal=str(c.signal.max().date()),stock_label_end='2026-11-13',stock_membership_overlaps_latest_start_resolution=overlap,ETF_source_catalog=1283,ETF_weak_codes=etf.code.nunique(),ETF_weak_index_groups=etf.key.nunique(),ETF_weak_dates=etf.signal.nunique(),ETF_first_signal=str(etf.signal.min().date()),ETF_last_signal=str(etf.signal.max().date()),no_live_change=True,no_new_OOS=True)
 (OUT/'coverage.json').write_text(json.dumps(cov,ensure_ascii=False,indent=2),encoding='utf-8')
 report=['# 弱市机会地图：行业、ETF与个股','',
 '央国企保留备选，不以其身份限制本轮。弱市=信号CSI300过去20日收益负；股票2020起本地全市场，ETF用所有相关历史指数代表，按当时可观察信息入池。不同资产历史长度分开，弱市不等于未来也跌。','',
 '## 两种问题分开','',
 '行业/ETF/个股赢家表为事后描述，绝不能直接当买入名单。事前验证固定为行业内过去20日最强前20%等权对比同池均值；先选再查标签，只在该行业全部标签已知时作相同支持比较，未来缺失不替换。','',pd.DataFrame(summary).to_markdown(index=False),'',
 '## 覆盖','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','',
 '股票至少60个已有报价，当前正价/成交额、20日收益可算，行业按历史in/out。至少10个可观察未来标签的行业才作行业描述；描述性行业均值仅基于可观察报价，不是可交易行业篮子，缺失数单列。分类区间若重叠，按当时已开始且起始日较新的记录解析并记录数量；静态下载历史仍不能完全还原公告版本。','',
 'ETF代表按既有事前流动性/同指数去重，AH混合类别排除；早年品种和行业覆盖少，不将其解释为现有全行业历史。ETF名义指数/主题高度相关，更多产品非独立行情。股票2010—2019行情缺失，不虚构十年。个股未来涨跌停、停牌与实际成交不保证，事后最强个股仅研究标签。','',
 '股票复权收益近似含分红调整，行业超额以CSI300价格指数作描述基准（并非严格同分红口径），不用于Alpha；ETF与股票收益不能跨池直接宣称谁更容易赚钱。本轮冻结11月13日成熟标签，不是最新行情。','',
 '无连续账户，费用、印花税、整手、股息税未入账，年化/夏普/Alpha/Beta/回撤修复/换手及四档现金回测不适用。重叠四周、旧历史反复尝试、多重比较未校正；无实盘/看板修改。','',
 '[行业分年](industry_yearly.csv) · [ETF分年](ETF_yearly.csv) · [个股分年](stock_yearly.csv) · [事后ETF赢家](hindsight_ETF_winners.csv) · [事后个股赢家](hindsight_stock_winners.csv) · [逐期覆盖](coverage_dates.csv)']
 (OUT/'弱市行业ETF与个股机会地图.md').write_text('\n'.join(report),encoding='utf-8');print(pd.DataFrame(summary).to_string(index=False));print(cov)

def conclude():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 f=pd.read_csv(OUT/'industry_dates.csv',parse_dates=['signal']);a=f[f.future_market.lt(0)].copy();a['year']=a.signal.dt.year
 down=a.groupby(['year','horizon','industry','industry_name']).agg(dates=('signal','size'),gross=('gross','mean'),up_fraction=('up_fraction','mean'),market=('future_market','mean')).reset_index();down.to_csv(OUT/'hindsight_market_still_down_industries.csv',index=False)
 stocks=pd.read_csv(OUT/'stock_yearly.csv');stocks['board']=np.select([stocks.code.str.endswith('.BJ'),stocks.code.str.startswith(('300','301')),stocks.code.str.startswith('688')],['北交所','创业板','科创板'],default='沪深主板')
 stocks[stocks.observations.ge(8)].sort_values('gross',ascending=False).groupby(['year','horizon','board']).head(10).to_csv(OUT/'hindsight_stock_winners_by_board.csv',index=False)
 etf=pd.read_parquet(ROOT/'research/results/research_weak_market_winners_results/broad_signal_panel.parquet');etf=etf[etf.weak&etf.market_future4.lt(0)&~etf.key.str.contains('AH',case=False)].copy();etf['year']=etf.signal.dt.year
 etf.groupby(['year','key']).agg(dates=('return_4','count'),gross=('return_4','mean')).reset_index().to_csv(OUT/'hindsight_market_still_down_ETF.csv',index=False)
 x=pd.read_csv(OUT/'industry_yearly.csv');x=x[x.horizon.eq(4)&x.year.between(2021,2026)&x.dates.ge(8)];table=x.pivot(index='industry_name',columns='year',values='gross')*100
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(figsize=(9,12),layout='constrained');vmax=float(np.nanmax(abs(table.to_numpy())));im=ax.imshow(table.to_numpy(),aspect='auto',cmap='RdYlGn',vmin=-vmax,vmax=vmax);ax.set_yticks(range(len(table)),table.index);ax.set_xticks(range(len(table.columns)),table.columns)
 for i in range(len(table)):
  for j in range(len(table.columns)):
   if np.isfinite(table.iloc[i,j]):ax.text(j,i,f'{table.iloc[i,j]:.1f}',ha='center',va='center',fontsize=8)
 ax.set_title('弱市信号后四周：各行业可观察个股平均毛收益（%）\n事后描述、非行业指数及年度账户收益');fig.colorbar(im,ax=ax,shrink=.5);fig.savefig(OUT/'industry_map.png',dpi=150);plt.close(fig)
 p=OUT/'弱市行业ETF与个股机会地图.md';text=p.read_text(encoding='utf-8')
 findings='''## 本轮发现

股票源5814代码、实际5761只/31行业，160个弱市信号周；ETF584只/404指数、387个弱市观察周，早期池小且标签未成熟时点不能计收益。行业与个股资料从2020起，ETF更长；不同支持不能混为共同回测。

事后方向轮换明显：2021煤炭/钢铁/有色；2022煤炭/房地产/石油石化等；2023通信/传媒/计算机；2024非银金融/银行；2025军工/计算机/通信；2026成熟样本医药生物/银行等。主题ETF侧2022煤炭能源、2023游戏通信设备、2026创新药生物医药突出。这是过去弱市信号后的条件均值，不是全年赢家或未来推荐；低股票上涨比例也可能靠少数大涨抬均值。

个股极值更大但不代表可赚：2023极值榜集中北交所，已分板块另存，涨跌幅/流动性/账户权限不同；名单还出现后来退市证券，不能按过去大涨追认优质。代码和名称使用档案身份，历史更名/北交所代码迁移可能未完全还原为当时下单标识。极端复权涨幅未逐笔完成公司行动审计，只作研究线索。

事前规则失败必须保留：固定在行业内追过去20日最强前20%股票，一周平均毛收益约-0.173%，同池+0.057%，差-0.230个百分点；四周约-0.062%，同池+0.663%，差-0.726个百分点，区间[-1.224,-0.306]。在这个共同支持上，简单追涨没有抓住事后上涨空间。不能从事后赢家多，推断容易提前买到。

同时单列未来大盘仍跌的行业/ETF作为压力诊断，未来状态只可事后分组，绝不当信号。接下来要区分抗跌型、独立景气型和普涨反弹型，而不是固定买上一年的赢家。无实盘改动。

![行业机会地图](industry_map.png)

'''
 if '## 本轮发现' not in text:text=text.replace('## 两种问题分开',findings+'## 两种问题分开',1)
 text+='\n\n[随后大盘仍跌的行业：事后分组](hindsight_market_still_down_industries.csv) · [对应ETF](hindsight_market_still_down_ETF.csv) · [按交易板块分开的事后个股榜](hindsight_stock_winners_by_board.csv)。\n';p.write_text(text,encoding='utf-8')

if __name__=='__main__':
 main();conclude()
