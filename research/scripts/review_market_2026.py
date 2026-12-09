"""Descriptive2026 index/industry/order-size flow review, no strategy changes."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from download_etf_full_history import Client,save
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=ROOT/'research/results/review_market_2026_results'

def main():
 OUT.mkdir(exist_ok=True);raw=OUT/'raw';raw.mkdir(exist_ok=True);api=Client()
 indices={'000001.SH':'上证指数','000300.SH':'沪深300','000905.SH':'中证500','000852.SH':'中证1000','399006.SZ':'创业板指','000688.SH':'科创50'};frames=[]
 for code,name in indices.items():
  path=raw/f'{code}_20261117.parquet'
  z=pd.read_parquet(path) if path.exists() else api.query('index_daily',ts_code=code,start_date='20251220',end_date='20261117')
  assert len(z)<6000 and z.ts_code.eq(code).all() and not z.trade_date.duplicated().any();save(z,path)
  z['date']=pd.to_datetime(z.trade_date);z['name']=name;frames.append(z)
 quotes=pd.concat(frames);cut=min(quotes.groupby('ts_code').date.max());quotes=quotes[quotes.date.le(cut)]
 available=[]
 for p in sorted((ROOT/'data/limitup_flow/daily').glob('2026????.parquet')):
  if pd.Timestamp(p.stem)<=cut and all((ROOT/f'data/limitup_flow/{kind}/{p.name}').exists() for kind in ['moneyflow','daily_basic']):available.append(p)
 cut=min(cut,pd.Timestamp(available[-1].stem));quotes=quotes[quotes.date.le(cut)];members=pd.read_parquet(ROOT/'data/industry/membership_history.parquet');members['start']=pd.to_datetime(members.in_date,errors='coerce');members['end']=pd.to_datetime(members.out_date,errors='coerce')
 sectors=[];market=[]
 for p in available:
  day=pd.Timestamp(p.stem)
  if day>cut:continue
  d=pd.read_parquet(p);f=pd.read_parquet(ROOT/'data/limitup_flow/moneyflow'/p.name)
  assert not d.ts_code.duplicated().any() and not f.ts_code.duplicated().any()
  d['ret']=d.close/d.pre_close-1;d=d[d.ret.gt(-1)&np.isfinite(d.ret)]
  f['large_net']=f.buy_lg_amount+f.buy_elg_amount-f.sell_lg_amount-f.sell_elg_amount
  f['all_classified']=sum(f[c] for c in ['buy_sm_amount','sell_sm_amount','buy_md_amount','sell_md_amount','buy_lg_amount','sell_lg_amount','buy_elg_amount','sell_elg_amount'])/2
  d=d.merge(f[['ts_code','large_net','all_classified']],on='ts_code',how='left',validate='one_to_one')
  m=members[members.start.lt(day)&(members.end.isna()|members.end.gt(day))]
  conflicts=m.groupby('ts_code').l1_code.nunique().gt(1);m=m[~m.ts_code.isin(conflicts[conflicts].index)].drop_duplicates('ts_code',keep='last')
  d=d.merge(m[['ts_code','l1_code','l1_name']],on='ts_code',how='left',validate='one_to_one')
  market.append(dict(date=day,stocks=len(d),up_fraction=d.ret.gt(0).mean(),median_return=d.ret.median(),amount_cny100m=d.amount.sum()/100000,large_net_cny100m=d.large_net.sum()/10000,flow_coverage=d.large_net.notna().mean(),classified_amount_cny100m=d.all_classified.sum()/10000))
  for name,g in d.dropna(subset=['l1_code']).groupby('l1_name'):sectors.append(dict(date=day,industry=name,stocks=len(g),return_=g.ret.mean(),up_fraction=g.ret.gt(0).mean(),amount=g.amount.sum(),large_net=g.large_net.sum(),classified_amount=g.all_classified.sum()))
 s=pd.DataFrame(sectors);market=pd.DataFrame(market);s.to_parquet(OUT/'industry_daily.parquet',index=False);market.to_csv(OUT/'market_daily.csv',index=False)
 paths=quotes.pivot(index='date',columns='name',values='close').sort_index();anchor=paths[(paths.index.year==2025)].iloc[-1];nav=paths[(paths.index.year==2026)]/anchor
 indexrows=[]
 for name in nav:
  v=nav[name];curve=np.r_[1.,v.to_numpy()];indexrows.append(dict(index=name,ytd=v.iloc[-1]-1,max_drawdown=float((curve/np.maximum.accumulate(curve)-1).min()),last_close=paths[name].iloc[-1]))
 ir=pd.DataFrame(indexrows);ir.to_csv(OUT/'index_summary.csv',index=False);nav.to_parquet(OUT/'index_nav.parquet')
 monthly=s.assign(month=s.date.dt.to_period('M').astype(str)).groupby(['month','industry']).agg(return_=('return_',lambda v:(1+v).prod()-1),large_net=('large_net','sum'),amount=('amount','sum'),classified_amount=('classified_amount','sum')).reset_index();monthly.to_csv(OUT/'industry_monthly.csv',index=False)
 yr=s.groupby('industry').agg(return_=('return_',lambda v:(1+v).prod()-1),large_net=('large_net','sum'),amount=('amount','sum'),classified_amount=('classified_amount','sum')).sort_values('return_',ascending=False);yr['flow_intensity']=yr.large_net/yr.classified_amount;yr.to_csv(OUT/'industry_ytd.csv')
 mm=market.assign(month=market.date.dt.to_period('M').astype(str)).groupby('month').agg(amount_daily=('amount_cny100m','mean'),up_fraction=('up_fraction','mean'),large_net=('large_net_cny100m','sum'));mm.to_csv(OUT/'market_monthly.csv')
 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
 fig,axes=plt.subplots(3,1,figsize=(15,15),constrained_layout=True)
 nav.plot(ax=axes[0]);axes[0].set(title='2026年指数路径（2025年最后收盘=1）',ylabel='归一化价格')
 heat=monthly.pivot(index='industry',columns='month',values='return_').reindex(yr.index);im=axes[1].imshow(heat*100,aspect='auto',cmap='RdYlGn_r',vmin=-15,vmax=15);axes[1].set_yticks(range(len(heat)),heat.index,fontsize=8);axes[1].set_xticks(range(len(heat.columns)),heat.columns,rotation=35);axes[1].set_title('行业股票日等权价格变化复利｜红涨绿跌，非可成交ETF收益');fig.colorbar(im,ax=axes[1],label='月涨跌幅（%）')
 axes[2].bar(mm.index,mm.large_net);axes[2].axhline(0,color='grey');axes[2].set(title='大单＋超大单：供应商分类的买卖额差',ylabel='亿元（非真实资金净流入）');axes[2].tick_params(axis='x',rotation=35)
 fig.suptitle('2026年市场回顾｜实际共同截止'+str(cut.date()),fontsize=16);fig.savefig(OUT/'market_review.png',dpi=140);plt.close(fig)
 lines=['# 2026年A股市场回顾','','请求截至2026-11-17；指数与股票数据实际共同截止：'+str(cut.date())+'。11月为不完整月份。本文描述样本，不把资金分类解释为主力意图或因果。',
 '', '## 观察归纳','','这段行情更接近“上半年结构性上涨，年中剧烈切换，后期缩量转弱”，不是全年持续普涨，也不是从年初一直单边下跌。主要指数截至当前均低于去年末；科创50等曾大幅上涨，其年内峰谷损失远大于年初至今净跌幅。',
 '', '行业层面，电子、银行、煤炭和公用事业等权路径年初至今仍为正，其余多数为负。科技阶段性大行情与银行等相对抗跌并存；行业每月排名变化很大，不能用全年赢家替代当时可识别的信号。',
 '', '成交额五月日均约3.20万亿元，十月约1.61万亿元；十月每日股票上涨比例均值仅37.6%，显示收缩的不只是指数涨幅，也包括参与面。11月截至当前不能与完整月份的累计资金差直接比大小。',
 '', '大单分类差每个月都为负，而价格仍出现大幅上涨阶段，说明该字段具有分类口径与交易行为背景，不能直接当作全市场净资金进出。按成交额标准化后银行负差较小，仍不足以证明特定机构在吸筹。',
 '', '| 指数 | 年初以来 | 年内观察最大回撤 |','|---|---:|---:|']
 for r in ir.itertuples():lines.append(f'| {r.index} | {r.ytd:.2%} | {r.max_drawdown:.2%} |')
 lines+=['','## 行业方向','','使用历史申万一级归属，按当天有效股票简单收益等权，再将日收益复利。行业成员和权重逐日变化，含可能无法成交的涨跌停，非官方行业指数、非策略净收益。行业归属边界保守取in_date<日期、out_date>日期，冲突归属排除。',
 '', '| 行业 | 年初以来价格路径 | 大单累计买卖差/分类成交额 |','|---|---:|---:|']
 for name,r in yr.iterrows():lines.append(f'| {name} | {r.return_:.2%} | {r.flow_intensity:.2%} |')
 lines+=['','## 每月领涨与落后','','| 月份 | 领涨三行业 | 落后三行业 | 日均成交额（亿元） | 股票平均上涨比例 | 大单分类差（亿元） |','|---|---|---|---:|---:|---:|']
 for month,g in monthly.groupby('month'):
  g=g.sort_values('return_',ascending=False);r=mm.loc[month]
  label=lambda q:'、'.join(f'{r.industry}({r.return_:+.1%})' for r in q.itertuples())
  lines.append(f'| {month} | {label(g.head(3))} | {label(g.tail(3))} | {r.amount_daily:,.0f} | {r.up_fraction:.1%} | {r.large_net:+,.0f} |')
 lines+=['','## 资金口径与边界','','amount为千元，转换亿元除以100000；moneyflow金额为万元，转换亿元除以10000。大单差=(大单买＋超大单买)−(大单卖＋超大单卖)。这是成交规模分类，不是投资者身份，不等于ETF申赎、居民入市资金或总财富流入。每笔成交同时有买卖双方，某一分类差负也不意味着市场总资金同额流出。',
 '', '行业分类差强度分母为所有大小单买卖额合计的一半，避免仅看银行等大行业绝对额；资金流缺失不填0，覆盖见market_daily.csv。价格涨幅与大单差可能背离，不能直接推断谁在吸筹或出货。本文未核查所有政策新闻及催化事件，不根据相关性补写宏观原因。',
 '', '指数采用收盘价不含股息，基准为2025年最后有效收盘，最大回撤也纳入该年初基准。行业日收益使用close/pre_close，属于供应商前收盘口径，不等于完整现金分红总回报。历史退市和IPO、北交所覆盖及行业档案修订会影响行业等权描述。',
 '', '[市场图](market_review.png) · [行业逐月明细](industry_monthly.csv) · [成交与分类流向](market_monthly.csv)']
 (OUT/'市场回顾.md').write_text('\n'.join(lines),encoding='utf-8');print('CUTOFF',cut);print(ir.to_string(index=False));print(yr[['return_','flow_intensity']].to_string());print(mm.to_string())

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
