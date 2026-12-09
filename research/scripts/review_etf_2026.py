"""Fixed preyear ETF industry basket; descriptive rotation, not a new strategy."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import pandas as pd,numpy as np
from research_etf_frozen_validation import context
from download_etf_full_history import Client,DEST,paged
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=ROOT/'research/results/review_etf_2026_results'

def main():
 OUT.mkdir(exist_ok=True);b,groups,_,_=context();j=int(np.flatnonzero(b.entry.dt.year.eq(2026))[0]);g=groups[j];codes=list(g.index);meta=pd.read_parquet(DEST/'catalog.parquet').set_index('ts_code');api=Client();tails={}
 for endpoint in ['fund_daily','fund_adj']:
  frames=[]
  for day in ['20261116','20261117']:
   z=paged(api,endpoint,DEST/f'snapshots/{endpoint}/{day}.parquet',trade_date=day)
   assert len(z)>0 and z.trade_date.eq(day).all();frames.append(z)
  tails[endpoint]=pd.concat(frames)
 tail=tails['fund_daily'].merge(tails['fund_adj'][['ts_code','trade_date','adj_factor']],on=['ts_code','trade_date'],validate='one_to_one');tail['date']=pd.to_datetime(tail.trade_date);tail['adj_close']=tail.close*tail.adj_factor
 frames=[]
 for code in codes:
  z=pd.read_parquet(DEST/f'daily/{code}.parquet');z=z[z.date.ge('2025-12-01')]
  z=pd.concat([z,tail[tail.ts_code.eq(code)]],ignore_index=True).drop_duplicates(['ts_code','date'],keep='last');frames.append(z)
 d=pd.concat(frames);px=d.pivot(index='date',columns='ts_code',values='adj_close').sort_index();cut=px[px.index.year==2026].dropna().index.max();px=px.loc[:cut];anchor=px[px.index.year==2025].iloc[-1]
 monthly=px.groupby(px.index.to_period('M')).last().pct_change(fill_method=None);monthly=monthly[monthly.index.year==2026];annual=px.iloc[-1]/anchor-1
 table=[];prior=None
 for month,row in monthly.iterrows():
  order=row.dropna().sort_values(ascending=False);top=set(order.head(5).index)
  table.append(dict(month=str(month),positive=int(row.gt(0).sum()),count=int(row.notna().sum()),median=row.median(),top5_overlap_with_previous=len(top&prior) if prior is not None else np.nan,prior_top5_next_excess=row[list(prior)].mean()-row.mean() if prior is not None else np.nan,leaders='、'.join(meta.at[c,'name']+f'({order[c]:+.1%})' for c in order.head(3).index)))
  prior=top
 summary=pd.DataFrame(table);summary.to_csv(OUT/'monthly_rotation.csv',index=False)
 monthly.rename(columns=meta.name.to_dict()).to_csv(OUT/'etf_monthly_returns.csv');annual.rename('return_').to_frame().join(meta[['name']]).join(g[['category']]).sort_values('return_',ascending=False).to_csv(OUT/'etf_ytd.csv')
 d.to_parquet(OUT/'fixed_etf_quotes.parquet',index=False)
 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(figsize=(14,11),constrained_layout=True);heat=monthly.T;im=ax.imshow(heat*100,aspect='auto',cmap='RdYlGn_r',vmin=-15,vmax=15);ax.set_yticks(range(len(heat)),[meta.at[c,'name'] for c in heat.index],fontsize=8);ax.set_xticks(range(len(heat.columns)),[str(x) for x in heat.columns],rotation=35);fig.colorbar(im,ax=ax,label='月度复权价格涨跌（%）');ax.set_title('2026固定行业ETF篮子的轮动｜截至'+str(cut.date())+'\n年初既有研究池的行业代表；11月不完整，非全市场排名');fig.savefig(OUT/'etf_rotation.png',dpi=140);plt.close(fig)
 lines=['# 2026行业ETF轮动回顾','','实际共同截止'+str(cut.date())+'。使用原历史研究池2025年末确定的'+str(len(codes))+'个行业代表，全年固定代码，避免用全年赢家事后选代表。仍受既有研究池、静态分类和历史数据修订限制，不声称全市场ETF完整排名。',
 '', '收益使用复权收盘价，年初基准为2025最后交易日。不能将复权价用于成交；不是扣费策略收益。11月未完，不把月度排名持久性等同可预测性。',
 '', '| 月份 | 上涨ETF/篮子数 | 涨幅中位数 | 前五与上月重合数 | 上月前五本月减篮子均值 | 当月前三 |','|---|---:|---:|---:|---:|---|']
 for r in summary.itertuples():lines.append(f'| {r.month} | {r.positive}/{r.count} | {r.median:.2%} | {r.top5_overlap_with_previous} | {r.prior_top5_next_excess:.2%} | {r.leaders} |')
 lines+=['','这些是同一历史池的事后描述，不是独立样本外；上月前五用当月开始前已知排名，但这里未检验具体成交、成本、仓位及多重研究选择，不能据均值构造新策略。ETF成交量也不等于基金申购；份额变动还需排除拆分合并，本文未声称资金净流入。',
 '', '[行业ETF月度热图](etf_rotation.png) · [逐ETF年内数据](etf_ytd.csv) · [逐月数据](monthly_rotation.csv)']
 (OUT/'ETF市场回顾.md').write_text('\n'.join(lines),encoding='utf-8');print('CUTOFF',cut,'ETF',len(codes));print(summary.to_string(index=False));print(annual.sort_values(ascending=False).to_string())

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
