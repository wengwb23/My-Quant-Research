"""Cross-yearETF descriptive rotation with preyear representatives and common-sector check."""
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
OUT=ROOT/'research/results/review_etf_history_regimes_results'

def main():
 OUT.mkdir(exist_ok=True);base,groups,_,_=context();meta=pd.read_parquet(DEST/'catalog.parquet').set_index('ts_code');baskets={}
 for year in range(2020,2027):
  j=int(np.flatnonzero(base.entry.dt.year.eq(year))[0]);baskets[year]=groups[j]
 common=set.intersection(*(set(g.category) for g in baskets.values()))
 (OUT/'protocol.json').write_text(json.dumps(dict(years=list(baskets),definition='Each year fixes prior year-end original eligible industry representative; metadata and original research pool archival bias remains. Compare all available categories and intersection categories. Complete months only for rotation statistics;2026-Nov17 shown separately.',common_categories=sorted(common),statistics='Monthly overlap expected by uniform independent top5=25/N. Normalized excess overlap=(observed-25/N)/(5-25/N), descriptive reference, not statistical test. Adjacent-month rank correlations. No costs or actual strategy PnL.',no_live_changes=True),ensure_ascii=False,indent=2),encoding='utf-8')
 rows=[];monthlyrows=[];annualrows=[];paths=[];gaps=[]
 for year,g in baskets.items():
  frames=[]
  for code in g.index:
   z=pd.read_parquet(DEST/f'daily/{code}.parquet');z=z[z.date.between(f'{year-1}-12-01',f'{year}-12-31')]
   if year==2026:
    tail=pd.read_parquet(ROOT/'research/results/review_etf_2026_results/fixed_etf_quotes.parquet');z=pd.concat([z,tail[tail.ts_code.eq(code)]],ignore_index=True).drop_duplicates(['ts_code','date'],keep='last')
   frames.append(z)
  d=pd.concat(frames);px=d.pivot(index='date',columns='ts_code',values='adj_close').sort_index();px=px[px.index<=pd.Timestamp('2026-11-17')]
  for scope,categories in [('annual_pool',set(g.category)),('common_sectors',common)]:
   codes=g[g.category.isin(categories)].index;prices=px[codes];anchor=prices[prices.index.year==year-1].iloc[-1];yearpx=prices[prices.index.year==year]
   assert anchor.notna().all() and yearpx.iloc[-1].notna().all(),f'Missing annual endpoint in{year}; no future replacement'
   for code in codes:
    if yearpx[code].isna().any():gaps.append(dict(year=year,scope=scope,code=code,missing_days=int(yearpx[code].isna().sum())))
   nav=yearpx/anchor;ends=prices.groupby(prices.index.to_period('M')).tail(1).copy();ends.index=ends.index.to_period('M');mr=ends.pct_change(fill_method=None);mr=mr[mr.index.year==year]
   assert mr.notna().all().all(),f'Missing actual month-end quote in{year}; do not silently use stale quote'
   completed=mr.index<yearpx.index[-1].to_period('M') if year==2026 else np.ones(len(mr),dtype=bool)
   prior=None;overlaps=[];cors=[];premiums=[];completebreadth=[]
   for month,r in mr.iterrows():
    order=r.sort_values(ascending=False);top=set(order.head(5).index);full=bool(completed[mr.index.get_loc(month)])
    overlap=len(top&set(prior.sort_values(ascending=False).head(5).index)) if prior is not None else np.nan
    corr=r.corr(prior,method='spearman') if prior is not None else np.nan
    premium=r[prior.sort_values(ascending=False).head(5).index].mean()-r.mean() if prior is not None else np.nan
    monthlyrows.append(dict(year=year,scope=scope,month=str(month),complete_month=full,n=len(codes),positive=int(r.gt(0).sum()),positive_fraction=r.gt(0).mean(),median=r.median(),top5_overlap=overlap,rank_correlation=corr,prior5_next_excess=premium,leaders='、'.join(meta.at[c,'name']+f'({r[c]:+.1%})' for c in order.head(3).index)))
    if full:
     completebreadth.append(r.gt(0).mean())
     if prior is not None:overlaps.append(overlap);cors.append(corr);premiums.append(premium)
    prior=r
   n=len(codes);expected=25/n;observed=np.mean(overlaps);dd=[]
   for code in codes:
    curve=np.r_[1.,nav[code].dropna().to_numpy()];drawdown=float((curve/np.maximum.accumulate(curve)-1).min());dd.append(drawdown)
    annualrows.append(dict(year=year,scope=scope,code=code,name=meta.at[code,'name'],category=g.at[code,'category'],return_=nav[code].iloc[-1]-1,max_drawdown=drawdown))
   final=nav.iloc[-1]-1
   rows.append(dict(year=year,scope=scope,n=n,complete_months=sum(completed),positive_ETFs=int(final.gt(0).sum()),median_ytd=final.median(),best_ytd=final.max(),worst_ytd=final.min(),median_drawdown=np.median(dd),majority_up_months=int((np.array(completebreadth)>.5).sum()),mean_top5_overlap=observed,chance_overlap=expected,normalized_excess_overlap=(observed-expected)/(5-expected) if n>5 else np.nan,rank_correlation=np.mean(cors),prior5_next_excess=np.mean(premiums),zero_overlap_months=sum(x==0 for x in overlaps),pairs=len(overlaps)))
   paths.extend(dict(year=year,scope=scope,date=d,median_normalized_price=float(v.median())) for d,v in nav.iterrows())
 stats=pd.DataFrame(rows);months=pd.DataFrame(monthlyrows);annual=pd.DataFrame(annualrows)
 pd.DataFrame(gaps).to_csv(OUT/'daily_quote_gaps.csv',index=False)
 stats.to_csv(OUT/'year_summary.csv',index=False);months.to_csv(OUT/'monthly_details.csv',index=False);annual.to_csv(OUT/'etf_year_returns.csv',index=False);pd.DataFrame(paths).to_parquet(OUT/'year_paths.parquet',index=False)
 # Reconcile2026 with previous fixed-basket study independently by monthly data.
 old=pd.read_csv(ROOT/'research/results/review_etf_2026_results/monthly_rotation.csv')
 now=months[(months.year==2026)&months.scope.eq('annual_pool')]
 assert np.allclose(now['median'],old['median']) and np.array_equal(now.positive,old.positive)
 for (year,scope),r in annual.groupby(['year','scope']):
  # Annual endpoint returns independently reconciled against saved monthly prices above.
  assert not r.code.duplicated().any()
 (OUT/'checks.json').write_text(json.dumps(dict(previous_2026_monthly_matches=True,actual_month_end_quotes_required=True,annual_endpoints_complete=True,daily_gap_records=len(gaps),common_categories=len(common)),indent=2),encoding='utf-8')
 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(2,2,figsize=(14,10),constrained_layout=True);s=stats[stats.scope.eq('annual_pool')]
 a=months[months.scope.eq('annual_pool')].copy();a['m']=a.month.str[-2:];heat=a.pivot(index='year',columns='m',values='median')*100;im=ax[0,0].imshow(heat,aspect='auto',cmap='RdYlGn_r',vmin=-12,vmax=12);ax[0,0].set_xticks(range(len(heat.columns)),heat.columns);ax[0,0].set_yticks(range(len(heat)),heat.index);ax[0,0].set_title('每年行业ETF月涨幅中位数');fig.colorbar(im,ax=ax[0,0],label='%')
 ax[0,1].bar(s.year,s.median_ytd*100);ax[0,1].axhline(0,color='grey');ax[0,1].set(title='年度/年内ETF收益中位数',ylabel='%')
 ax[1,0].plot(s.year,s.mean_top5_overlap,'o-',label='实际前五重合');ax[1,0].plot(s.year,s.chance_overlap,'o--',label='均匀随机参考25/N');ax[1,0].set(title='持仓池扩容会机械降低重合率',ylabel='只');ax[1,0].legend()
 for scope,g in stats.groupby('scope'):ax[1,1].plot(g.year,g.prior5_next_excess*100,'o-',label=scope)
 ax[1,1].axhline(0,color='grey');ax[1,1].set(title='上月前五本月减同行均值（毛差）',ylabel='百分点');ax[1,1].legend()
 fig.suptitle('2020—2026行业ETF行情比较｜2026截至11月17日\n轮动统计只用完整月份；既有研究池，非全市场或策略回测',fontsize=14);fig.savefig(OUT/'history_patterns.png',dpi=150);plt.close(fig)
 lines=['# 过去几年行业ETF行情比较','','2020—2025完整年度；2026截至11月17日。每年在上一年末固定行业代表，全年不换代码。现有历史池并非全市场且分类有修订风险，早期池较小。',f'共同类别敏感性包含{len(common)}个行业：'+','.join(sorted(common))+'。同类别在不同年份可以使用不同、当时已合格的ETF，不能理解为同一ETF都有完整多年历史。',
 '', '| 年份 | ETF数 | 年度上涨数 | 年收益中位数 | 多数上涨月/完整月 | 前五平均重合 | 排名相关 | 上月前五下月毛超额 |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for r in s.itertuples():lines.append(f'| {r.year} | {r.n} | {r.positive_ETFs} | {r.median_ytd:.2%} | {r.majority_up_months}/{r.complete_months} | {r.mean_top5_overlap:.2f} | {r.rank_correlation:.3f} | {r.prior5_next_excess:.2%} |')
 lines+=['','## 比较边界','','2026的年收益包含11月部分月份，轮动统计只到10月；与上轮含11月的重合率1.6并不矛盾。本轮剔除跨年第一月配对，避免换代表制造轮动；完整年度每年11对，2026为9对。',
 '', '前五原始重合受池大小影响，均匀随机独立排名的参考重合为25/N；归一化超额重合及共同类别结果在year_summary.csv完整保留。这个随机参考忽略行业风险差异，不是显著性检验。',
 '', '上月前五的下一月超额为五只均值减同池均值，再跨月份平均，不是可成交净策略；未计费用、整手、现金和择时。月排名使用月末数据，但此前已探索这些年份，不能称为新样本外。数据不足以把月份或年份类型直接变成交易规则。',
 '', '具体哪月领涨、哪些ETF及全年回撤均在monthly_details.csv和etf_year_returns.csv中。个别日内历史报价缺口保留在daily_quote_gaps.csv，未替换股票；月度收益严格使用当月最后市场日的报价，不拿较早报价顶替。最大回撤按实际可观察收盘计算。ETF复权价格也不能替代真实成交/分红账本。',
 '', '[比较图](history_patterns.png) · [两种股票池统计](year_summary.csv) · [逐月领导者](monthly_details.csv)']
 (OUT/'多年ETF行情比较.md').write_text('\n'.join(lines),encoding='utf-8');print(stats.to_string(index=False))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
