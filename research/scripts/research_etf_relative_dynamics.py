"""ETF relative dynamics: all same-index products and cross-index nearest-neighbor stability."""
from pathlib import Path
from itertools import combinations
import json
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from research_weak_theme_continuation import block_interval
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_etf_relative_dynamics_results'


def main():
 OUT.mkdir(exist_ok=True)
 p=pd.read_parquet(ROOT/'research/results/research_weekly_asset_trading_coordinates_results/all_product_weekly.parquet');p=p[~p.key.str.contains('AH',case=False)].copy()
 cal=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet').trade_date)).sort_values();cal=cal[cal<=pd.Timestamp('2026-11-13')];prices={};opens={};missing=[]
 for code in sorted(p.code.unique()):
  path=ROOT/f'data/etf_full_history_2010/daily/{code}.parquet'
  if not path.exists():missing.append(code);continue
  a=pd.read_parquet(path).set_index('date').reindex(cal);prices[code]=a.adj_close.where(a.adj_close.gt(0));opens[code]=(a.open*a.adj_factor).where(a.open.gt(0)&a.adj_factor.gt(0))
 px=pd.DataFrame(prices,index=cal);op=pd.DataFrame(opens,index=cal);codes=list(px);positions={c:i for i,c in enumerate(codes)};logpx=np.log(px.to_numpy());logop=np.log(op.to_numpy());returns=np.diff(logpx,axis=0,prepend=np.full((1,len(codes)),np.nan))
 dates=pd.Series(sorted(p.signal.unique()));signals=dates.groupby(dates.dt.to_period('M')).max();pairs=[];neighbors=[];coverage=[]
 for signal in signals:
  i=cal.get_loc(signal)
  if i<252:continue
  g=p[p.signal.eq(signal)&p.code.isin(positions)].copy();g['col']=g.code.map(positions)
  eligible=[]
  for row in g.itertuples():
   j=row.col
   if np.isfinite(returns[i-251:i+1,j]).all() and np.isfinite(logpx[i,j]):eligible.append(row.code)
  g=g[g.code.isin(eligible)];coverage.append(dict(signal=signal,products=len(g),index_groups=g.key.nunique(),same_index_groups=int(g.groupby('key').size().ge(2).sum())))
  if len(g)<2:continue
  # Cross-index relations: one liquidity-selected representative per index, all index groups retained.
  reps=g.sort_values(['liquidity','code'],ascending=[False,True]).drop_duplicates('key');cols=reps.col.to_numpy();X=returns[i-59:i+1,cols]
  if len(cols)>=2:
   with threadpool_limits(limits=1):corr=np.corrcoef(X,rowvar=False)
   np.fill_diagonal(corr,-np.inf);corr=np.where(np.isnan(corr),-np.inf,corr);seen=set()
   for a in range(len(cols)):
    b=int(np.argmax(corr[a]));pair=tuple(sorted((a,b)))
    if pair in seen or not np.isfinite(corr[a,b]):continue
    seen.add(pair);ca,cb=cols[a],cols[b];future=np.nan
    if i+60<len(cal) and np.isfinite(returns[i+1:i+61,[ca,cb]]).all():future=np.corrcoef(returns[i+1:i+61,ca],returns[i+1:i+61,cb])[0,1]
    neighbors.append(dict(signal=signal,keyA=reps.iloc[a].key,keyB=reps.iloc[b].key,codeA=reps.iloc[a].code,codeB=reps.iloc[b].code,corr60=corr[a,b],next60_corr=future))
  for key,group in g.groupby('key'):
   if len(group)<2:continue
   for a,b in combinations(group.itertuples(),2):
    ja,jb=a.col,b.col;s=logpx[i-251:i+1,ja]-logpx[i-251:i+1,jb];mu=s.mean();sd=s.std(ddof=1)
    if not sd>1e-10:continue
    previous=s[:-1];following=s[1:];phi=np.dot(previous-previous.mean(),following-following.mean())/np.dot(previous-previous.mean(),previous-previous.mean())
    hl=np.log(.5)/np.log(phi) if 0<phi<1 else np.nan
    z=(s[-1]-mu)/sd;direction=-np.sign(z);row=dict(signal=signal,key=key,codeA=a.code,codeB=b.code,corr60=np.corrcoef(returns[i-59:i+1,ja],returns[i-59:i+1,jb])[0,1],spread_std=sd,z=z,phi=phi,half_life=hl,min_liquidity=min(a.liquidity,b.liquidity))
    # Signal fixed at month review. Trade label begins next ACTUAL trading-day open, never same-close fill.
    for h in [5,20]:
     row[f'nextopen_relative_{h}']=np.nan;row[f'signalclose_relative_{h}']=np.nan;row[f'distance_change_{h}']=np.nan
     if i+h>=len(cal):continue
     if not np.isfinite(logpx[i+h,[ja,jb]]).all() or not np.isfinite(logop[i+1,[ja,jb]]).all():continue
     exit_spread=logpx[i+h,ja]-logpx[i+h,jb];entry_spread=logop[i+1,ja]-logop[i+1,jb]
     row[f'nextopen_relative_{h}']=direction*(exit_spread-entry_spread);row[f'signalclose_relative_{h}']=direction*(exit_spread-s[-1]);row[f'distance_change_{h}']=abs(exit_spread-mu)-abs(s[-1]-mu)
    pairs.append(row)
 e=pd.DataFrame(pairs);n=pd.DataFrame(neighbors);e.to_parquet(OUT/'same_index_pairs.parquet',index=False);n.to_csv(OUT/'cross_index_neighbors.csv',index=False);pd.DataFrame(coverage).to_csv(OUT/'period_coverage.csv',index=False)
 summaries=[];date_rows=[]
 for horizon in [5,20]:
  for variant,mask in [('all',np.ones(len(e),bool)),('z_abs_ge2',e.z.abs().ge(2)),('phi_0_1',e.phi.gt(0)&e.phi.lt(1)),('z2_phi_0_1',e.z.abs().ge(2)&e.phi.gt(0)&e.phi.lt(1))]:
   a=e[mask].dropna(subset=[f'nextopen_relative_{horizon}']).copy()
   if a.empty:continue
   # Index equal first, then review-date equal; product duplication is not extra independent votes.
   byindex=a.groupby(['signal','key']).agg(paper=(f'signalclose_relative_{horizon}','mean'),actual=(f'nextopen_relative_{horizon}','mean'),distance=(f'distance_change_{horizon}','mean')).reset_index()
   d=byindex.groupby('signal')[['paper','actual','distance']].mean().reset_index();lo,hi=block_interval(d,'actual');d['variant']=variant;d['horizon']=horizon;date_rows.append(d)
   summaries.append(dict(variant=variant,horizon=horizon,dates=len(d),pair_events=len(a),index_groups=a.key.nunique(),paper_bps=d.paper.mean()*10000,nextopen_bps=d.actual.mean()*10000,low_bps=lo*10000,high_bps=hi*10000,distance_change_bps=d.distance.mean()*10000))
 s=pd.DataFrame(summaries);s.to_csv(OUT/'same_index_summary.csv',index=False);dd=pd.concat(date_rows);dd.to_csv(OUT/'same_index_date_diagnostics.csv',index=False);dd.assign(year=dd.signal.dt.year).groupby(['variant','horizon','year']).agg(dates=('signal','size'),nextopen=('actual','mean'),paper=('paper','mean')).to_csv(OUT/'yearly.csv')
 neighbor_summary=n.dropna(subset=['next60_corr']).groupby(n.signal.dt.year).agg(pair_events=('corr60','size'),prior_corr=('corr60','median'),future_corr=('next60_corr','median'));neighbor_summary.to_csv(OUT/'neighbor_stability_yearly.csv')
 cov=dict(source_catalog=1871,source_product_ETF=p.code.nunique(),source_index_groups=p.key.nunique(),quote_files=len(prices),missing_quote_files=missing,actual_pair_ETF=len(set(e.codeA)|set(e.codeB)),same_index_groups=e.key.nunique(),distinct_same_index_pairs=e[['codeA','codeB']].drop_duplicates().shape[0],pair_events=len(e),review_dates=e.signal.nunique(),first=str(e.signal.min().date()),last=str(e.signal.max().date()),data_cutoff='2026-11-13',cross_index_groups=len(set(n.keyA)|set(n.keyB)),no_live_change=True,no_new_OOS=True)
 (OUT/'coverage.json').write_text(json.dumps(cov,ensure_ascii=False,indent=2),encoding='utf-8')
 report=['# ETF之间的波动关系：共同波动与相对偏离','',
 '研究重心从预测赢家转向关系稳定性。同指数所有产品保留，不按未来收益选配对；跨指数为避免机械重复仅每指数按当时流动性取代表，然后找过去60日最相关邻居，观察下一60日关系。','',
 '## 定义','',
 '同指数产品A/B取复权对数价差s=log(PA)-log(PB)，固定对冲比例1，不是原A因子。过去252实际交易日全部收益完整才研究，均值μ、样本标准差σ，Z=(s-μ)/σ。回归s(d)=a+φs(d-1)+误差；0<φ<1时估计半衰期log(0.5)/logφ。这个筛选不是正式协整/平稳性检验，更不保证未来收敛。','',
 'Z正表示A相对自身历史关系更贵，研究方向为longB/shortA；Z负反向。每次月度复核取当月最后一个已完成周信号，观察5/20交易日，下一真实交易日开盘至期末收盘的有向对数相对收益，与信号收盘至期末的纸面相对收益同时报告。先定配对及方向，未来缺失不替换。','',
 '## 同指数初检','',s.to_markdown(index=False),'',
 'bps为对数相对收益×10000，近似小幅百分比差，非已执行多空账户回报；实际列仅表示下一开盘标签假设，未模拟盘口/可融券/滑点/佣金。每指数先平均不同产品配对，再每复核日期等票，避免某指数产品多主导。Z绝对值2与φ区间是明确的先验敏感性诊断，不寻优规则；多组反复尝试未校正。价格水平的高相关或短半衰期不能证明可交易套利。','',
 '## 跨指数邻居稳定性','',neighbor_summary.to_markdown(),'','过去最相关并非未来最相关；此处只检验关系延续，不将相似ETF直接当成可套利配对。下一60日数据不足保持未知。','',
 '## 覆盖','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','',
 '原资料源1871目录，实际1283境内股票ETF；AH混合指数排除。当前覆盖表按信号显示资格，不以今天仍存活建池；同指数文本分组是名称归一代理，不等于已核验每次历史跟踪指数相同。行业/指数变更和份额复权、分红调整仍需个别核验。252日全完整要求会排除新品和停牌缺失，未前填、未缩窗口。早期多产品不足不能声称2010即全覆盖。','',
 '收盘价与开盘价可能含不同流动性/集合竞价噪声，日线无法确认盘中可成交价差。净值只作此前仓库档案，此处未使用同日尚未公告NAV判断信号，因而不能称折溢价套利。只做现货也无法直接执行这里的多空标签，仍承担市场风险。','',
 '无实盘/看板变化，无现金账户，统一规范净收益/夏普/Alpha/Beta/回撤/换手及四档现金回测不适用。旧历史扩大与新增ETF都不叫新增样本外。','',
 '[逐期覆盖](period_coverage.csv) · [逐年相对关系](yearly.csv) · [同指数配对](same_index_pairs.parquet) · [跨指数邻居](cross_index_neighbors.csv)']
 (OUT/'ETF共同波动与相对偏离研究.md').write_text('\n'.join(report),encoding='utf-8');print(s.to_string(index=False));print(neighbor_summary.tail().to_string());print(cov)

def conclude():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 e=pd.read_parquet(OUT/'same_index_pairs.parquet');rows=[]
 scopes=[('2020-2022',e.signal.dt.year.between(2020,2022)),('2023-2026',e.signal.dt.year.between(2023,2026)),('2023-2026_ex2024',e.signal.dt.year.between(2023,2026)&e.signal.dt.year.ne(2024)),('exclude_20240927',e.signal.ne('2024-09-27'))]
 for scope,mask in scopes:
  for extreme in [False,True]:
   a=e[mask&(e.z.abs().ge(2) if extreme else True)].dropna(subset=['nextopen_relative_5']);g=a.groupby(['signal','key']).nextopen_relative_5.mean().groupby('signal').mean().rename('value').reset_index();lo,hi=block_interval(g,'value');rows.append(dict(scope=scope,z_abs_ge2=extreme,dates=len(g),nextopen_bps=g.value.mean()*10000,low_bps=lo*10000,high_bps=hi*10000))
 pd.DataFrame(rows).to_csv(OUT/'time_stress.csv',index=False)
 e[['corr60','spread_std','phi','half_life']].quantile([.1,.5,.9]).to_csv(OUT/'relationship_quantiles.csv')
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 s=pd.read_csv(OUT/'same_index_summary.csv');s=s[s.variant.eq('z_abs_ge2')].set_index('horizon').reindex([5,20]);fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained');x=np.arange(2);ax.bar(x-.16,s.paper_bps,.32,label='从信号收盘计（纸面）');ax.bar(x+.16,s.nextopen_bps,.32,label='下一开盘后相对收益标签');ax.errorbar(x+.16,s.nextopen_bps,yerr=[s.nextopen_bps-s.low_bps,s.high_bps-s.nextopen_bps],fmt='none',color='black',capsize=4)
 ax.set_xticks(x,['5交易日','20交易日']);ax.axhline(0,color='gray',lw=.7);ax.set_ylabel('对数相对收益（基点），不是账户净收益');ax.set_title('同指数相对偏离绝对Z≥2｜指数/复核日等票，未扣费');ax.legend();fig.savefig(OUT/'relative_dynamics.png',dpi=160);plt.close(fig)
 p=OUT/'ETF共同波动与相对偏离研究.md';text=p.read_text(encoding='utf-8')
 findings='''## 首轮发现

覆盖1282境内股票ETF原产品、实际同指数配对806ETF/172名称组、2865个不同产品对、71990配对事件、156次月度复核，起于2013-12-27。配对和同一行情不独立，按指数与时间等票，不能把7万行当7万独立证据。

同指数过去60日收益相关中位数约0.984，说明共同波动强，但相对价差并不固定。简单AR估计半衰期中位数约1.6交易日；0<φ<1约99.5%配对均通过，几乎无筛选力，不能当平稳性/协整已验证。

|Z|≥2时5日有向对数相对收益，从信号收盘算约39.5bp，下一开盘后约15.4bp，区间[3.0,27.0]bp；20日下一开盘后仅8.3bp，区间跨零。该现象更像短期修复，未证明长期均值回归策略。1bp=0.01%，15.4bp约0.154%，不是15.4%。无实际多空仓位、盘口、融券和费用，不能称可得利润。

2024-09-27双创50名称组出现多个涉及159603的极端偏离，原始开收盘和复权因子已单列人工查看，尚未以净值/公告和盘口核验真实性。去掉该复核日仍有正点估计；2023—2026去掉整个2024年，极端偏离组5日点估计约12.7bp。不是仅一次事件，但仍有交易时点、流动性、历史指数变更及数据质量风险，不能据此跳到实盘。

跨指数名称组只挑过去最相关邻居，近几年过去60日相关中位数约0.95—0.97，随后60日仍约0.94—0.96。这只是所选邻居关系延续，不是全部ETF都高度相关；名称组未全部核验精确指数身份，不能解释为独立行业之间一定稳定。

![交易时点对照](relative_dynamics.png)

'''
 if '## 首轮发现' not in text:text=text.replace('## 定义',findings+'## 定义',1)
 text+='\n\n[时间与极端事件压力检验](time_stress.csv) · [相关/半衰期分布](relationship_quantiles.csv)。下一阶段先核验交易机制、NAV时点和份额变化，再研究跨指数结构，不重新回到赢家排序。\n';p.write_text(text,encoding='utf-8')

if __name__=='__main__':
 main();conclude()
