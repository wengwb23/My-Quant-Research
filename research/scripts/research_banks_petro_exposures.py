"""Pre-signal market/size exposures and leave-PetroChina-out energy peer diagnostics."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
from research_weak_theme_continuation import block_interval
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from a_share_store import AShareStore
OUT=ROOT/'research/results/research_banks_petro_exposures_results'
BIG={'601398.SH','601939.SH','601288.SH','601988.SH','601328.SH','601658.SH'}


def main(reuse_market_size=False):
 OUT.mkdir(exist_ok=True)
 m=pd.read_parquet(ROOT/'data/industry/membership_history.parquet');m=m[m.l1_code.isin(['801780.SI','801960.SI'])].copy();m['start']=pd.to_datetime(m.in_date);m['end']=pd.to_datetime(m.out_date)
 codes=sorted(m.ts_code.unique());b=AShareStore().bars(codes=codes,start='2020-01-02',end='2026-11-13',columns=['ts_code','date','open','close','amount','adj_factor','pb','dv_ttm']);b['c']=b.close*b.adj_factor;b['o']=b.open*b.adj_factor
 cal=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet').trade_date)).sort_values();cal=cal[(cal>=pd.Timestamp('2020-01-02'))&(cal<=pd.Timestamp('2026-11-13'))]
 px=b.pivot(index='date',columns='ts_code',values='c').reindex(cal);op=b.pivot(index='date',columns='ts_code',values='o').reindex(cal);amount=b.pivot(index='date',columns='ts_code',values='amount').reindex(cal);r=px.pct_change(fill_method=None);history=px.notna().cumsum()
 benchmarks={}
 for code in ['510300.SH','510500.SH']:
  a=pd.read_parquet(ROOT/f'data/etf_full_history_2010/daily/{code}.parquet').set_index('date').reindex(cal);benchmarks[code]=pd.DataFrame(dict(c=a.adj_close,o=a.open*a.adj_factor),index=cal)
 factors=pd.DataFrame(dict(market=benchmarks['510300.SH'].c.pct_change(fill_method=None),size=benchmarks['510500.SH'].c.pct_change(fill_method=None)-benchmarks['510300.SH'].c.pct_change(fill_method=None)),index=cal)
 energy=m[m.l1_code.eq('801960.SI')&m.ts_code.ne('601857.SH')];peer=[];peer_coverage=[]
 prior_quote=px.shift(1).gt(0);prior_count=r.notna().rolling(60,min_periods=1).sum().shift(1);prior_history=history.shift(1)
 for date in cal:
  names=[c for c in energy.loc[energy.start.le(date)&(energy.end.isna()|energy.end.gt(date)),'ts_code'].unique() if c in px and prior_history.at[date,c]>=60 and prior_quote.at[date,c] and prior_count.at[date,c]>=50]
  returns=r.loc[date,names] if names else pd.Series(dtype=float)
  # No missing-data reweighting: entire proxy day unknown if any known member lacks return.
  peer.append(returns.mean() if len(names)>=5 and returns.notna().all() else np.nan);peer_coverage.append(dict(date=date,peer_members=len(names),missing=int(returns.isna().sum())))
 factors['energy_peer']=peer;factors.to_parquet(OUT/'daily_factor_proxies.parquet');pd.DataFrame(peer_coverage).to_csv(OUT/'daily_peer_coverage.csv',index=False)
 original=pd.read_csv(ROOT/'research/results/research_banks_petro_weak_results/date_results.csv',parse_dates=['signal','entry','exit']);events=[];fit_audit=[]
 cached={}
 if reuse_market_size:
  old=pd.read_csv(OUT/'signal_exposures.csv',parse_dates=['signal'])
  cached={(row.signal,row.code):np.array([row.market_beta,row.size_beta]) for row in old[old.variant.eq('market_size')].itertuples()}
 for signal,g in original.groupby('signal'):
  i=cal.get_loc(signal);names=sorted(set(','.join(g.codes).split(',')))
  for code in names:
   if code not in r:continue
   ispetro=code=='601857.SH';variants={'market_size':['market','size']}
   if ispetro:variants['market_size_energy']=['market','size','energy_peer']
   for variant,cols in variants.items():
    betas=[]
    if variant=='market_size' and (signal,code) in cached:betas=[cached[(signal,code)]]*2
    for window,minobs in [(252,200),(60,50)]:
     if variant=='market_size' and (signal,code) in cached:break
     a=factors.iloc[max(0,i-window+1):i+1][cols].copy();a['y']=r[code].reindex(a.index);a=a.dropna()
     if len(a)<minobs:break
     X=np.column_stack([np.ones(len(a)),a[cols]]);coef=np.linalg.lstsq(X,a.y,rcond=None)[0]
     if np.linalg.matrix_rank(X)!=X.shape[1]:break
     betas.append(coef[1:])
    if len(betas)!=2:continue
    beta=np.mean(betas,axis=0);fit_audit.append(dict(signal=signal,code=code,variant=variant,market_beta=beta[0],size_beta=beta[1],energy_beta=beta[2] if len(beta)>2 else np.nan))
    for h,gg in g.groupby('horizon'):
     entry=gg.entry.iloc[0];exit=gg.exit.iloc[0]
     if not op.at[entry,code]>0 or not px.at[exit,code]>0 or not amount.at[entry,code]>0 or not amount.at[exit,code]>0:continue
     gross=px.at[exit,code]/op.at[entry,code]-1;rm=benchmarks['510300.SH'].at[exit,'c']/benchmarks['510300.SH'].at[entry,'o']-1;rs=benchmarks['510500.SH'].at[exit,'c']/benchmarks['510500.SH'].at[entry,'o']-1-rm
     components=np.array([rm,rs]);peer_return=np.nan
     if ispetro:
      peer_names=[c for c in energy.loc[energy.start.le(signal)&(energy.end.isna()|energy.end.gt(signal)),'ts_code'].unique() if c in px and history.at[signal,c]>=60 and px.at[signal,c]>0 and r.loc[:signal,c].tail(60).notna().sum()>=50]
      assert '601857.SH' not in peer_names
      y=px.loc[exit,peer_names]/op.loc[entry,peer_names]-1;ok=op.loc[entry,peer_names].gt(0)&px.loc[exit,peer_names].gt(0)&amount.loc[entry,peer_names].gt(0)&amount.loc[exit,peer_names].gt(0)
      if len(peer_names)>=5 and y.notna().all() and ok.all():peer_return=y.mean()
     if len(cols)==3:
      if not np.isfinite(peer_return):continue
      components=np.r_[components,peer_return]
     residual=gross-np.dot(beta,components)
     events.append(dict(signal=signal,entry=entry,exit=exit,horizon=h,weak=bool(gg.weak.iloc[0]),code=code,variant=variant,gross=gross,market=rm,residual=residual,market_beta=beta[0],size_beta=beta[1],energy_beta=beta[2] if len(beta)>2 else np.nan,energy_peer_return=peer_return))
 e=pd.DataFrame(events);e.to_parquet(OUT/'individual_events.parquet',index=False);pd.DataFrame(fit_audit).to_csv(OUT/'signal_exposures.csv',index=False)
 bank_codes=set(m.loc[m.l1_code.eq('801780.SI'),'ts_code']);grouped=[]
 # Preserve each original signal's predetermined holdings, never drop missing beta names and reweight.
 indexed=e.set_index(['signal','horizon','code','variant']);assert indexed.index.is_unique
 for row in original.itertuples():
  for variant in (['market_size','market_size_energy'] if row.group=='中石油' else ['market_size']):
   keys=[(row.signal,row.horizon,c,variant) for c in row.codes.split(',')]
   if not all(k in indexed.index for k in keys):continue
   a=indexed.loc[keys];grouped.append(dict(signal=row.signal,horizon=row.horizon,group=row.group,variant=variant,weak=bool(row.weak),stocks=len(keys),gross=a.gross.mean(),market=a.market.mean(),residual=a.residual.mean(),beta_market=a.market_beta.mean(),beta_size=a.size_beta.mean(),beta_energy=a.energy_beta.mean()))
 d=pd.DataFrame(grouped);d.to_csv(OUT/'group_events.csv',index=False);summaries=[]
 for (h,group,variant,weak),g in d.groupby(['horizon','group','variant','weak']):
  lo,hi=block_interval(g,'residual');summaries.append(dict(horizon=h,group=group,variant=variant,weak=weak,dates=len(g),gross=g.gross.mean(),market=g.market.mean(),residual=g.residual.mean(),low=lo,high=hi,beta_market=g.beta_market.mean(),beta_size=g.beta_size.mean(),beta_energy=g.beta_energy.mean()))
 s=pd.DataFrame(summaries);s.to_csv(OUT/'summary.csv',index=False)
 d.assign(year=d.signal.dt.year).groupby(['horizon','group','variant','weak','year']).agg(dates=('signal','size'),gross=('gross','mean'),residual=('residual','mean'),beta_market=('beta_market','mean'),beta_energy=('beta_energy','mean')).to_csv(OUT/'yearly.csv')
 # Petro two-factor and three-factor estimates share dates in this comparison.
 petro=d[d.group.eq('中石油')];paired=petro.pivot(index=['signal','horizon','weak'],columns='variant',values=['gross','residual']).dropna();paired.columns=['_'.join(c) for c in paired.columns];paired.reset_index().to_csv(OUT/'petro_common_support.csv',index=False)
 cov=dict(bank_codes=m.loc[m.l1_code.eq('801780.SI'),'ts_code'].nunique(),energy_codes=energy.ts_code.nunique(),requested_stock_codes=len(codes),missing_stock_codes=sorted(set(codes)-set(b.ts_code)),stock_codes_read=b.ts_code.nunique(),data_start=str(b.date.min().date()),data_end=str(b.date.max().date()),first_signal=str(d.signal.min().date()),last_signal=str(d.signal.max().date()),events=len(d),no_live_change=True,no_new_OOS=True)
 (OUT/'coverage.json').write_text(json.dumps(cov,ensure_ascii=False,indent=2),encoding='utf-8')
 report=['# 银行与中石油弱市收益：暴露分解','',
 '## 方法','',
 '不改变标的选择。沿用前轮每个信号已确定的42银行历史区间和两家能源公司，估计信号前252/60日有截距OLS，至少200/50个完整日，取斜率均值。双因子为510300复权日收益与510500-510300收益差；后者混有规模/行业/估值等，并不是纯Size。未来事件诊断残差=标的毛收益-βmR300-βs(R500-R300)，不扣截距；它不是可交易Alpha，也不对应已执行对冲。','',
 '中石油额外三因子使用石油石化行业其他股票的动态等权收益，明确剔除中石油；名单由历史in/out与至少60日已知价格决定。日收益参考池只用前一日已知正报价、此前60日至少50条有效日收益者，避免将长期无行情名称永远保留；日内新增缺失不重配，整个代理该日未知。事件代理按信号日正报价/过去60日至少50收益的已知名单固定到期，缺报价整期未知。至少5只同行；这是可观察参考池不是正式行业指数，不是油价，同行也可能受价值/红利风格驱动，因此不能把该项叫油价因果归因。','',
 '回归预热导致更晚起点。组内若某原定股票无β或标签，则该组事件未知，不删掉后重配；同样本毛收益与残差均报告。中石油双/三因子日期支持不同，单列共同日期文件，不能直接相减两行均值解释归因。','',
 '## 结果','',s.to_markdown(index=False),'',
 '区间为半年块2000次，四周重叠、少数周期与多次探索未校正。残差均值正仅说明这组线性代理未完全解释，不等于发现纯Alpha或因果。过去β在未来可能变化。','',
 '## 覆盖','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','',
 '本轮明确研究个股及同业而非全ETF选股池。全部相关本地银行及石油石化成分读取；行业历史为事后下载快照、退市覆盖与历史分类公告时点仍有限。2010—2019全市场股价缺失，没有虚构长历史。数据冻结11月13日，非11月24日最新报价，旧历史不叫样本外。','',
 '未修改原ETF策略或看板，未下单。没有现金/股息税/直接股票卖出印花税/佣金与整手账户，统一规范净账户绩效与四档回测不适用。本轮尚未识别利率信用周期或完整价值/红利暴露，不能把剩余收益归因国家队。','',
 '[逐年](yearly.csv) · [逐期β](signal_exposures.csv) · [同行池规模及缺失](daily_peer_coverage.csv) · [中石油同日期支持](petro_common_support.csv)']
 (OUT/'银行与中石油弱市收益的暴露分解.md').write_text('\n'.join(report),encoding='utf-8');print(s[s.horizon.eq(4)&s.weak].to_string(index=False));print(cov)

def conclude():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 d=pd.read_csv(OUT/'group_events.csv',parse_dates=['signal']);g=d[d.horizon.eq(4)&d.weak&d.variant.eq('market_size')]
 a=g[g.group.eq('六大行')].merge(g[g.group.eq('其他银行')],on='signal',suffixes=('_big','_other'));a.to_csv(OUT/'bank_common_support.csv',index=False)
 comparisons=[]
 for label,col1,col2 in [('六大行减其他银行毛收益','gross_big','gross_other'),('六大行减其他银行诊断残差','residual_big','residual_other')]:
  z=pd.DataFrame(dict(signal=a.signal,difference=a[col1]-a[col2]));lo,hi=block_interval(z,'difference');comparisons.append(dict(comparison=label,dates=len(z),difference=z.difference.mean(),low=lo,high=hi))
 p=pd.read_csv(OUT/'petro_common_support.csv',parse_dates=['signal']);p=p[p.horizon.eq(4)&p.weak]
 z=pd.DataFrame(dict(signal=p.signal,difference=p.residual_market_size_energy-p.residual_market_size));lo,hi=block_interval(z,'difference');comparisons.append(dict(comparison='中石油增能源同行因子后的残差变化',dates=len(z),difference=z.difference.mean(),low=lo,high=hi))
 pd.DataFrame(comparisons).to_csv(OUT/'paired_differences.csv',index=False)
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
 values=pd.DataFrame({'六大行':[a.gross_big.mean(),a.residual_big.mean()],'其他银行':[a.gross_other.mean(),a.residual_other.mean()]},index=['毛收益','双因子诊断残差'])*100;values.plot.bar(ax=axes[0]);axes[0].set_title('银行：相同92个弱市四周观察');axes[0].set_ylabel('独立事件收益均值（%）');axes[0].tick_params(axis='x',rotation=0)
 values=pd.Series([p.gross_market_size.mean(),p.residual_market_size.mean(),p.residual_market_size_energy.mean()],index=['毛收益','双因子残差','加同行后残差'])*100;values.plot.bar(ax=axes[1],color=['#777777','#3d8dc7','#d78c2d']);axes[1].set_title('中石油：相同121个弱市四周观察');axes[1].tick_params(axis='x',rotation=0)
 fig.suptitle('线性代理暴露诊断，非净账户、非因果收益归因');fig.savefig(OUT/'exposures.png',dpi=160);plt.close(fig)
 file=OUT/'银行与中石油弱市收益的暴露分解.md';s=file.read_text(encoding='utf-8')
 text='''## 本轮发现

六大行有较低市场暴露。相同92个弱市四周观察，六大行事前平均市场β约0.225，其他银行0.516；原始毛收益均值+2.673%与+1.071%，双代理诊断残差+2.469%与+0.674%。因此这两个线性因子尚未解释全部类别差异，不能将优势只归为低市场β；但剩余项也不是纯Alpha，价值/分红/利率信用等尚未被识别。

中石油存在明显同行联动，但没有解释其弱市平均收益。新增同行因子的121个共同四周观察中，毛收益+2.305%，双因子残差+1.833%，加同行后+1.856%，并未降低；三因子平均同行β约0.788，三因子残差区间仍跨零。日常同涨同跌不等于弱市条件均值由该因子解释，更不能把本地石油石化股票代理称为国际油价。

全部42银行同时需要完整β会缩到较晚92周，六大行自身可支持148周，所以必须用上述共同日期比较。初始要求所有历史同行每日都完整会只剩极小样本；已改为前一日已知正报价/历史有效报价定义可观察同行池，日内缺失仍整期未知，未按未来表现剔除名称。请求100代码，96有本地观察；4历史名称无2020后数据单列，未补零。

本轮确定了下一步的问题：银行内部进一步研究规模、估值与历史分红暴露；中石油需补真实能源价格并检验时点/汇率/行业结构，不把剩余收益归因护盘或单一机制。无实盘变化。

![同池暴露诊断](exposures.png)

'''
 if '## 本轮发现' not in s:s=s.replace('## 方法',text+'## 方法',1)
 s+='\n\n[银行共同日期](bank_common_support.csv) · [配对差值及区间](paired_differences.csv)。\n';file.write_text(s,encoding='utf-8')

if __name__=='__main__':
 main();conclude()
