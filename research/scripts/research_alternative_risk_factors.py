"""Eight distinct observable factor candidates; no live gates or threshold search."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from research_weak_theme_continuation import block_interval
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_alternative_risk_factors_results'
NAMES=['trend_path','tail_balance','vol_stability','liquidity_health','intraday_support','gap_repair','amount_balance','price_volume']
FORMULAS={
 'trend_path':'sum20(log C/Cprev)/sum20(abs(log C/Cprev))，方向性趋势效率',
 'tail_balance':'sum20(logret^3)/sum20(abs(logret)^3)，正负尾部平衡',
 'vol_stability':'-std20(std5(logret))/mean20(std5(logret))，波动的稳定性',
 'liquidity_health':'-log(mean5(abs(simple_ret)/amount)/mean20_previous_excluding5(abs(simple_ret)/amount))，成交冲击恶化代理',
 'intraday_support':'mean20(log(close/open))/std20(logret)，日内承接强度',
 'gap_repair':'-mean20(log(adjopen/prevadjclose)*log(close/open))/var20(logret)，隔夜与日内反向程度',
 'amount_balance':'log(mean20(amount on return>0)/mean20(amount on return<0))，涨跌日平均成交额平衡',
 'price_volume':'corr20(logret,delta log amount)，价格与成交变化关联'}


def controlled(g,col):
 a=g.dropna(subset=[col,'B','market_past20','prediction','gross']).copy()
 if len(a)<40:return dict(status='insufficient',dates=len(a))
 x=a[col].to_numpy();x=(x-x.mean())/x.std();B=a.B.to_numpy();controls=np.column_stack([np.ones(len(a)),B,B**2,a.market_past20,a.prediction])
 X=np.column_stack([controls,x]);y=a.gross.to_numpy();beta=np.linalg.lstsq(X,y,rcond=None)[0][-1]
 blocks=a.signal.dt.year*2+a.signal.dt.month.gt(6).astype(int);idx=[np.flatnonzero(blocks.eq(b)) for b in sorted(blocks.unique())];rng=np.random.default_rng(1124);vals=[]
 for ids in rng.integers(0,len(idx),size=(2000,len(idx))):
  pick=np.concatenate([idx[i] for i in ids]);xx=X[pick];yy=y[pick]
  if np.linalg.matrix_rank(xx)==xx.shape[1]:vals.append(np.linalg.lstsq(xx,yy,rcond=None)[0][-1])
 lo,hi=np.quantile(vals,[.025,.975]) if vals else [np.nan,np.nan]
 return dict(status='descriptive_not_causal',dates=len(a),coefficient=beta,low=lo,high=hi,blocks=len(idx))


def main():
 OUT.mkdir(exist_ok=True)
 (OUT/'protocol.json').write_text(json.dumps(dict(formulas=FORMULAS,window='20 except nested5/20 measures; inherited prior windows, not theoretical optimum',direction='larger is positive convention except gap_repair/price_volume mechanisms ambiguous; never reverse after outcomes',aggregation='index representatives -> equal mean within mapped industry -> median across industries, >=10 sectors',evaluation='previous-year expanding tertiles fixed without future labels; frozen absolute-return model basket; 1/4weeks; weak=knownCSI300past20negative',no_live_change=True,no_new_OOS=True,not_cash_backtest=True),ensure_ascii=False,indent=2),encoding='utf-8')
 p=pd.read_parquet(ROOT/'research/results/research_weak_market_winners_results/broad_signal_panel.parquet');m=pd.read_csv(ROOT/'research/results/research_weak_industry_participation_results/ETF_theme_mapping.csv');m=m[m.industry.notna()&~m.key.str.contains('AH',case=False)]
 q=p.merge(m[['key','industry']],on='key',validate='many_to_one')
 cal=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet').trade_date)).sort_values();parts=[]
 for code,g in q.groupby('code'):
  path=ROOT/f'data/etf_full_history_2010/daily/{code}.parquet'
  if not path.exists():continue
  a=pd.read_parquet(path).set_index('date').reindex(cal);c=a.adj_close;o=a.open*a.adj_factor;r=np.log(c/c.shift());sr=c/c.shift()-1;v=r.rolling(5).std();amount=a.amount.where(a.amount.gt(0));ill=sr.abs()/amount
  intraday=np.log(a.close/a.open);overnight=np.log(o/c.shift());f=pd.DataFrame(index=cal)
  f['trend_path']=r.rolling(20).sum()/r.abs().rolling(20).sum().replace(0,np.nan)
  f['tail_balance']=r.pow(3).rolling(20).sum()/r.abs().pow(3).rolling(20).sum().replace(0,np.nan)
  f['vol_stability']=-v.rolling(20).std()/v.rolling(20).mean().replace(0,np.nan)
  f['liquidity_health']=-np.log(ill.rolling(5).mean()/ill.shift(5).rolling(20).mean().replace(0,np.nan))
  f['intraday_support']=intraday.rolling(20).mean()/r.rolling(20).std().replace(0,np.nan)
  f['gap_repair']=-(overnight*intraday).rolling(20).mean()/r.rolling(20).var().replace(0,np.nan)
  up=amount.where(sr.gt(0));down=amount.where(sr.lt(0))
  f['amount_balance']=np.log(up.rolling(20,min_periods=3).mean()/down.rolling(20,min_periods=3).mean())
  f['price_volume']=r.rolling(20).corr(np.log(amount).diff())
  f=f.reindex(g.signal);f['code']=code;f.index.name='signal';parts.append(f.reset_index())
 f=pd.concat(parts,ignore_index=True).replace([np.inf,-np.inf],np.nan);z=q.merge(f,on=['signal','code'],validate='one_to_one');z.to_parquet(OUT/'ETF_factors.parquet',index=False)
 records=[]
 for signal,g in z.groupby('signal'):
  row=dict(signal=signal,ETF=g.code.nunique(),indexes=g.key.nunique(),industries=g.industry.nunique(),market_past20=g.market_past20.iloc[0])
  for col in NAMES:
   a=g.dropna(subset=[col]);sector=a.groupby('industry')[col].mean();row[col]=sector.median() if len(sector)>=10 else np.nan;row[col+'_industries']=len(sector)
  records.append(row)
 factors=pd.DataFrame(records);factors.to_csv(OUT/'market_factors.csv',index=False)
 d=pd.read_csv(ROOT/'research/results/research_opportunity_quality_results/quality_dates.csv',parse_dates=['signal','exit']);d=d.merge(factors,on='signal',validate='many_to_one')
 summaries=[];reg=[];corr=[];bins=[]
 for (h,weak),g in d.dropna(subset=['gross']).groupby(['horizon','weak']):
  for col in NAMES:
   a=g.dropna(subset=[col]);corr.append(dict(horizon=h,weak=weak,factor=col,dates=len(a),pearson=a[col].corr(a.B),spearman=a[col].corr(a.B,method='spearman')))
   reg.append(dict(horizon=h,weak=weak,factor=col,**controlled(a,col)))
   for year in range(2023,2027):
    tr=factors[factors.signal.lt(pd.Timestamp(year,1,1))][col].dropna();te=a[a.signal.dt.year.eq(year)].copy()
    if len(tr)<80 or te.empty:continue
    edges=np.unique(tr.quantile([1/3,2/3]).to_numpy());te['bin']=np.searchsorted(edges,te[col],side='left');te['factor']=col;bins.append(te)
 b=pd.concat(bins,ignore_index=True);b.to_csv(OUT/'bin_dates.csv',index=False)
 for (h,weak,col,bin_id),g in b.groupby(['horizon','weak','factor','bin']):
  lo,hi=block_interval(g,'gross');summaries.append(dict(horizon=h,weak=weak,factor=col,bin=bin_id,dates=len(g),gross=g.gross.mean(),low=lo,high=hi,hit=g.gross.gt(0).mean()))
 s=pd.DataFrame(summaries);c=pd.DataFrame(corr);r=pd.DataFrame(reg);s.to_csv(OUT/'bin_summary.csv',index=False);c.to_csv(OUT/'breadth_correlations.csv',index=False);r.to_csv(OUT/'controlled_summary.csv',index=False)
 b.assign(year=b.signal.dt.year).groupby(['horizon','weak','factor','bin','year']).agg(dates=('signal','size'),gross=('gross','mean')).to_csv(OUT/'yearly.csv')
 cov=dict(catalog_ETF=1283,source_ETF=p.code.nunique(),source_indexes=p.key.nunique(),actual_ETF=z.code.nunique(),index_groups=z.key.nunique(),industries=z.industry.nunique(),factor_dates=factors.signal.nunique(),evaluation_dates=d.signal.nunique(),first=str(factors.signal.min().date()),last=str(factors.signal.max().date()),label_end='2026-11-13',no_live_change=True,no_new_OOS=True)
 (OUT/'coverage.json').write_text(json.dumps(cov,ensure_ascii=False,indent=2),encoding='utf-8')
 report=['# 多类型风险与机会候选因子','',
 '## 八类定义','',pd.DataFrame(FORMULAS.items(),columns=['factor','formula']).to_markdown(index=False),'',
 '价格采用复权收盘，隔夜开盘同步乘当日复权因子以对齐前复权收盘。成交额正值才有效，单位在比值中相消；无报价不前填。上涨/下跌成交额各至少3天，但本轮并未强制20日全额完整，记录为该候选较宽的覆盖限制。Amihud式成交冲击仅日线代理，不是盘口冲击或真实资金净流入；隔夜/日内来自开收盘，不能识别尾盘或国家队。','',
 '先同指数事前代表，再行业内平均，最后行业中位数形成市场风险坐标；至少10行业才可计算。流动性健康度减号表示冲击代理减轻为高分；趋势效率包含方向，预期与广度有较强重叠。gap_repair和price_volume的好坏方向待机制辨识，不据收益反向选门槛。','',
 '## 与广度的关系','',c.to_markdown(index=False),'',
 'B为此前广池ETF20日上涨比例，非S001精确B；当前宽候选池因子与精确成分模型所选收益的共同支持另存。小相关不保证独立，相关大也不代表因子毫无用途。','',
 '## 控制后的收益关联','',r.to_markdown(index=False),'',
 '以冻结模型所选组实际后续收益为y，控制B、B平方、CSI300过去20日涨幅及原模型预测均值，再估计每个因子标准化一单位的系数。该回归为描述性全样本诊断，不是前瞻预测模型，也不能解释为因果。半年块2000次区间，少数年份与重叠四周仍限制可靠性；8类×多期限与状态重复试验未校正，不据单个区间不跨零宣布有效。','',
 '## 历史向前分组','',s.to_markdown(index=False),'',
 '每测试年仅用此前指标历史三分位固定分组，不按收益选择阈值。所选组来自上一轮修正后的全部合格ETF预测，标签缺失不选替代；不另选事后赢家。低/中/高样本少，跨年方向需保留失败结果。','',
 '## 覆盖','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','',
 '源1283ETF目录，600历史代表/405指数，实际所有可映射A股行业参与，不只原5持仓。沿用静态映射、退市覆盖不全、周数据短周筛选等限制。流动性采用成交额而非虚构真实换手率；预测标签沿用截至11月13日成熟数据，不是11月24日最新行情。本轮所需日线已在本地，不重复下载。','',
 '未做现金账户，分组毛收益不含实际佣金、整手、滑点、持仓记忆，统一规范账户年化/夏普/Alpha/Beta/回撤修复/换手与四档现金回测不适用。不添加空仓开关，不修改实盘。','',
 '[逐年分组](yearly.csv) · [逐期覆盖与指标](market_factors.csv) · [原始ETF因子](ETF_factors.parquet)']
 (OUT/'多类型因子与弱市机会研究.md').write_text('\n'.join(report),encoding='utf-8');print(c[(c.horizon==4)&c.weak].to_string(index=False));print(r[(r.horizon==4)&r.weak].to_string(index=False));print(s[(s.horizon==4)&s.weak].to_string(index=False));print(cov)

def summarize_findings():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 c=pd.read_csv(OUT/'breadth_correlations.csv');r=pd.read_csv(OUT/'controlled_summary.csv')
 z=c[(c.horizon==4)&c.weak].merge(r[(r.horizon==4)&r.weak],on=['factor','horizon','weak'],suffixes=('','_reg'))
 labels=['趋势效率','尾部平衡','波动稳定性','流动性健康','日内承接','隔夜日内反向','涨跌成交平衡','价量关联']
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
 for factor,label in zip(NAMES,labels):
  a=z[z.factor.eq(factor)].iloc[0];ax.errorbar(a.pearson,a.coefficient*100,yerr=[[float(a.coefficient-a.low)*100],[float(a.high-a.coefficient)*100]],fmt='o',capsize=3)
  offset=(8,22) if factor=='vol_stability' else ((8,-22) if factor=='amount_balance' else (5,5))
  ax.annotate(label,(a.pearson,a.coefficient*100),xytext=offset,textcoords='offset points',fontsize=9,arrowprops=dict(arrowstyle='-',lw=.5) if factor in ['vol_stability','amount_balance'] else None)
 ax.axhline(0,color='gray',lw=.7);ax.axvline(0,color='gray',lw=.7);ax.set_xlabel('与广池广度的Pearson相关');ax.set_ylabel('控制后每一标准差因子的四周收益系数（百分点）');ax.set_title('弱市八类候选：低相关不等于有效｜94周、8个半年块，未校正多重试验');fig.savefig(OUT/'factor_map.png',dpi=160);plt.close(fig)
 p=OUT/'多类型因子与弱市机会研究.md';s=p.read_text(encoding='utf-8')
 text='''## 本轮发现

源209只ETF/140指数/25行业，707周因子资料；机会标签评价仍局限此前模型的2023—2026成熟支持，弱市四周94周。趋势效率、尾部平衡、日内承接与广度Pearson相关约0.80/0.61/0.72，难作为独立空仓坐标；波动稳定性0.18、涨跌日成交额平衡0.17、隔夜日内反向-0.03，信息重叠较低，但未形成稳定单调的回报关系。

成交冲击代理健康度相关0.28，控制广度、市场涨幅与模型预测后反而为负，可能涉及压力后的反弹；不能将负系数反向包装成成熟交易因子。价量关联高分仅7个弱市四周时点，虽表现较差，样本不足以设门槛。所有8类与期限/状态组合重复试验未校正，不宣布单格显著为新策略。不改空仓规则，下一步优先研究低重叠因子的时间变化和压力释放/反弹，而非再寻优低于多少空仓。

![因子坐标](factor_map.png)

'''
 if '## 本轮发现' not in s:s=s.replace('## 八类定义',text+'## 八类定义',1)
 p.write_text(s,encoding='utf-8')

if __name__=='__main__':
 main();summarize_findings()
