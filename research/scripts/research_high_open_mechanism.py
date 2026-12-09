"""High-open frequency, conditional jump and conditional intraday response; same-support diagnostics."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from research_weak_theme_continuation import block_interval
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_high_open_mechanism_results'
RULES={'price20':('past20',False),'rawH':('giveback',True),'few_high_opens':('high_open_fraction',True),'small_high_open':('conditional_gap',True),'strong_after_high':('conditional_intraday',False),'few_high_falls':('high_open_down_rate',True)}


def association(g):
 features=['conditional_intraday','high_open_fraction','conditional_gap','gap_vol','vol20','past5','past20','past60','activity','log_liquidity']
 a=g.dropna(subset=features+['y']).copy()
 if a.signal.nunique()<20:return dict(status='insufficient',dates=a.signal.nunique())
 demean=a[features+['y']]-a.groupby(['signal','industry'])[features+['y']].transform('mean')
 xx=demean[features].to_numpy();xx/=xx.std(axis=0);y=demean.y.to_numpy()
 counts=a.groupby(['signal','industry']).signal.transform('size');industries=a.groupby('signal').industry.transform('nunique');w=1/(counts*industries);X=xx*np.sqrt(w.to_numpy())[:,None];y=y*np.sqrt(w.to_numpy())
 beta=np.linalg.lstsq(X,y,rcond=None)[0][0];blocks=a.signal.dt.year*2+a.signal.dt.month.gt(6).astype(int);aa=[];bb=[]
 for b in sorted(blocks.unique()):
  ids=blocks.eq(b).to_numpy();aa.append(X[ids].T@X[ids]);bb.append(X[ids].T@y[ids])
 aa=np.array(aa);bb=np.array(bb);rng=np.random.default_rng(1124);values=[]
 for ids in rng.integers(0,len(aa),size=(2000,len(aa))):
  m=aa[ids].sum(axis=0);v=bb[ids].sum(axis=0)
  if np.linalg.matrix_rank(m)==len(features):values.append(np.linalg.solve(m,v)[0])
 lo,hi=np.quantile(values,[.025,.975]) if values else [np.nan,np.nan]
 return dict(status='descriptive_not_causal',dates=a.signal.nunique(),rows=len(a),blocks=len(aa),coefficient=beta,low=lo,high=hi)


def main():
 OUT.mkdir(exist_ok=True)
 q=pd.read_parquet(ROOT/'research/results/research_giveback_controls_results/mechanism_panel.parquet')
 q['conditional_gap']=q.high_open_size/q.high_open_fraction.replace(0,np.nan);q['conditional_intraday']=-q.conditional_loss
 required=['conditional_gap','conditional_intraday','high_open_down_rate','high_open_fraction','giveback','past20','gap_vol','vol20','past5','past60','activity','log_liquidity']
 eligible=q[np.isfinite(q[required]).all(axis=1)].copy();eligible.to_parquet(OUT/'eligible_panel.parquet',index=False);events=[];audits=[]
 for (signal,industry),g in eligible.groupby(['signal','industry']):
  if len(g)<2:continue
  choices={rule:g.sort_values([col,'liquidity','code'],ascending=[ascending,False,True]).iloc[0] for rule,(col,ascending) in RULES.items()}
  for h in [1,4]:
   known=g[f'return_{h}'].notna().all();audits.append(dict(signal=signal,industry=industry,horizon=h,indexes=len(g),full_labels=bool(known)))
   if not known:continue
   for rule,a in choices.items():events.append(dict(signal=signal,industry=industry,horizon=h,weak=bool(a.weak),rule=rule,gross=a[f'return_{h}'],price=choices['price20'][f'return_{h}'],raw=choices['rawH'][f'return_{h}'],code=a.code))
 e=pd.DataFrame(events);n=e[['signal','industry','horizon']].drop_duplicates().groupby(['signal','horizon']).size().rename('industries');e=e.merge(n,on=['signal','horizon']);e=e[e.industries.ge(3)];e.to_csv(OUT/'industry_choices.csv',index=False)
 d=e.groupby(['signal','horizon','weak','rule'])[['gross','price','raw']].mean().reset_index();d['vs_price']=d.gross-d.price;d['vs_raw']=d.gross-d.raw;d.to_csv(OUT/'date_choices.csv',index=False);summary=[];controls=[]
 for period,first,last in [('all',1900,2100),('before2020',1900,2019),('2020-2022',2020,2022),('2023-2026',2023,2026)]:
  for (h,weak,rule),g in d[d.signal.dt.year.between(first,last)].groupby(['horizon','weak','rule']):
   lo,hi=block_interval(g,'vs_price');rl,rh=block_interval(g,'vs_raw');summary.append(dict(period=period,horizon=h,weak=weak,rule=rule,dates=len(g),gross=g.gross.mean(),vs_price=g.vs_price.mean(),low=lo,high=hi,vs_raw=g.vs_raw.mean(),raw_low=rl,raw_high=rh))
  for h in [1,4]:
   a=eligible[eligible.signal.dt.year.between(first,last)&eligible[f'return_{h}'].notna()].copy();a['y']=a[f'return_{h}'];a=a[a.groupby(['signal','industry']).industry.transform('size').ge(2)]
   for weak,g in a.groupby('weak'):controls.append(dict(period=period,horizon=h,weak=bool(weak),**association(g)))
 s=pd.DataFrame(summary);c=pd.DataFrame(controls);s.to_csv(OUT/'summary.csv',index=False);c.to_csv(OUT/'controlled_intraday_response.csv',index=False)
 d.assign(year=d.signal.dt.year).groupby(['horizon','weak','rule','year']).agg(dates=('signal','size'),gross=('gross','mean'),vs_price=('vs_price','mean'),vs_raw=('vs_raw','mean')).to_csv(OUT/'yearly.csv')
 pd.DataFrame(audits).to_csv(OUT/'period_coverage.csv',index=False)
 cov=dict(background_ETF=q.code.nunique(),background_indexes=q.key.nunique(),eligible_ETF=eligible.code.nunique(),eligible_indexes=eligible.key.nunique(),industries=eligible.industry.nunique(),missing_conditional_or_controls=len(q)-len(eligible),actual_selected_ETF=e.code.nunique(),selection_dates=d.signal.nunique(),first=str(d.signal.min().date()),last=str(d.signal.max().date()),label_end='2026-11-13',no_live_change=True,no_new_OOS=True)
 (OUT/'coverage.json').write_text(json.dumps(cov,ensure_ascii=False,indent=2),encoding='utf-8')
 (OUT/'protocol.json').write_text(json.dumps(dict(window=20,min_high_open_days=3,selector_directions=RULES,control='same date/industry demean, date equal weight and industry equal, partial conditional_intraday coefficient with known controls',no_return_optimized_thresholds=True,no_live_change=True,no_new_OOS=True),ensure_ascii=False,indent=2),encoding='utf-8')
 report=['# 高开机制：频率、幅度与条件日内收益','',
 '## 区间如何理解','',
 '此前报告区间为半年整块2000次重新抽样估计的2.5%与97.5%分位。例如收益差估计+0.126个百分点，区间[-0.197,+0.420]同时包含负/正值，即样本不能确认方向，不等于证明无效。它不是未来收益的波动区间，也不是单次交易止损范围，更非“真实优势有95%概率落在其中”的保证。重叠标签、少数半年块、历史反复试验及未做多重比较校正均限制解释；不跨零同样不自动证明可交易。','',
 '## 三个基本量','',
 '令g=log(复权开盘/前复权收盘)，u=log(收盘/开盘)，N+=最近20日高开天数。频率p+=N+/20；条件跳空幅度m+=Σg I(g>0)/N+；条件日内收益a+=Σu I(g>0)/N+；高开后下跌比例q-=ΣI(g>0,u<0)/N+。N+至少3，零或不足未知；该3是避免极小分母的支持要求，不是收益寻优门槛。','',
 '原H=mean[-gu I(g>0,u<0)]/var(r)=p+·E[g(-u)+|g>0]/var(r)。因此原H少，既可能因为很少高开、跳空很小，也可能因为高开后较少下跌。只有拆开后才能判断信息来源。频率/幅度的“低者更好”只作为预先固定对照，不宣称普遍方向；条件日内收益高、条件下跌比例低是机制假设。','',
 '## 同池选择','',s.to_markdown(index=False),'',
 '各规则在条件变量全部已知的共同池比较，行业至少2指数、每周至少3行业。先选再查看整行业标签，缺失不补新赢家；行业和日期等票。当前共同池与上一轮略有不同，不能跨池把收益差归因于公式变化。','',
 '## 控制后的条件日内信息','',c.to_markdown(index=False),'',
 '因变量为后续1/4周收益，同行业同信号日去均值，控制高开频率/条件幅度、隔夜波动、日波动、过去5/20/60涨幅、活跃度及对数流动性，系数对应条件日内收益变化一个去均值标准差。全样本解释性回归不是前瞻交易模型，不做因果归因。','',
 '## 覆盖及限制','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','',
 '延续全部相关背景209ETF/140指数/25行业，源目录1283、历史代表600/405指数；条件有效性缩池已单列，未只用原持仓。使用旧历史和截至11月13日成熟标签，非新样本外，静态映射、退市不全、短周过滤限制继承。日线不能证明国家队、主力或真实买卖资金流。四周收益重叠、少数年份和多次尝试需谨慎。','',
 '无实盘规则/看板更改，未模拟现金账本，不提供虚构的年化/夏普/Alpha/Beta/回撤修复/换手及四档净账户回测。','',
 '[逐年](yearly.csv) · [逐期覆盖](period_coverage.csv) · [完整同池数据](eligible_panel.parquet)']
 (OUT/'高开频率幅度与条件表现研究.md').write_text('\n'.join(report),encoding='utf-8');print(s[(s.period=='2023-2026')&s.horizon.eq(4)&s.weak].to_string(index=False));print(c[c.horizon.eq(4)&c.weak].to_string(index=False));print(cov)

def conclude():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 s=pd.read_csv(OUT/'summary.csv');z=s[s.period.eq('2023-2026')&s.horizon.eq(4)&s.weak].set_index('rule').reindex(['rawH','few_high_falls','strong_after_high'])
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained');ax.errorbar(z.vs_price*100,range(3),xerr=[(z.vs_price-z.low)*100,(z.high-z.vs_price)*100],fmt='o',capsize=5);ax.axvline(0,color='gray',lw=1)
 ax.set_yticks(range(3),['少高开回落贡献','高开后下跌比例低','高开后平均日内收益高']);ax.set_xlabel('相对同池追20日涨幅的四周收益差（百分点）');ax.set_title('点是样本均值，横线是半年块重抽样区间\n2023—2026弱市94周，未扣费、未校正历次尝试');fig.savefig(OUT/'intervals.png',dpi=160);plt.close(fig)
 p=OUT/'高开频率幅度与条件表现研究.md';text=p.read_text(encoding='utf-8')
 findings='''## 本轮发现

在相同条件变量共同池，近期弱市四周94周中，选择高开后下跌比例低的ETF，相对同行业追20日涨幅者毛收益差+0.206个百分点，区间[+0.019,+0.413]；原H低为+0.206，区间[-0.046,+0.463]。两者点估计几乎相同，前者相对后者没有确认增量。不能把区间更窄直接理解为规则更优，也未做多重尝试校正。

相反，选择高开后平均日内收益高者，毛收益差仅+0.077个百分点，区间跨零，而且近期相对低原H约-0.129个百分点。条件平均日内表现的控制回归也未确认独立信息。当前线索更像反复失败频率，而非少数大涨拉动的均值，但这只是待检验解释。

高开后下跌比例低在2020—2026逐年相对追涨点估计正；2018—2019反向，2020前分段平均-0.272个百分点。2023—2026所选组实际四周毛均值仅+0.177%，2022/2023/2026分年仍负；不是解决绝对亏损或值得频繁换仓的证据。下一步应检查条件高开次数少导致的估计噪声，按历史资料收缩概率估计，而非据本轮收益找门槛。

![区间示意](intervals.png)

'''
 if '## 本轮发现' not in text:text=text.replace('## 区间如何理解',findings+'## 区间如何理解',1)
 p.write_text(text,encoding='utf-8')

if __name__=='__main__':
 main();conclude()
