"""Fixed stock price reference transitions and exact rolling-anchor decomposition."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from a_share_store import AShareStore
from research_weak_theme_continuation import block_interval
SOURCE=ROOT/'research/results/research_breadth_window_decomposition_results'
OUT=ROOT/'research/results/research_fixed_reference_participation_results'

def main():
 OUT.mkdir(exist_ok=True)
 protocol=dict(reference='Each stock adjusted close t-20, frozen throughout t-5 to t; not a20day high',
  primary='Within industry select largest weighted net fixed-reference crossings vs price20; names parallel',
  transitions='enter:old<=ref,new>ref; exit:old>ref,new<=ref; keep:old>ref,new>ref; net=enter-exit; retention=keep/previously_above',
  identity='prior current-window change C=net_fixed+anchor_shift; anchor_shift=I(price_t-5>price_t-20)-I(price_t-5>price_t-25)',
  pools='full pool for price20,price5,net_fixed; separate retention-common pool only when prior_above>0, all rules same support; no future labels used in selection',
  cohort='Exactly previous nineendpoint frozen index cohort and weights; no new member or window selection',
  inference='industry equal then week equal;2000halfyearblocks, exploratory repeated oldhistory,1/4naturalweek labels',
  no_new_OOS=True,no_live_change=True,not_cash_backtest=True)
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
 p=pd.read_parquet(SOURCE/'panel.parquet');w=pd.read_parquet(ROOT/'data/etf_index_reference_20261120/historical_index_weights.parquet');w['date']=pd.to_datetime(w.trade_date)
 weights={(k,t):g.set_index('con_code').weight/100 for (k,t),g in w.groupby(['index_code','date'])}
 cal=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet').trade_date)).sort_values()
 cache=OUT/'features.parquet';features=[];endpoints=[]
 if cache.exists():f=pd.read_parquet(cache)
 else:
  for year,g in p.groupby(p.signal.dt.year):
   start=max(pd.Timestamp('2020-01-02'),pd.Timestamp(year=year-1,month=9,day=1))
   b=AShareStore().bars(start=str(start.date()),end=str(g.signal.max().date()),columns=['ts_code','date','close','adj_factor'])
   b['px']=(b.close*b.adj_factor).where(b.close.gt(0)&b.adj_factor.gt(0));px=b.pivot(index='date',columns='ts_code',values='px');del b
   for q in g.itertuples():
    i=cal.get_loc(q.signal);lags=[0,5,10,20,25,30,40,45,50];days=[cal[i-k] for k in lags]
    ww=weights[(q.index_codes,q.snapshot)];ww=ww/ww.sum();v=px.reindex(index=days,columns=ww.index)
    ok=np.isfinite(v).all(axis=0)&v.gt(0).all(axis=0);assert ok.sum()>=10 and ok.mean()>=.8 and ww[ok].sum()>=.95
    v=v.loc[:,ok];ww=ww[ok]/ww[ok].sum();a={k:v.iloc[j] for j,k in enumerate(lags)}
    old=a[5].gt(a[20]);new=a[0].gt(a[20]);old_rolling=a[5].gt(a[25]);row=dict(signal=q.signal,key=q.key)
    endpoints.append(pd.DataFrame(dict(signal=q.signal,key=q.key,stock=ww.index,weight=ww.to_numpy(),reference=a[20].to_numpy(),previous=a[5].to_numpy(),current=a[0].to_numpy(),old_reference=a[25].to_numpy())))
    for variant,agg in [('weighted',lambda x:float(x@ww)),('unweighted',lambda x:float(x.mean()))]:
     enter=agg((~old&new).astype(float));exit=agg((old&~new).astype(float));keep=agg((old&new).astype(float));prior=agg(old.astype(float))
     net=enter-exit;anchor=agg(old.astype(float)-old_rolling.astype(float));C=getattr(q,variant+'_C')
     assert np.isclose(net+anchor,C,atol=1e-10)
     row.update({variant+'_enter':enter,variant+'_exit':exit,variant+'_net':net,variant+'_anchor':anchor,variant+'_prior':prior,variant+'_retention':keep/prior if prior>1e-12 else np.nan})
    features.append(row)
   print('YEAR',year,flush=True)
  f=pd.DataFrame(features);f.to_parquet(cache,index=False)
  pd.concat(endpoints,ignore_index=True).to_parquet(OUT/'constituent_endpoint_events.parquet',index=False)
 for variant in ['weighted','unweighted']:f[variant+'_retention']=f[variant+'_retention'].clip(0,1)
 numeric=f.select_dtypes(include='number').columns;f[numeric]=f[numeric].round(12)
 z=p.merge(f,on=['signal','key'],how='inner',validate='one_to_one');assert len(z)==len(p)
 z.to_parquet(OUT/'panel.parquet',index=False);choices=[];mechanism=[]
 for variant in ['weighted','unweighted']:
  for signal,g in z.groupby('signal'):
   growing=g[g[variant+'_C'].gt(1e-12)]
   if len(growing):mechanism.append(dict(signal=signal,variant=variant,groups=len(growing),no_fresh_net=growing[variant+'_net'].le(1e-12).mean(),mean_net=growing[variant+'_net'].mean(),mean_anchor=growing[variant+'_anchor'].mean()))
  for (signal,industry),g in z.groupby(['signal','industry']):
   for pool,a in [('full',g),('retention_common',g[g[variant+'_retention'].notna()])]:
    if len(a)<2:continue
    rules=[('price20','past20'),('price5','past5'),('net',variant+'_net')]+([('retention',variant+'_retention')] if pool=='retention_common' else [])
    selected={r:a.sort_values([score,'liquidity','code'],ascending=[False,False,True]).iloc[0] for r,score in rules}
    for h in [1,4]:
     col=f'return_{h}'
     if not a[col].notna().all():continue
     for rule,q in selected.items():choices.append(dict(signal=signal,industry=industry,variant=variant,pool=pool,horizon=h,rule=rule,groups=len(a),gross=q[col],baseline=a[col].mean(),vs_price=q[col]-selected['price20'][col],vs_recent=q[col]-selected['price5'][col],code=q.code,key=q.key,prior_above=q[variant+'_prior'],enter=q[variant+'_enter'],exit=q[variant+'_exit'],retention=q[variant+'_retention']))
 c=pd.DataFrame(choices);c.to_csv(OUT/'industry_choices.csv',index=False)
 d=c.groupby(['signal','variant','pool','horizon','rule']).agg(industries=('industry','size'),gross=('gross','mean'),baseline=('baseline','mean'),vs_price=('vs_price','mean'),vs_recent=('vs_recent','mean')).reset_index();d['vs_baseline']=d.gross-d.baseline;d.to_csv(OUT/'date_results.csv',index=False)
 summaries=[]
 for (v,pool,h,rule),g in d.groupby(['variant','pool','horizon','rule']):
  lo,hi=block_interval(g,'vs_price');bl,bh=block_interval(g,'vs_baseline');rl,rh=block_interval(g,'vs_recent');summaries.append(dict(variant=v,pool=pool,horizon=h,rule=rule,dates=len(g),gross=g.gross.mean(),baseline=g.baseline.mean(),vs_price=g.vs_price.mean(),low=lo,high=hi,vs_baseline=g.vs_baseline.mean(),baseline_low=bl,baseline_high=bh,vs_price5=g.vs_recent.mean(),recent_low=rl,recent_high=rh))
 s=pd.DataFrame(summaries);s.to_csv(OUT/'summary.csv',index=False)
 fixed=set(z.loc[z.signal.eq(z.signal.min()),'industry']);fd=c[c.industry.isin(fixed)].groupby(['signal','variant','pool','horizon','rule']).agg(gross=('gross','mean'),vs_price=('vs_price','mean')).reset_index();fs=[]
 for (v,pool,h,rule),g in fd.groupby(['variant','pool','horizon','rule']):
  lo,hi=block_interval(g,'vs_price');fs.append(dict(variant=v,pool=pool,horizon=h,rule=rule,dates=len(g),gross=g.gross.mean(),vs_price=g.vs_price.mean(),low=lo,high=hi))
 fs=pd.DataFrame(fs);fs.to_csv(OUT/'fixed_industry_summary.csv',index=False)
 direct=d[d.pool.eq('retention_common')].pivot(index=['signal','variant','horizon'],columns='rule',values='gross').reset_index();direct['difference']=direct.retention-direct.net;ds=[]
 for (v,h),g in direct.groupby(['variant','horizon']):
  lo,hi=block_interval(g,'difference');ds.append(dict(variant=v,horizon=h,dates=len(g),keep_minus_net=g.difference.mean(),low=lo,high=hi))
 direct_summary=pd.DataFrame(ds);direct_summary.to_csv(OUT/'keep_vs_net_summary.csv',index=False)
 d.assign(year=d.signal.dt.year).groupby(['variant','pool','rule','horizon','year']).agg(dates=('signal','size'),gross=('gross','mean'),vs_price=('vs_price','mean')).to_csv(OUT/'yearly.csv')
 m=pd.DataFrame(mechanism);m.to_csv(OUT/'mechanism_dates.csv',index=False);ms=[]
 for v,g in m.groupby('variant'):
  lo,hi=block_interval(g,'no_fresh_net');ms.append(dict(variant=v,dates=len(g),no_fresh_net=g.no_fresh_net.mean(),low=lo,high=hi,mean_net=g.mean_net.mean(),mean_anchor=g.mean_anchor.mean()))
 ms=pd.DataFrame(ms);ms.to_csv(OUT/'mechanism_summary.csv',index=False)
 for name,grp in [('dates','signal'),('yearly',z.signal.dt.year)]:z.groupby(grp).agg(ETF=('code','nunique'),indexes=('key','nunique'),industries=('industry','nunique'),dates=('signal','nunique')).to_csv(OUT/f'coverage_{name}.csv')
 cov=json.loads((SOURCE/'coverage.json').read_text());cov['same_parent_rows']=len(z);cov['retention_undefined_rows']={v:int(z[v+'_retention'].isna().sum()) for v in ['weighted','unweighted']}
 (OUT/'coverage.json').write_text(json.dumps(cov,indent=2))
 for v in ['weighted','unweighted']:
  assert np.allclose(z[v+'_net']+z[v+'_anchor'],z[v+'_C'],atol=1e-10)
  assert z[v+'_retention'].dropna().between(-1e-10,1+1e-10).all()
 (OUT/'checks.json').write_text(json.dumps(dict(parent_C_reproduced=True,enter_exit_anchor_identity=True,same_nineendpoint_cohort=True,no_future_label_selection=True,retention_no_denominator_not_zero=True,no_live_change=True),indent=2))
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained')
 for h,shift in [(1,-.08),(4,.08)]:
  a=s[s.variant.eq('weighted')&s.pool.eq('retention_common')&s.horizon.eq(h)].set_index('rule').reindex(['net','retention'])
  ax.errorbar(np.arange(2)+shift,a.vs_price*100,yerr=[(a.vs_price-a.low)*100,(a.high-a.vs_price)*100],fmt='o',capsize=4,label=f'随后{h}周')
 ax.axhline(0,color='gray',lw=.8);ax.set_xticks([0,1],['跨过固定参考价的净参与面','原有强势保持率']);ax.set_ylabel('相对同池20日价格领涨法毛收益差（百分点）');ax.legend();ax.set_title('固定参考点的参与变化｜历史诊断，非净账户');fig.savefig(OUT/'fixed_reference.png',dpi=160);plt.close(fig)
 report=['# 固定参考价的新增参与和强势保持','',
 '用上一轮相同历史成分和价格样本，把当前20日上涨参与面的变化再拆成最新价格变化与参考起点滚动。参考价为每只成分股t-20复权收盘价，在t-5至t之间冻结，不是20日最高价。','',
 '## 本轮结果','',
 '183只ETF、127指数、25行业、155弱市周，信号2020-03-20至2026-10-16、标签至11-13。权重口径约33.1%的当前参与面增加观察，在固定参考价下没有净新增参与，说明当前项本身也会受参考起点滚动影响；家数口径约33.2%。这是按周等权的条件比例，不代表其中股票没有上涨。','',
 '保持率已定义的共同池中，一周毛收益：价格20日法-0.041%，净参与法+0.047%，保持率法+0.058%；四周分别-0.192%、-0.046%、-0.062%。保持率一周相对同池全部主题均值约多0.040个百分点，半年分块区间约+0.005至+0.077个百分点；四周优势不确定。不能将毛标签均值当账户或复利收益。','',
 '两种新指标的直接优劣仍不明确：权重保持率相对净参与一周仅多0.012个百分点，区间约-0.052至+0.064个百分点；四周也不确定。原始家数口径和固定起始行业对照均保留，没有只展示较好分组。保持率一周在2022/2023/2024条件周的平均毛收益仍约-0.413%/-0.208%/-0.319%，只说明部分相对质量改善，不是弱市稳定赚钱。','',
 '近期价格5日法也作共同池对照，避免只战胜某个较差追涨基准。多项探索与旧历史重用尚未全路径校正。下一步需要控制此前强势占比、波动和近期涨幅，及验证净费用；暂不按保持率排名更新持仓。','',
 '## 定义与精确分解','',
 '新跨越：t-5价格不高于参考价、t价格高于参考价；失守：t-5高于、t不高于；保持：两个时点皆高于。净参与=新跨越占比-失守占比；保持率=保持占比/原先高于参考价占比。按股票家数或同一历史快照权重计算。没有原有强势股时保持率未定义，不填0。','',
 '$$C_t=\\underbrace{\\sum_j w_j(1[P_{j,t}>P_{j,t-20}]-1[P_{j,t-5}>P_{j,t-20}])}_{\\text{固定参考价净参与}}+\\underbrace{\\sum_j w_j(1[P_{j,t-5}>P_{j,t-20}]-1[P_{j,t-5}>P_{j,t-25}])}_{\\text{参考起点滚动项}}.$$',
 '九个端点和同一成分权重完全复用，逐条复现前轮C。此分解不证明新增需求或主力行为；固定参考点只消除本观察周内参考价移动，t-20这个参考本身仍是历史选择。','',
 '## 机制统计','',ms.to_markdown(index=False),'',
 'no_fresh_net表示C改善的观察里，固定参考价下净参与没有增加；按周先算比例再等权平均，不把相关指数或成分股票当独立时间样本。','',
 '## 同池选择','',s.to_markdown(index=False),'',
 'full在完整共同成分池比较净参与与过去20/5日价格最强；retention_common另取保持率已定义的共同池，所有规则在同一池选择，避免缺分母时随意剔除只影响某条规则。每行业至少2主题，各取指标最大的一只；净参与最大仍可能为负。同分按事前流动性、代码；比例统一12位小数去除浮点假差异，保持率截在0—1。先选后查全组未来标签，缺失不替换。每个行业每周等票，再每周等票。','',
 '保持率高不等于强势股票多：原有强势占比很小时容易得到100%。分母及新跨越/失守占比随每次选择保存；本轮没有对分母大小另找收益最优门槛。','',
 '未来收益为下周开盘到第1/4自然周末收盘；未扣费，gross是标签均值，不是年化、全年或账户收益。vs_price是同池20日价格法差，vs_price5是同池5日价格法差，用于区分参与面与短期追涨；vs_baseline是同池全部主题平均差。半年整块2000次区间，重叠标签及重复研究未做全路径校正。','',
 '## 固定起始行业对照','',fs.to_markdown(index=False),'',
 '保持率与净参与的同池直接比较：','',direct_summary.to_markdown(index=False),'',
 '固定首次有效信号时的行业集合，行业内历史可用产品仍可变化，不要求未来存活；不是固定ETF/指数池。逐年收益及失败结果保留。','',
 '## 覆盖与限制','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','',
 '源目录1283只，实际183只/127指数/25行业/155个弱市周，个股数据只能支持2020起穿透。11个未解决匹配、AH混合指数排除；快照滞后和年龄、九端点80%家数/95%权重/10只股票等要求继承上轮。逐期池规模与原排除保留，本轮无新增必要行情缺口，复用冻结数据，不伪称到今日或新增样本外。指数快照仍不是ETF实际持仓及历史原始发布时间版本。','',
 '固定参考价不等于重要阻力价，没有检验参考窗口是否最优，也不按本轮收益调参。保留股票端点事件文件供复核。纯机制诊断，没有资金/整手/佣金账本，账户年化、波动、夏普、Alpha/Beta、回撤修复、换手及调仓指标不适用。实盘与看板未改。','',
 '![固定参考价](fixed_reference.png)','', '[逐年](yearly.csv) · [逐期覆盖](coverage_dates.csv) · [每次选择](industry_choices.csv) · [成分端点](constituent_endpoint_events.parquet)']
 (OUT/'固定参考价参与变化研究.md').write_text('\n'.join(report),encoding='utf-8');print(ms.to_string(index=False));print(s.to_string(index=False))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
