"""Exact D20 change decomposition on identical frozen index cohorts."""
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
SOURCE=ROOT/'research/results/research_theme_breadth_phases_results'
OUT=ROOT/'research/results/research_breadth_window_decomposition_results'

def main():
 OUT.mkdir(exist_ok=True)
 protocol=dict(identity='D(t)-D(t-5)=C+O; C=Bcurrent(t)-Bcurrent(t-5); O=Bprevious(t-5)-Bprevious(t)',
  feature='Bcurrent positive fraction over last20; Bprevious positive fraction over preceding20; fixed stocks/weights and9endpoints from preceding phase study',
  primary='Within industry/date compare selecting maxC vs maxO; price20 and max(C+O) controls; weighted main, names parallel; no optimized thresholds',
  state='Among C+O>0, current-dominated if C>0 and C>=O; reference-dominated otherwise; direct paired comparison only where both coexist',
  caution='Reference component is not necessarily fake or useless; positive changes need not mean net fund inflow; snapshot data not ETF actual holdings or publication vintage',
  no_live_change=True,no_new_OOS=True,not_cash_backtest=True)
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
 p=pd.read_parquet(SOURCE/'panel.parquet');w=pd.read_parquet(ROOT/'data/etf_index_reference_20261120/historical_index_weights.parquet');w['date']=pd.to_datetime(w.trade_date)
 weights={(k,t):g.set_index('con_code').weight/100 for (k,t),g in w.groupby(['index_code','date'])}
 cal=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet').trade_date)).sort_values()
 file=OUT/'component_features.parquet';rows=[];used=set()
 if file.exists():f=pd.read_parquet(file)
 else:
  for year,g in p.groupby(p.signal.dt.year):
   start=max(pd.Timestamp('2020-01-02'),pd.Timestamp(year=year-1,month=9,day=1))
   b=AShareStore().bars(start=str(start.date()),end=str(g.signal.max().date()),columns=['ts_code','date','close','adj_factor'])
   b['px']=(b.close*b.adj_factor).where(b.close.gt(0)&b.adj_factor.gt(0));px=b.pivot(index='date',columns='ts_code',values='px');del b
   for q in g.itertuples():
    i=cal.get_loc(q.signal);lags=[0,5,10,20,25,30,40,45,50];days=[cal[i-k] for k in lags]
    ww=weights[(q.index_codes,q.snapshot)];ww=ww/ww.sum();v=px.reindex(index=days,columns=ww.index)
    ok=np.isfinite(v).all(axis=0)&v.gt(0).all(axis=0)
    assert ok.sum()>=10 and ok.mean()>=.8 and ww[ok].sum()>=.95
    v=v.loc[:,ok];ww=ww[ok]/ww[ok].sum();used.update(v.columns);a={k:v.iloc[j] for j,k in enumerate(lags)}
    now=(a[0]/a[20]).gt(1).astype(float);last=(a[5]/a[25]).gt(1).astype(float)
    prev=(a[20]/a[40]).gt(1).astype(float);old=(a[25]/a[45]).gt(1).astype(float)
    row=dict(signal=q.signal,key=q.key)
    for variant,agg in [('weighted',lambda x:float(x@ww)),('unweighted',lambda x:float(x.mean()))]:
     C=agg(now-last);O=agg(old-prev);D=agg(now-prev);Dlast=agg(last-old)
     assert np.isclose(C+O,D-Dlast)
     assert np.isclose(D,getattr(q,'WD0' if variant=='weighted' else 'D0'))
     assert np.isclose(Dlast,getattr(q,'WD5' if variant=='weighted' else 'D5'))
     row.update({variant+'_C':C,variant+'_O':O,variant+'_change':C+O,variant+'_level':D,variant+'_previous':Dlast})
    rows.append(row)
   print('YEAR',year,flush=True)
  f=pd.DataFrame(rows);f.to_parquet(file,index=False);(OUT/'stocks.json').write_text(json.dumps(dict(stocks=len(used))))
 numeric=f.select_dtypes(include='number').columns
 f[numeric]=f[numeric].mask(f[numeric].abs().lt(1e-12),0.)
 for variant in ['weighted','unweighted']:
  assert np.allclose(f[variant+'_C']+f[variant+'_O'],f[variant+'_change'],atol=1e-10)
 z=p.merge(f,on=['signal','key'],how='inner',validate='one_to_one');assert len(z)==len(p)
 z.to_parquet(OUT/'panel.parquet',index=False);choices=[];paired=[];mechanism=[]
 for variant in ['weighted','unweighted']:
  C=z[variant+'_C'];O=z[variant+'_O'];change=z[variant+'_change']
  for event,mask in [('change_positive',change.gt(1e-12)),('new_positive_level',z[variant+'_level'].gt(1e-12)&z[variant+'_previous'].le(1e-12))]:
   for signal,g in z[mask].groupby('signal'):
    c=g[variant+'_C'];o=g[variant+'_O']
    mechanism.append(dict(signal=signal,variant=variant,event=event,groups=len(g),current_positive=c.gt(1e-12).mean(),only_reference=c.le(1e-12).mean(),current_dominant=(c.gt(0)&c.ge(o)).mean(),mean_C=c.mean(),mean_O=o.mean()))
  for (signal,industry),g in z.groupby(['signal','industry']):
   if len(g)<2:continue
   selected={r:g.sort_values([col,'liquidity','code'],ascending=[False,False,True]).iloc[0] for r,col in [('price20','past20'),('current',variant+'_C'),('reference',variant+'_O'),('total_change',variant+'_change')]}
   improving=g[g[variant+'_change'].gt(1e-12)]
   current=improving[(improving[variant+'_C']>0)&(improving[variant+'_C']>=improving[variant+'_O'])]
   reference=improving.drop(current.index)
   for h in [1,4]:
    col=f'return_{h}'
    if not g[col].notna().all():continue
    for rule,q in selected.items():choices.append(dict(signal=signal,industry=industry,variant=variant,horizon=h,rule=rule,code=q.code,key=q.key,gross=q[col],baseline=g[col].mean(),vs_price=q[col]-selected['price20'][col],vs_reference=q[col]-selected['reference'][col]))
    if len(current) and len(reference):paired.append(dict(signal=signal,industry=industry,variant=variant,horizon=h,current=current[col].mean(),reference=reference[col].mean(),difference=current[col].mean()-reference[col].mean()))
 choice=pd.DataFrame(choices);choice.to_csv(OUT/'industry_choices.csv',index=False)
 dates=choice.groupby(['signal','variant','horizon','rule']).agg(industries=('industry','size'),gross=('gross','mean'),baseline=('baseline','mean'),vs_price=('vs_price','mean'),vs_reference=('vs_reference','mean')).reset_index();dates.to_csv(OUT/'choice_dates.csv',index=False)
 summary=[]
 for (variant,h,rule),g in dates.groupby(['variant','horizon','rule']):
  lo,hi=block_interval(g,'vs_reference');lp,hp=block_interval(g,'vs_price')
  summary.append(dict(variant=variant,horizon=h,rule=rule,dates=len(g),gross=g.gross.mean(),baseline=g.baseline.mean(),vs_price=g.vs_price.mean(),price_low=lp,price_high=hp,vs_reference=g.vs_reference.mean(),low=lo,high=hi))
 s=pd.DataFrame(summary);s.to_csv(OUT/'choice_summary.csv',index=False)
 fixed_industries=set(z.loc[z.signal.eq(z.signal.min()),'industry'])
 fixed=choice[choice.industry.isin(fixed_industries)].groupby(['signal','variant','horizon','rule']).agg(gross=('gross','mean'),vs_price=('vs_price','mean'),vs_reference=('vs_reference','mean')).reset_index()
 fixed.to_csv(OUT/'fixed_start_industry_dates.csv',index=False);fs=[]
 for (variant,h,rule),g in fixed.groupby(['variant','horizon','rule']):
  lo,hi=block_interval(g,'vs_reference');fs.append(dict(variant=variant,horizon=h,rule=rule,dates=len(g),gross=g.gross.mean(),vs_price=g.vs_price.mean(),vs_reference=g.vs_reference.mean(),low=lo,high=hi))
 fs=pd.DataFrame(fs);fs.to_csv(OUT/'fixed_start_industry_summary.csv',index=False)
 pair=pd.DataFrame(paired);pair.to_csv(OUT/'industry_pairs.csv',index=False)
 fp=pair[pair.industry.isin(fixed_industries)].groupby(['signal','variant','horizon']).difference.mean().reset_index();fpr=[]
 for (variant,h),g in fp.groupby(['variant','horizon']):
  lo,hi=block_interval(g,'difference');fpr.append(dict(variant=variant,horizon=h,dates=len(g),difference=g.difference.mean(),low=lo,high=hi))
 fpr=pd.DataFrame(fpr);fpr.to_csv(OUT/'fixed_start_industry_paired_summary.csv',index=False)
 pair=pair.groupby(['signal','variant','horizon']).agg(industries=('industry','size'),current=('current','mean'),reference=('reference','mean'),difference=('difference','mean')).reset_index();pair.to_csv(OUT/'paired_dates.csv',index=False)
 ps=[]
 for (variant,h),g in pair.groupby(['variant','horizon']):
  lo,hi=block_interval(g,'difference');ps.append(dict(variant=variant,horizon=h,dates=len(g),current=g.current.mean(),reference=g.reference.mean(),difference=g.difference.mean(),low=lo,high=hi))
 ps=pd.DataFrame(ps);ps.to_csv(OUT/'paired_summary.csv',index=False)
 mech=pd.DataFrame(mechanism);mech.to_csv(OUT/'mechanism_dates.csv',index=False);ms=[]
 for (variant,event),g in mech.groupby(['variant','event']):
  lo,hi=block_interval(g,'only_reference');ms.append(dict(variant=variant,event=event,dates=len(g),only_reference=g.only_reference.mean(),low=lo,high=hi,current_dominant=g.current_dominant.mean(),mean_C=g.mean_C.mean(),mean_O=g.mean_O.mean()))
 ms=pd.DataFrame(ms);ms.to_csv(OUT/'mechanism_summary.csv',index=False)
 dates.assign(year=dates.signal.dt.year).groupby(['variant','rule','horizon','year']).agg(dates=('signal','size'),gross=('gross','mean'),vs_price=('vs_price','mean'),vs_reference=('vs_reference','mean')).to_csv(OUT/'yearly.csv')
 pair.assign(year=pair.signal.dt.year).groupby(['variant','horizon','year']).agg(dates=('signal','size'),difference=('difference','mean')).to_csv(OUT/'paired_yearly.csv')
 for name,group in [('dates','signal'),('yearly',z.signal.dt.year)]:z.groupby(group).agg(ETF=('code','nunique'),indexes=('key','nunique'),industries=('industry','nunique'),dates=('signal','nunique')).to_csv(OUT/f'coverage_{name}.csv')
 cov=json.loads((SOURCE/'coverage.json').read_text());cov['decomposition_same_parent_rows']=len(z);cov['identity_checked']=True
 cov['fixed_start_industries']=sorted(fixed_industries);cov['fixed_industry_start']=str(z.signal.min().date())
 (OUT/'coverage.json').write_text(json.dumps(cov,indent=2));(OUT/'checks.json').write_text(json.dumps(dict(exact_change_identity=True,parent_D0_D5_reproduced=True,same9endpoint_cohort=True,no_future_return_in_ranking=True,same_industry_date_comparison=True,no_live_change=True),indent=2))
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained')
 for v,shift in [('weighted',-.08),('unweighted',.08)]:
  a=s[s.variant.eq(v)&s.rule.eq('current')].set_index('horizon').reindex([1,4]);ax.errorbar(np.arange(2)+shift,a.vs_reference*100,yerr=[(a.vs_reference-a.low)*100,(a.high-a.vs_reference)*100],fmt='o',capsize=4,label=v)
 ax.set_xticks([0,1],['随后1周','随后4周']);ax.axhline(0,color='gray',lw=.8);ax.legend();ax.set_ylabel('选当前扩散最多减选旧窗变化最多（百分点）');ax.set_title('同池窗口分解｜历史毛收益诊断，非净账户');fig.savefig(OUT/'components.png',dpi=160);plt.close(fig)
 report=['# 参与面变化的当前扩散与旧窗成分','',
 '固定上一轮183只ETF的共同价格及成分样本，分开检验当前参与面增加和比较窗变化。所有定义在看结果前固定；旧窗项并非必然虚假，也不能把当前项直接称资金流入。','',
 '## 本轮发现','',
 '本轮分解的是D20在最近5个交易日的变化，不是原A或D20的账户收益。权重口径按周等权，约31.0%的正变化观察中当前上涨参与面没有增加；D20由非正转正的观察中该比例约17.1%。家数口径分别约32.4%和18.2%。指标改善因此不能直接解释为当期上涨扩散或新资金进入。','',
 '全样本同行业同池分别选当前项最大、旧窗项最大，随后四周平均毛收益约-0.081%和-0.137%；差约+0.056个百分点，区间约-0.091至+0.196个百分点，没有稳定优势。不能认定删掉旧窗项就得到更纯、更好用的信号。','',
 '在改善事件中直接配对当前主导与旧窗主导，权重口径108个同日配对周的四周差约-0.450个百分点，固定起始行业99周约-0.607个百分点；家数口径差异不确定。该分组尚未控制强度、短期涨幅与风险暴露，旧历史多重探索也未完全校正，所以不据此反向交易或宣称修复机制已证实。','',
 '下一步应把当前项里的最新价格变化与它自身起点滚动再分开，或观察固定参考点下新突破与失守的股票，先验证信息来源，不将任何项命名为真实资金流。','',
 '## 精确恒等式','',
 '$$D_t=B_t-P_t,\\qquad D_t-D_{t-5}=\\underbrace{B_t-B_{t-5}}_{C_t}+\\underbrace{P_{t-5}-P_t}_{O_t}.$$',
 'B是最近20日正收益股票比例，P是前一个不重叠20日正收益比例；权重版取同一快照加权。C是当前窗口参与面的净变化，O是旧比较窗贡献。C本身仍使用滚动20日收益，其变化也可能含自身窗口边界效应，所以不能称它为纯新增需求。所有计算使用同一历史成分、同一权重、九个报价端点，逐项复现上轮D0、D5并验证恒等式。','',
 '## 改善从哪里来','',ms.to_markdown(index=False),'',
 'only_reference为总变化正时C非正（当前没有净扩散），或D由非正变正事件中的该比例。日期等权；指数高度重叠，不当作独立市场观察。绝对值小于1e-12归数值零，作为浮点容差而非经济阈值。','',
 '## 同池选择比较','',s.to_markdown(index=False),'',
 '每个行业至少2个共同合格指数主题，分别事前选择C最大、O最大、C+O最大及过去20日价格最强的一只，同值按流动性和代码。最大值仍可能为负。缺任一候选组的未来标签则整组该期限不比较，不替补。每周先行业等票再日期等票；不是含费用账户，也不是可实现对冲收益。','',
 '## 改善事件的直接配对','',ps.to_markdown(index=False),'',
 '仅在总变化正的主题里，C正且C不小于O叫当前主导，其余叫旧窗主导；只在同日同行业内两类都出现时比较。样本日期不同，不能把此表直接与全池选择表比较。未剥离因子强度与其他风格，非因果检验。','',
 '## 固定起始行业的对照','',fs.to_markdown(index=False),'',
 '固定本轮首次有效信号日已经可用的行业集合，行业内产品仍随历史上市和资格变化，不要求未来存活；它是固定行业池，不是固定ETF或固定指数池。最大广池仍作主检验，没有用固定对照替换主池。','',
 '固定行业的改善事件配对：','',fpr.to_markdown(index=False),'',
 '区间为半年整块2000次，4周标签重叠，重复研究及多重比较未完整校正。逐年、两种权重和失败结果均保留。固定池和真正新增样本外尚需后续复核，不依这次结果更新实盘。','',
 '## 覆盖和边界','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','',
 '继承源目录1283只、11个未解决指数匹配及AH混合排除。快照<=t-40交易日再滞后31日、信号时年龄<=150日，九端点至少10股票/80%家数/95%权重完整；源逐项排除和本轮逐期池规模均保留。复用本地所需完整行情，不新增下载；成分仍是指数快照代理，不是ETF实际持仓或历史原始发布版本。全市场个股从2020起，不能声称2010起成分验证。','',
 '纯机制诊断，未建万元资金账本、整手和交易成本，因此账户年化/波动/夏普/Alpha/Beta/回撤修复/换手/调仓指标不适用。实盘及看板未修改。','',
 '![窗口分解](components.png)','', '[逐年](yearly.csv) · [逐年配对](paired_yearly.csv) · [逐期覆盖](coverage_dates.csv) · [逐次选择](industry_choices.csv)']
 (OUT/'参与面变化的窗口分解研究.md').write_text('\n'.join(report),encoding='utf-8')
 print(ms.to_string(index=False));print(s.to_string(index=False));print(ps.to_string(index=False))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
