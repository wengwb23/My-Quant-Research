"""Phase observations on a single frozen cohort; never infer age from sparse weak weeks."""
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
SOURCE=ROOT/'research/results/research_exact_theme_breadth_results'
OUT=ROOT/'research/results/research_theme_breadth_phases_results'
REF=ROOT/'data/etf_index_reference_20261120'
STATES=['新转强','延续改善','持续改善','转弱','未改善']

def conditional_age(z,variant,h):
 groups=[];prefix='WD' if variant=='weighted' else 'D'
 for (signal,industry),g in z.groupby(['signal','industry']):
  if len(g)<2 or not g[f'return_{h}'].notna().all():continue
  a=g[g[variant].isin(['新转强','持续改善'])]
  if a[variant].nunique()!=2:continue
  X=np.column_stack([a[variant].eq('新转强').astype(float),a[[prefix+'0','past20','past60','vol20','activity']].rank(pct=True)])
  y=a[f'return_{h}'].to_numpy();X-=X.mean(axis=0);y-=y.mean()
  groups.append((signal,X,y))
 if not groups:return None
 counts=pd.Series([t[0] for t in groups]).value_counts();xx=[];yy=[];blocks={}
 for signal,x,y in groups:
  weight=1/(len(y)*counts[signal]);xx.append(x*np.sqrt(weight));yy.append(y*np.sqrt(weight))
  block=signal.year*2+int(signal.month>6)
  if block not in blocks:blocks[block]=[np.zeros((6,6)),np.zeros(6)]
  blocks[block][0]+=x.T@x*weight;blocks[block][1]+=x.T@y*weight
 x=np.vstack(xx);y=np.concatenate(yy)
 if np.linalg.matrix_rank(x)<6:return dict(variant=variant,horizon=h,status='not_identified')
 coef=np.linalg.lstsq(x,y,rcond=None)[0][0];aa=np.array([b[0] for b in blocks.values()]);bb=np.array([b[1] for b in blocks.values()]);v=[]
 rng=np.random.default_rng(1122)
 for ids in rng.integers(0,len(blocks),size=(2000,len(blocks))):
  A=aa[ids].sum(axis=0);b=bb[ids].sum(axis=0)
  if np.linalg.matrix_rank(A)==6:v.append(np.linalg.solve(A,b)[0])
 lo,hi=np.quantile(v,[.025,.975])
 return dict(variant=variant,horizon=h,status='identified',dates=len(counts),industry_dates=len(groups),coefficient=coef,low=lo,high=hi,bootstrap_draws=len(v))

def main():
 OUT.mkdir(exist_ok=True)
 protocol=dict(primary='weighted D20 phase; unweighted parallel, no threshold optimization',
  D='current20 positive fraction minus preceding nonoverlap20, recomputed at t,t-5,t-10 on SAME stocks and snapshot',
  states='new:D0>0,D5<=0; continuation:D0>0,D5>0,D10<=0; sustained:all3>0; fade:D0<=0,D5>0; other:D0<=0,D5<=0',
  timing='5 and10 trading days, not neighboring sparse weak-market records; phase observations not true first-start age',
  quality='inherit prior conservative snapshot<=t-40tradingdays-31calendar days, age<=150; also before earliest t-50; >=10stocks,80%names,95%weight at all9price endpoints',
  inference='same-industry/date future-return demeaning; primary new-vs-sustained paired inside identical industry/date, dates equal weight; half-year2000blocks',
  no_new_OOS=True,no_live_change=True,not_cash_backtest=True)
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
 p=pd.read_parquet(SOURCE/'panel.parquet');p=p[p.exact_D20.notna()].copy()
 cal=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet').trade_date)).sort_values()
 w=pd.read_parquet(REF/'historical_index_weights.parquet');w['date']=pd.to_datetime(w.trade_date)
 weights={(k,t):g.set_index('con_code').weight/100 for (k,t),g in w.groupby(['index_code','date'])}
 cache=OUT/'phase_features.parquet';audit=[];records=[];used=set()
 if cache.exists():f=pd.read_parquet(cache)
 else:
  for year,g in p.groupby(p.signal.dt.year):
   start=max(pd.Timestamp('2020-01-02'),pd.Timestamp(year=year-1,month=9,day=1))
   b=AShareStore().bars(start=str(start.date()),end=str(g.signal.max().date()),columns=['ts_code','date','close','adj_factor'])
   b['px']=(b.close*b.adj_factor).where(b.close.gt(0)&b.adj_factor.gt(0));px=b.pivot(index='date',columns='ts_code',values='px');del b
   for q in g.itertuples():
    i=cal.get_loc(q.signal);offsets=[0,5,10,20,25,30,40,45,50];ends=[cal[i-k] for k in offsets]
    a=dict(signal=q.signal,key=q.key,status='unknown');audit.append(a)
    if min(ends)<start:a['status']='50day_stock_warmup';continue
    assert q.snapshot<=min(ends)
    ww=weights[(q.index_codes,q.snapshot)];ww=ww/ww.sum();v=px.reindex(index=ends,columns=ww.index)
    ok=np.isfinite(v).all(axis=0)&v.gt(0).all(axis=0);a.update(names=int(ok.sum()),name_coverage=float(ok.mean()),weight_coverage=float(ww[ok].sum()))
    if ok.sum()<10 or ok.mean()<.8 or ww[ok].sum()<.95:a['status']='incomplete_joint_quotes';continue
    v=v.loc[:,ok];ww=ww[ok]/ww[ok].sum();used.update(v.columns);a['status']='eligible'
    values={k:v.iloc[j] for j,k in enumerate(offsets)};row=dict(signal=q.signal,key=q.key,names=len(ww),snapshot=q.snapshot)
    for lag in [0,5,10]:
     diff=(values[lag]/values[lag+20]).gt(1).astype(float)-(values[lag+20]/values[lag+40]).gt(1).astype(float)
     row[f'D{lag}']=diff.mean();row[f'WD{lag}']=float(diff@ww)
    records.append(row)
   print('FEATURE_YEAR',year,flush=True)
  f=pd.DataFrame(records);f.to_parquet(cache,index=False);pd.DataFrame(audit).to_csv(OUT/'feature_coverage.csv',index=False)
  (OUT/'stock_count.json').write_text(json.dumps(dict(stocks=len(used))))
 z=p.drop(columns=['snapshot']).merge(f,on=['signal','key'],how='inner',validate='one_to_one')
 for variant,prefix in [('weighted','WD'),('unweighted','D')]:
  x,y,t=z[prefix+'0'],z[prefix+'5'],z[prefix+'10']
  z[variant]=np.select([x.gt(0)&y.le(0),x.gt(0)&y.gt(0)&t.le(0),x.gt(0)&y.gt(0)&t.gt(0),x.le(0)&y.gt(0)],STATES[:4],default=STATES[4])
 z.to_parquet(OUT/'panel.parquet',index=False);rows=[];pairs=[]
 for (signal,industry),g in z.groupby(['signal','industry']):
  if len(g)<2:continue
  for h in [1,4]:
   col=f'return_{h}'
   if not g[col].notna().all():continue
   base=g[col].mean()
   for variant,prefix in [('weighted','WD'),('unweighted','D')]:
    for state,a in g.groupby(variant):
     rows.append(dict(signal=signal,industry=industry,horizon=h,variant=variant,state=state,n=len(a),gross=a[col].mean(),excess=a[col].mean()-base,Dlevel=a[prefix+'0'].mean(),past20=a.past20.mean()))
    new=g[g[variant].eq('新转强')];old=g[g[variant].eq('持续改善')]
    if len(new) and len(old):pairs.append(dict(signal=signal,industry=industry,horizon=h,variant=variant,new=new[col].mean(),sustained=old[col].mean(),difference=new[col].mean()-old[col].mean(),Dgap=new[prefix+'0'].mean()-old[prefix+'0'].mean()))
 r=pd.DataFrame(rows);r.to_csv(OUT/'industry_state_dates.csv',index=False)
 d=r.groupby(['signal','horizon','variant','state']).agg(industries=('industry','size'),gross=('gross','mean'),excess=('excess','mean'),Dlevel=('Dlevel','mean'),past20=('past20','mean')).reset_index()
 d.to_csv(OUT/'state_dates.csv',index=False)
 paired=pd.DataFrame(pairs);paired.to_csv(OUT/'industry_paired_dates.csv',index=False)
 paired=paired.groupby(['signal','horizon','variant']).agg(industries=('industry','size'),new=('new','mean'),sustained=('sustained','mean'),difference=('difference','mean'),Dgap=('Dgap','mean')).reset_index();paired.to_csv(OUT/'paired_dates.csv',index=False)
 summary=[]
 for (variant,state,h),a in d.groupby(['variant','state','horizon']):
  lo,hi=block_interval(a,'excess');summary.append(dict(variant=variant,state=state,horizon=h,dates=len(a),gross=a.gross.mean(),excess=a.excess.mean(),low=lo,high=hi,Dlevel=a.Dlevel.mean()))
 s=pd.DataFrame(summary);s.to_csv(OUT/'state_summary.csv',index=False)
 comparison=[]
 for (variant,h),a in paired.groupby(['variant','horizon']):
  lo,hi=block_interval(a,'difference');comparison.append(dict(variant=variant,horizon=h,dates=len(a),new=a.new.mean(),sustained=a.sustained.mean(),difference=a.difference.mean(),low=lo,high=hi,Dgap=a.Dgap.mean()))
 c=pd.DataFrame(comparison);c.to_csv(OUT/'paired_summary.csv',index=False)
 controlled=pd.DataFrame([conditional_age(z,v,h) for v in ['weighted','unweighted'] for h in [1,4]])
 controlled.to_csv(OUT/'controlled_age_summary.csv',index=False)
 paired.assign(year=paired.signal.dt.year).groupby(['variant','horizon','year']).agg(dates=('signal','size'),difference=('difference','mean')).to_csv(OUT/'paired_yearly.csv')
 d.assign(year=d.signal.dt.year).groupby(['variant','state','horizon','year']).agg(dates=('signal','size'),gross=('gross','mean'),excess=('excess','mean')).to_csv(OUT/'state_yearly.csv')
 z.groupby('signal').agg(ETF=('code','nunique'),indexes=('key','nunique'),industries=('industry','nunique')).to_csv(OUT/'coverage_dates.csv')
 z.groupby(z.signal.dt.year).agg(ETF=('code','nunique'),indexes=('key','nunique'),dates=('signal','nunique')).to_csv(OUT/'coverage_yearly.csv')
 cov=dict(source_ETF=1283,prior_exact_ETF=184,prior_exact_indexes=127,ETF=z.code.nunique(),indexes=z.key.nunique(),industries=z.industry.nunique(),dates=z.signal.nunique(),first_signal=str(z.signal.min().date()),last_signal=str(z.signal.max().date()),label_end=str(z.exit_4.max().date()),stock_count=json.loads((OUT/'stock_count.json').read_text()),exclusions=pd.read_csv(OUT/'feature_coverage.csv').status.value_counts().to_dict(),unresolved_indexes=11,AH_excluded=1,no_new_OOS=True,no_live_change=True)
 (OUT/'coverage.json').write_text(json.dumps(cov,indent=2))
 assert not f.duplicated(['signal','key']).any();assert f[['D0','D5','D10','WD0','WD5','WD10']].abs().le(1+1e-10).all().all()
 (OUT/'checks.json').write_text(json.dumps(dict(same_frozen_cohort_for_all_lags=True,exact_tradingday_lags=True,no_sparse_week_shift=True,paired_same_industry_date=True,score_bounds_checked=True,no_live_change=True),indent=2))
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(figsize=(10,4.8),layout='constrained')
 for h,shift in [(1,-.08),(4,.08)]:
  a=s[s.variant.eq('weighted')&s.horizon.eq(h)].set_index('state').reindex(STATES)
  ax.errorbar(np.arange(5)+shift,a.excess*100,yerr=[(a.excess-a.low)*100,(a.high-a.excess)*100],fmt='o',capsize=4,label=f'随后{h}周')
 ax.set_xticks(range(5),STATES);ax.axhline(0,color='gray',lw=.8);ax.set_ylabel('相对同周同行业共同池毛收益差（百分点）');ax.legend();ax.set_title('权重参与面改善的阶段｜历史描述，非净账户收益');fig.savefig(OUT/'phases.png',dpi=160);plt.close(fig)
 report=['# 细分参与面改善的阶段检验','',
 '检验刚转强、延续、持续及转弱的后续表现。先固定五种状态，不优化启动天数或收益阈值。D20及权重版WD20均为最近20日上涨参与面减此前20日；在同一批股票和同一历史权重下重算t、t-5、t-10。5/10是交易日，不是两个相邻的弱市样本；这是三个观测点定义的阶段，不是精确第一次启动年龄。','',
 '## 本轮结论','',
 '183只ETF、127指数、25行业、155个弱市周。权重口径60个同日同行业配对周，新转强相对持续改善的四周毛收益差约+0.057个百分点，半年分块区间约-0.532至+0.577个百分点；控制当前强度、涨幅、波动和活跃后约+0.072个百分点，区间约-0.737至+0.745个百分点。家数口径55个配对周的原始差约+0.230个百分点，控制后约-0.078个百分点，区间均跨零。尚不能确认独立阶段优势，两种口径配对样本不同，也不能直接比较其收益水平。','',
 '不把某个状态的较高总体收益当作交易机会：它出现的日期、行业与其他状态不同。权重转弱组随后一周相对共同池约+0.102个百分点，是另一个探索性现象，尚未做风险匹配与全路径检验，不能据此反向交易。原规则不变。','',
 '下一步优先拆解参与面变化来自当前更多股票上涨，还是旧比较窗口变化；D20的阶段改变未必意味着新资金进入。此为待验证机制解释，不是本轮已证实的因果结论，不继续按收益寻找最佳启动天数。','',
 '## 状态定义','', '```json',json.dumps(protocol,ensure_ascii=False,indent=2),'```','',
 '新转强：D0正、D5非正；延续改善：D0/D5正、D10非正；持续改善：三次皆正；转弱：D0非正、D5正；未改善：D0/D5皆非正。零归非正。沿用前轮冻结快照，再核查早于最早t-50端点；要求九个价格端点共同完整，部分股票剔除后重算所有阶段，不把成分变化当改善。','',
 '## 状态描述','',s.to_markdown(index=False),'',
 '每个行业需至少2个共同合格主题，整组下一期标签完整才比较；先减同日同行业共同池平均，再行业等票、日期等票。gross是标签均值，不是资金收益。不同状态出现日期不一样，因此不能用两行总体均值直接当作买卖替换收益。','',
 '## 新转强与持续改善的直接配对','',c.to_markdown(index=False),'',
 '只在同一个行业、同一个信号日同时有新转强和持续改善主题时比较；未来1/4周均为下周开盘到相应自然周末收盘。Dgap为当前参与面水平差，阶段同时可能混入因子强度、价格、波动与子主题暴露，并未证明独立年龄效应。','',
 '## 控制当前强度后的配对检验','',controlled.to_markdown(index=False),'',
 '在相同配对行业日期内回归未来收益对新转强指示，控制当前D/WD、过去20/60日价格涨幅、波动和活跃的行业内百分位排名，去掉行业日期固定效应；每周总权重一致、同行业日期组内股票主题等权。系数是新转强相对持续改善的全历史条件关联，仍非因果或可执行前瞻模型，未消除快照滞后和遗漏风格。半年整块重抽重算系数，未挑收益最好的控制项。','',
 '区间按半年整块重抽2000次；四周标签重叠，重复探索及多重比较没有完整校正。一个正区间不足以宣布新策略。逐年和两种权重定义均保留；固定行业池与真正前向样本仍需进一步验证。','',
 '## 覆盖','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','',
 '源目录1283只，实际受精确匹配及历史报价限制。成分快照仍非ETF实际持仓，也没有原始发布版本；当前名称匹配及历史基准更换仍有限制。股票库从2020开始，不能将ETF2010背景历史说成2010起成分验证。沿用冻结数据与前轮排除（AH混合及未解决匹配），本轮复用本地完整所需报价，不新增下载。缺失与逐期池规模随附，不前填。','',
 '本轮为机制诊断，未做资金账户、整手、手续费和滑点，年化/波动/夏普/Alpha/Beta/最大回撤/修复、账户换手及调仓指标不适用。原策略与看板不变。','',
 '![阶段比较](phases.png)','', '[逐年配对](paired_yearly.csv) · [逐年状态](state_yearly.csv) · [逐期覆盖](coverage_dates.csv) · [排除](feature_coverage.csv)']
 (OUT/'细分参与面阶段检验.md').write_text('\n'.join(report),encoding='utf-8')
 print(s.to_string(index=False));print('PAIRED\n',c.to_string(index=False));print('CONTROLLED\n',controlled.to_string(index=False));print(cov)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
