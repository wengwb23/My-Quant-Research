"""ETF benchmark-specific historical participation; frozen stock cohorts, no live changes."""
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
OUT=ROOT/'research/results/research_exact_theme_breadth_results'
SOURCE=ROOT/'research/results/research_weak_industry_participation_results'
REF=ROOT/'data/etf_index_reference_20261120'

def main():
 OUT.mkdir(exist_ok=True)
 protocol=dict(features='D20=current20positive stock fraction minus previous nonoverlap20 fraction; WD20 same with frozen snapshot weights',
  weights='latest snapshot <= t-40tradingdays-31calendar days, age<=150calendar days at signal; same cohort at five endpoints',
  quality='all5adjusted endpoints; >=10names, >=80%names, >=95%snapshot weight; total snapshot98-102%; no filling',
  exclusion='11unresolved matches; bankAH mixed-market excluded by known explicit name; no HK assumed zero',
  comparison='Same eligible ETF-index groups; select one per industry by raw20, D20, WD20 independently; no coefficient optimization; original industry conditions fixed',
  labels='nextweek open to1/4naturalweek close, all group labels required, no substitution; exploratory gross diagnostic',
  no_new_OOS=True,no_live_change=True)
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
 p=pd.read_parquet(SOURCE/'broad_ETF_proxy_panel.parquet');p=p[p.finite_features&p.breadth20.notna()].copy()
 m=pd.read_csv(REF/'ETF_index_exact_name_mapping.csv');m=m[m.status.eq('unique_exact_match')&~m.key.str.contains('AH',case=False)]
 p=p.merge(m[['key','index_codes']],on='key',how='inner',validate='many_to_one')
 w=pd.read_parquet(REF/'historical_index_weights.parquet');w['date']=pd.to_datetime(w.trade_date)
 wg={k:g for k,g in w.groupby('index_code')}
 cal=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet').trade_date)).sort_values()
 featurefile=OUT/'exact_features.parquet';audits=[];features=[];used=set()
 if featurefile.exists():f=pd.read_parquet(featurefile)
 else:
  store=AShareStore()
  for year,g in p.groupby(p.signal.dt.year):
   start=max(pd.Timestamp('2020-01-02'),pd.Timestamp(year=year-1,month=10,day=1))
   b=store.bars(start=str(start.date()),end=str(g.signal.max().date()),columns=['ts_code','date','close','adj_factor'])
   b['px']=(b.close*b.adj_factor).where(b.close.gt(0)&b.adj_factor.gt(0));px=b.pivot(index='date',columns='ts_code',values='px').sort_index();del b
   for q in g.itertuples():
    i=cal.get_loc(q.signal);ends=[cal[i-k] for k in [0,5,10,20,40]];anchor=ends[-1]
    record=dict(signal=q.signal,key=q.key,index=q.index_codes,status='unknown');audits.append(record)
    if anchor<start:record['status']='stock_warmup_missing';continue
    choices=wg[q.index_codes];choices=choices[choices.date.le(anchor-pd.Timedelta(days=31))];day=choices.date.max()
    if pd.isna(day):record['status']='no_lagged_snapshot';continue
    record['snapshot']=day;record['age_days']=(q.signal-day).days
    if record['age_days']>150:record['status']='stale_snapshot';continue
    ww=choices[choices.date.eq(day)].set_index('con_code').weight/100
    if not .98<=ww.sum()<=1.02:record['status']='snapshot_sum_invalid';continue
    ww=ww/ww.sum();values=px.reindex(index=ends,columns=ww.index)
    valid=np.isfinite(values).all(axis=0)&values.gt(0).all(axis=0)
    record.update(names=len(ww),valid_names=int(valid.sum()),weight_coverage=float(ww[valid].sum()),name_coverage=float(valid.mean()))
    if valid.sum()<10 or valid.mean()<.8 or ww[valid].sum()<.95:record['status']='incomplete_stock_quotes';continue
    v=values.loc[:,valid];weights=ww[valid]/ww[valid].sum();used.update(v.columns)
    now=(v.iloc[0]/v.iloc[3]-1).gt(0).astype(float);previous=(v.iloc[3]/v.iloc[4]-1).gt(0).astype(float)
    record['status']='eligible'
    features.append(dict(signal=q.signal,key=q.key,exact_B20=now.mean(),exact_D20=(now-previous).mean(),weighted_D20=float((now-previous)@weights),snapshot=day,names=len(v.columns),weight_coverage=record['weight_coverage']))
   print('YEAR',year,flush=True)
  f=pd.DataFrame(features);f.to_parquet(featurefile,index=False);pd.DataFrame(audits).to_csv(OUT/'feature_coverage.csv',index=False)
  (OUT/'effective_stock_count.json').write_text(json.dumps(dict(stocks=len(used))))
 z=p.merge(f,on=['signal','key'],how='left',validate='one_to_one');z.to_parquet(OUT/'panel.parquet',index=False)
 parent=pd.read_parquet(SOURCE/'industry_date_panel.parquet');parent=parent[parent.scope.eq('dynamic')]
 contexts=[]
 for signal,g in parent.groupby('signal'):
  positive=g.past20.gt(0);med=g.loc[positive,'breadth20_change'].median();hi=positive&g.breadth20_change.gt(med)
  valid=hi.sum()>=3 and (positive&~hi).sum()>=3
  for r in g.itertuples():contexts.append(dict(signal=signal,industry=r.industry,positive=r.past20>0,high=valid and r.past20>0 and r.breadth20_change>med))
 context=pd.DataFrame(contexts);rows=[]
 for (signal,industry),g in z[z.exact_D20.notna()].groupby(['signal','industry']):
  if len(g)<2:continue
  ctx=context[context.signal.eq(signal)&context.industry.eq(industry)].iloc[0]
  choices={name:g.sort_values([score,'liquidity','code'],ascending=[False,False,True]).iloc[0] for name,score in [('price20','past20'),('exact_D20','exact_D20'),('weighted_D20','weighted_D20')]}
  for h in [1,4]:
   col=f'return_{h}'
   if not g[col].notna().all():continue
   row=dict(signal=signal,industry=industry,horizon=h,groups=len(g),positive=ctx.positive,high=ctx.high,baseline=g[col].mean())
   for name,q in choices.items():row[name]=q[col];row[name+'_code']=q.code
   rows.append(row)
 r=pd.DataFrame(rows);r.to_csv(OUT/'industry_choices.csv',index=False)
 dated=[]
 for (signal,h),g in r.groupby(['signal','horizon']):
  for scope,a in [('all',g),('positive',g[g.positive]),('original_high',g[g.high])]:
   if a.empty:continue
   for rule in ['price20','exact_D20','weighted_D20']:
    dated.append(dict(signal=signal,horizon=h,scope=scope,rule=rule,industries=len(a),selected=a[rule].mean(),baseline=a.baseline.mean(),delta=a[rule].mean()-a.baseline.mean(),vs_price=a[rule].mean()-a.price20.mean()))
 d=pd.DataFrame(dated);d.to_csv(OUT/'date_results.csv',index=False);summary=[]
 for (scope,h,rule),a in d.groupby(['scope','horizon','rule']):
  lo,hi=block_interval(a,'vs_price');dl,dh=block_interval(a,'delta')
  summary.append(dict(scope=scope,horizon=h,rule=rule,dates=len(a),selected=a.selected.mean(),baseline=a.baseline.mean(),delta=a.delta.mean(),delta_low=dl,delta_high=dh,vs_price=a.vs_price.mean(),low=lo,high=hi))
 s=pd.DataFrame(summary);s.to_csv(OUT/'summary.csv',index=False)
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 fig,ax=plt.subplots(figsize=(9,4.8),layout='constrained')
 for scope,shift in [('all',-.12),('original_high',.12)]:
  t=s[s.scope.eq(scope)&s.horizon.eq(4)&s.rule.ne('price20')].set_index('rule').reindex(['exact_D20','weighted_D20'])
  ax.errorbar(np.arange(2)+shift,t.vs_price*100,yerr=[(t.vs_price-t.low)*100,(t.high-t.vs_price)*100],fmt='o',capsize=4,label='全部可比较弱市周' if scope=='all' else '原行业扩张较多条件')
 ax.set_xticks([0,1],['细分指数上涨家数扩张','细分指数权重参与面扩张']);ax.axhline(0,color='gray',lw=.8);ax.legend();ax.set_ylabel('相对同池20日价格领涨法的四周毛收益差（百分点）');ax.set_title('细分指数自身参与面｜历史诊断与半年分块区间，非净账户收益')
 fig.savefig(OUT/'exact_breadth.png',dpi=160);plt.close(fig)
 d.assign(year=d.signal.dt.year).groupby(['scope','horizon','rule','year']).agg(dates=('signal','size'),selected=('selected','mean'),vs_price=('vs_price','mean'),delta=('delta','mean')).to_csv(OUT/'yearly.csv')
 z[z.exact_D20.notna()].groupby('signal').agg(ETF=('code','nunique'),indexes=('key','nunique'),industries=('industry','nunique')).to_csv(OUT/'coverage_dates.csv')
 z[z.exact_D20.notna()].groupby(z[z.exact_D20.notna()].signal.dt.year).agg(ETF=('code','nunique'),indexes=('key','nunique'),dates=('signal','nunique')).to_csv(OUT/'coverage_yearly.csv')
 cov=dict(source_ETF=1283,previous_related_ETF=201,previous_text_groups=139,matched_pure_domestic_indexes=127,
  eligible_ETF=int(z.loc[z.exact_D20.notna(),'code'].nunique()),eligible_indexes=int(f.key.nunique()),
  industries=int(z.loc[z.exact_D20.notna(),'industry'].nunique()),dates=int(f.signal.nunique()),first_signal=str(f.signal.min().date()),last_signal=str(f.signal.max().date()),label_end=str(z.exit_4.max().date()),
  snapshot_first=str(f.snapshot.min().date()),snapshot_last=str(f.snapshot.max().date()),stock_count=json.loads((OUT/'effective_stock_count.json').read_text()),
  exclusions=pd.read_csv(OUT/'feature_coverage.csv').status.value_counts().to_dict(),unresolved_mapping=11,explicit_AH_excluded=1,no_new_OOS=True,no_live_change=True)
 (OUT/'coverage.json').write_text(json.dumps(cov,indent=2))
 assert f.snapshot.le(f.signal-pd.Timedelta(days=31)).all();assert not f.duplicated(['signal','key']).any()
 anchors=f.signal.map({t:cal[cal.get_loc(t)-40] for t in f.signal.unique()})
 assert f.snapshot.le(anchors-pd.Timedelta(days=31)).all()
 assert (f.signal-f.snapshot).dt.days.le(150).all()
 assert f.weight_coverage.ge(.95).all() and f.names.ge(10).all()
 assert f[['exact_D20','weighted_D20']].abs().le(1+1e-10).all().all()
 (OUT/'checks.json').write_text(json.dumps(dict(cohort_frozen_before_both_windows=True,snapshot_lag_and_age_checked=True,
  minimum_weight_coverage_checked=True,score_bounds_checked=True,unique_signal_theme=True,no_live_change=True),indent=2))
 report=['# 细分指数自身参与面的同池验证','',
 '本轮将一级行业参与面细化到ETF所跟踪指数自身的历史成分，独立检验按20日价格、成分参与面扩张及权重参与面扩张挑选行业内部ETF。并非ETF真实持仓穿透，也未把新数据当成新增样本外。','',
 '## 主要结果','',
 '184只ETF、127个指数、25行业、156个弱市周，实际使用3382只成分股。全部可比较弱市周，同行业内选价格20日最强者，随后四周平均毛收益-0.224%；选上涨家数扩张最大者-0.053%；选权重参与面扩张最大者-0.017%。后两者比价格法平均多0.172/0.208个百分点，半年分块探索区间约[0.035,0.301]/[0.060,0.354]个百分点。相对同池全部主题平均的优势区间则跨零，尚无稳定正收益证据。','',
 '原行业高扩张条件中的82个共同周，四周价格法+0.084%，家数法-0.065%，权重法-0.095%；权重法比价格法少约0.179个百分点，区间约[-0.330,-0.009]个百分点。其一周结果却偏正。行业内参与面信号的作用可能依赖状态及期限，不能将行业扩张与细分扩张当作两个越叠越好的加分项，也不能据此证明过热/资金撤退机制。','',
 '这些条件周数与上一轮80周不同：本轮剔除混合指数及不合格精确成分，要求同一新子池内全部标签完整；没有改变旧行业条件，但标签完整性及至少双主题资格改变，不能把数值变化全归因于因子。所有直接规则比较均在本轮同池同日期内进行。','',
 '## 计算与可得性','',
 'D20为当前20日上涨家数比例减前一个不重叠20日比例；WD20用同一历史快照权重加权。使用不晚于信号前40交易日再滞后31日的最新权重，信号时年龄不超过150日；同一批股票、同一权重在全部五个端点冻结。至少10只股票、80%家数和95%权重端点报价完整；缺价不填零。快照总权重需98%—102%，有效股权重再归一化。这些是保守数据质量要求，没有按收益优化。','',
 '所有指标只用信号前数据；指数权重下载于2026-11-20，仍没有原始发布版本，滞后不能证明历史原始可得性。当前指数全名用于匹配，历史ETF跟踪基准变化仍是限制。银行AH混合指数单列排除，11个未解决匹配不猜测。一级行业代理在同一行业内取值相同，无法用于挑选行业内部ETF，因此以同池平均及价格领涨法为直接对照，不宣称已完成原策略全流程的替换回测。','',
 '## 同行业同池选择结果','',s.to_markdown(index=False),'',
 '每个行业需至少两个具有精确特征的指数代表，三条规则在完全相同事前池内各选一只；同分以事前流动性、代码排序。取指标最高者不代表该指标必为正，可能只是收缩较少。先选择再检查完整未来标签，缺失不替补。baseline为同池全部指数平均；vs_price为相对同池价格领涨法差；每周行业等票，然后周等票。original_high保留前轮行业条件，子池变小后不等同原80周账户。','',
 '样本限制：all仍是原弱市（沪深300过去20日负）中的可映射行业，不是所有市场；positive和original_high继续用原行业ETF均值/参与面条件，没有根据新结果调整门槛。半年整块2000次区间，四周标签重叠，未做重复研究全路径校正。逐年结果保留。','',
 '## 覆盖审计','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','',
 '全市场个股库从2020年开始，ETF背景源目录含2010起历史，但本机制不能伪称2010起全市场成分验证。指数老快照和新品数据不足等逐条排除。动态历史可用池及同一行业共同池比较，未要求未来存活；固定行业池对照与新增前向样本仍需后续验证，不据此推广为全市场规律。','',
 '本轮为毛收益机制诊断，未模拟整手、佣金或滑点，账户收益、年化、夏普、Alpha/Beta、回撤修复、换手及调仓绩效不适用。实盘与看板未改。','',
 '![细分参与面](exact_breadth.png)','', '[逐年结果](yearly.csv) · [逐期覆盖](coverage_dates.csv) · [特征排除](feature_coverage.csv) · [每次选择](industry_choices.csv)']
 (OUT/'细分指数自身参与面验证.md').write_text('\n'.join(report),encoding='utf-8')
 print(s.to_string(index=False));print(cov)

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
