"""Structured model inputs: broad original A and precise internal participation; same-support ablations."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from research_nonlinear_market_model import LOCAL,MARKET
from research_weak_theme_continuation import block_interval
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_structured_market_model_results'
AF=['A5','A20','priorA20','beta_market','beta_size']
INTERNAL=['weighted_level','weighted_net','weighted_retention']


def original_A(p):
 cal=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet').trade_date)).sort_values()
 def price(code):return pd.read_parquet(ROOT/f'data/etf_full_history_2010/daily/{code}.parquet').set_index('date').adj_close.reindex(cal)
 m=price('510300.SH');s=price('510500.SH');mr=m.pct_change(fill_method=None);sr=s.pct_change(fill_method=None)-mr
 results=[];checks=[]
 for code,g in p.groupby('code'):
  px=price(code);r=px.pct_change(fill_method=None);raw=pd.DataFrame(dict(m=mr,s=sr,y=r)).dropna(how='any').reindex(cal)
  betas=[]
  for window,minimum in [(252,200),(60,50)]:
   means=raw.rolling(window,min_periods=minimum).mean()
   cov=lambda x,y:(raw[x]*raw[y]).rolling(window,min_periods=minimum).mean()-means[x]*means[y]
   mm=cov('m','m');ss=cov('s','s');ms=cov('m','s');my=cov('m','y');sy=cov('s','y');det=mm*ss-ms*ms
   b=pd.DataFrame(dict(bm=(my*ss-sy*ms)/det.where(det.gt(1e-20)),bs=(sy*mm-my*ms)/det.where(det.gt(1e-20))))
   betas.append(b)
   # Check the actual final usable sample against intercept OLS, not a mirrored rolling formula.
   valid=b.dropna()
   if len(valid):
    t=valid.index[-1];i=cal.get_loc(t);a=raw.iloc[max(0,i-window+1):i+1].dropna()
    exact=np.linalg.lstsq(np.column_stack([np.ones(len(a)),a[['m','s']]]),a.y,rcond=None)[0][1:]
    np.testing.assert_allclose(b.loc[t],exact,atol=1e-7,rtol=1e-7);checks.append(dict(code=code,window=window,n=len(a),error=float(abs(b.loc[t].to_numpy()-exact).max())))
  b=(betas[0]+betas[1])/2
  f=pd.DataFrame(dict(beta_market=b.bm,beta_size=b.bs))
  for n in [5,20]:f[f'A{n}']=px/px.shift(n)-1-b.bm*(m/m.shift(n)-1)-b.bs*((s/s.shift(n)-1)-(m/m.shift(n)-1))
  f['priorA20']=px.shift(20)/px.shift(40)-1-b.bm*(m.shift(20)/m.shift(40)-1)-b.bs*((s.shift(20)/s.shift(40)-1)-(m.shift(20)/m.shift(40)-1))
  f=f.reindex(g.signal);f['code']=code;f.index.name='signal';results.append(f.reset_index())
 pd.DataFrame(checks).to_csv(OUT/'OLS_reconstruction_checks.csv',index=False)
 return pd.concat(results,ignore_index=True)


def model(kind):
 if kind=='linear':return make_pipeline(StandardScaler(),Ridge(alpha=1))
 return HistGradientBoostingRegressor(max_leaf_nodes=7,min_samples_leaf=100,max_iter=100,learning_rate=.05,l2_regularization=10,early_stopping=False,random_state=1121)


def main():
 OUT.mkdir(exist_ok=True)
 protocol=dict(no_live_change=True,no_new_OOS=True,not_cash_backtest=True,training='annual expanding, labels ended before Jan1, >=40 training weeks, >=500 rows; test2023-2026',capacity='same prior fixed Ridge and shallow boosting parameters; no grid search',target='future return minus same-date same-support mean',support='broad_A: finite price/state/A; weak_internal: additional precise participation fields, observed only in earlier weak-market dataset',A='raw total return minus bm*R300 minus bs*(R500-R300); average 252/60 intercept OLS slopes min200/50 paired daily observations; current slopes also used for prior20; no intercept deducted')
 (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 p=pd.read_parquet(ROOT/'research/results/research_weak_market_winners_results/broad_signal_panel.parquet')
 m=pd.read_csv(ROOT/'research/results/research_weak_industry_participation_results/ETF_theme_mapping.csv');m=m[m.industry.notna()&~m.key.str.contains('AH',case=False)]
 mk=p.groupby('signal').agg(breadth20=('past20',lambda x:x.gt(0).sum()/x.notna().sum()),dispersion20=('past20','std'),market_vol_proxy=('vol20','median'),mean_activity=('activity','mean'))
 q=p.merge(m[['key','industry']],on='key',validate='many_to_one').join(mk,on='signal');q['relative20']=q.past20-q.groupby('signal').past20.transform('mean')
 a=original_A(q);a.to_parquet(OUT/'original_A_features.parquet',index=False);q=q.merge(a,on=['signal','code'],validate='one_to_one')
 internal=pd.read_parquet(ROOT/'research/results/research_fixed_reference_participation_results/panel.parquet')
 q=q.merge(internal[['signal','key','code']+INTERNAL],on=['signal','key','code'],how='left',validate='one_to_one')
 full=LOCAL+MARKET+AF
 common=q[np.isfinite(q[full]).all(axis=1)].copy();narrow=common[np.isfinite(common[INTERNAL]).all(axis=1)].copy()
 scopes=dict(broad_A=(common,{'price_state':LOCAL+MARKET,'price_state_A':full}),weak_internal=(narrow,{'price_state':LOCAL+MARKET,'price_state_A':full,'full_internal':full+INTERNAL}))
 predictions=[];folds=[];coverage=[];importance=[]
 for scope,(pool,groups) in scopes.items():
  coverage.append(dict(scope=scope,ETFs=pool.code.nunique(),indexes=pool.key.nunique(),industries=pool.industry.nunique(),dates=pool.signal.nunique(),rows=len(pool),first=str(pool.signal.min().date()),last=str(pool.signal.max().date())))
  pool.groupby('signal').agg(indexes=('key','nunique'),ETF=('code','nunique'),industries=('industry','nunique')).to_csv(OUT/f'{scope}_period_coverage.csv')
  for h in [1,4]:
   b=pool[pool[f'return_{h}'].notna()].copy();b['y']=b[f'return_{h}']-b.groupby('signal')[f'return_{h}'].transform('mean')
   for year in range(2023,2027):
    cutoff=pd.Timestamp(year,1,1);tr=b[b.signal.lt(cutoff)&b[f'exit_{h}'].lt(cutoff)];te=b[b.signal.dt.year.eq(year)].copy()
    if len(tr)<500 or tr.signal.nunique()<40 or te.empty:continue
    w=1/tr.groupby('signal').signal.transform('size');w=w/w.mean()
    for group,cols in groups.items():
     for kind in ['linear','interaction']:
      mod=model(kind)
      with threadpool_limits(limits=1):
       mod.fit(tr[cols],tr.y,**({'sample_weight':w} if kind=='interaction' else {'ridge__sample_weight':w}))
       z=te[['signal','code','key','industry','y']].copy();z['prediction']=mod.predict(te[cols])
      z['scope']=scope;z['horizon']=h;z['group']=group;z['model']=kind;predictions.append(z)
    folds.append(dict(scope=scope,horizon=h,year=year,train_dates=tr.signal.nunique(),test_dates=te.signal.nunique(),last_train_exit=str(tr[f'exit_{h}'].max().date()),train_rows=len(tr),test_rows=len(te)))
 pred=pd.concat(predictions,ignore_index=True);pred.to_parquet(OUT/'predictions.parquet',index=False)
 diagnostics=[]
 for key,g in pred.groupby(['scope','horizon','group','model','signal']):
  if len(g)<5:continue
  rank=g.sort_values(['prediction','key']);n=int(np.ceil(len(g)/5));diagnostics.append(dict(zip(['scope','horizon','group','model','signal'],key))|dict(IC=g.prediction.corr(g.y,method='spearman') if g.prediction.nunique()>1 else np.nan,mse=((g.prediction-g.y)**2).mean(),null_mse=(g.y**2).mean(),spread=rank.tail(n).y.mean()-rank.head(n).y.mean()))
 d=pd.DataFrame(diagnostics);d.to_csv(OUT/'date_diagnostics.csv',index=False)
 summary=[]
 for key,g in d.groupby(['scope','horizon','group','model']):
  lo,hi=block_interval(g,'IC');summary.append(dict(zip(['scope','horizon','group','model'],key))|dict(dates=len(g),IC=g.IC.mean(),low=lo,high=hi,relative_R2=1-g.mse.mean()/g.null_mse.mean(),spread=g.spread.mean()))
 s=pd.DataFrame(summary);s.to_csv(OUT/'summary.csv',index=False)
 # Paired per-date model gains, not comparison of differently supported summary rows.
 paired=[]
 for (scope,h,kind),g in d.groupby(['scope','horizon','model']):
  pivot=g.pivot(index='signal',columns='group',values='IC')
  for target,base in [('price_state_A','price_state'),('full_internal','price_state_A')]:
   if target not in pivot:continue
   z=(pivot[target]-pivot[base]).dropna().rename('gain').reset_index();lo,hi=block_interval(z,'gain')
   paired.append(dict(scope=scope,horizon=h,model=kind,addition=target,dates=len(z),IC_gain=z.gain.mean(),low=lo,high=hi))
 gains=pd.DataFrame(paired);gains.to_csv(OUT/'paired_information_gains.csv',index=False)
 # State boundaries fixed from pre-test broad history, never selected for forward returns.
 state_source=common[['signal','breadth20']].drop_duplicates('signal')
 edges=state_source.loc[state_source.signal.lt('2023-01-01'),'breadth20'].quantile([1/3,2/3]).to_numpy()
 state_source['state']=pd.cut(state_source.breadth20,[-np.inf,*edges,np.inf],labels=['低广度','中广度','高广度'])
 dd=d.merge(state_source[['signal','state']],on='signal',validate='many_to_one')
 dd.groupby(['scope','horizon','group','model','state'],observed=True).agg(dates=('signal','size'),IC=('IC','mean'),spread=('spread','mean'),mse=('mse','mean')).to_csv(OUT/'breadth_state_diagnostics.csv')
 (OUT/'breadth_state_edges.json').write_text(json.dumps(dict(training_before='2023-01-01',tertiles=edges.tolist(),not_optimized_thresholds=True)))
 d.assign(year=d.signal.dt.year).groupby(['scope','horizon','group','model','year']).agg(dates=('signal','size'),IC=('IC','mean'),mse=('mse','mean'),null_mse=('null_mse','mean'),spread=('spread','mean')).to_csv(OUT/'yearly.csv')
 pd.DataFrame(folds).to_csv(OUT/'folds.csv',index=False);cov=pd.DataFrame(coverage);cov.to_csv(OUT/'coverage.csv',index=False)
 audit=dict(catalog_ETF=1283,source_ETF=p.code.nunique(),source_indexes=p.key.nunique(),mapped_rows=len(q),A_missing_rows=int(q[AF].isna().any(axis=1).sum()),broad_common_rows=len(common),internal_missing_from_common=len(common)-len(narrow),label_end=str(p.exit_4.max().date()),no_new_OOS=True,all_OLS_checks_passed=True)
 (OUT/'checks.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
 plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
 fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
 z=d[(d.scope=='weak_internal')&(d.horizon==4)&(d.model=='interaction')].copy();z['year']=z.signal.dt.year
 for group,label in [('price_state','价格与市场状态'),('price_state_A','再加入A及暴露'),('full_internal','再加入内部参与面')]:
  t=z[z.group.eq(group)].groupby('year').IC.mean();axes[0].plot(t.index,t.values,marker='o',label=label)
 axes[0].set_title('弱市共同样本｜四周排名相关性');axes[0].set_ylabel('平均IC');axes[0].axhline(0,color='gray',lw=.7);axes[0].legend(fontsize=8)
 z=gains[gains.model.eq('interaction')].reset_index(drop=True)
 axes[1].errorbar(range(len(z)),z.IC_gain,yerr=[z.IC_gain-z.low,z.high-z.IC_gain],fmt='o',capsize=3)
 axes[1].set_xticks(range(len(z)),[('广池' if r.scope=='broad_A' else '弱市')+'\n'+str(r.horizon)+'周\n'+('内部' if r.addition=='full_internal' else 'A组') for r in z.itertuples()],fontsize=8)
 axes[1].set_title('同周加入信息组的IC增量及区间');axes[1].axhline(0,color='gray',lw=.7)
 fig.suptitle('结构化模型的历史向前诊断：非账户收益、非因果证据');fig.savefig(OUT/'structured.png',dpi=160);plt.close(fig)
 report=['# 结构化市场模型：A与内部参与面','',
 '## 本轮发现','',
 '广池候选180只ETF/138指数/25行业，弱市内部层157只/124指数/25行业。2023—2026同周配对中，交互模型加入A组的四周IC增量约0.0013，区间跨零；弱市内部层在价格/A基础上加入参与面，四周IC从0.034升至0.062，增量0.0284，区间[-0.0015,0.0638]，尚未确认。该增量2023为负、2024—2026为正；所有版本四周相对误差改善仍为负。排序略改善并不意味着收益幅度预测准确，更不是实盘盈利。','',
 '当前证据更支持进一步研究“价格表现之外的行业内部结构”，而不支持单纯把A输入更复杂函数就会有效。内部层仅覆盖既有弱市资料，不能解释全市场状态；下一步优先补全其在强市/中性市的历史，再画条件关系，避免缺失模式替代市场状态。','',
 '## 研究结构','',
 '在市场状态—行业价格行为—内部参与面的结构中增加信息，不追加旧换仓规则。模型输出ETF后续1/4周相对同池均值的收益；它不是现金收益或金融回归Alpha。比较线性岭回归与固定容量浅树交互模型，同池分别移除A组、内部组，再比较预测能力。','',
 '## 信息层','',
 '价格/状态：5/20/60日涨幅、20日波动、成交活跃度、相对20日涨幅；沪深300趋势、广池上涨比例、涨幅离散度、波动中位数、活跃度均值。A组：原口径A5、A20、前20日A及市场/风格代理斜率。内部组：weighted_level=B(过去20日)-B(此前20日)，即强势占比的跨窗口改善；weighted_net=过去5日在固定t-20参考价上方新增权重减失守权重；weighted_retention=原强势且仍强势权重/原强势权重，分母零时未知。三者使用同一冻结成分与指数权重，沿用原成分研究定义，不是资金流。','',
 'A并非与价格数学独立的新信息：A20由价格与两项回归暴露构成。加入A组的作用可能来自暴露、非线性变换或更长历史，不能把整个增量全归为“纯残差动量”。β来自当日及以前252/60交易日窗口有截距OLS斜率均值（至少200/50有效日），A不扣截距。原价格重新按全市场交易日对齐，缺失不前填；滚动协方差解与实际OLS逐ETF双窗口复算检查。','',
 '## 同池能力对照','',s.to_markdown(index=False),'',
 '## 每周配对的信息增量','',gains.to_markdown(index=False),'',
 'IC_gain为同周加入该信息组后的排名相关性变化；半年整块2000次区间，未做全部历史试验校正。预测误差relative_R2负值表示不及相对收益零预测。分组spread是毛收益排序诊断，不是可执行多空净策略。必须看逐年稳定性，不能按一格选模型。','',
 '## 覆盖','',cov.to_markdown(index=False),'','```json',json.dumps(audit,ensure_ascii=False,indent=2),'```','',
 '广池A层使用所有可映射相关行业ETF，不以成分数据完整筛选；内部层受历史成分精确匹配和既有弱市特征源限制，只能在弱市研究，不是跨所有市场状态的比较。每层分别在共同池重训基准，避免将缩池收益当成信息增量。内部数据仅弱市可见的缺失有选择性，不能用缺失指示器训练并外推全市场。','',
 '## 时点和解释边界','',
 '2023—2026逐年用此前标签已结束的数据训练，不随机拆分；至少500行和40周，所有模型本层同样本。原A源更早预热不足不缩窗口。当前仍是反复研究过的旧历史；静态行业/指数映射、历史存续覆盖不全、短周过滤及旧成分快照滞后假设继续限制结论。内部指数权重并非ETF真实持仓或原始公告时点档案。','',
 '本轮是信息层消融，不是结构因果识别；树能表达交互不等于已经识别出稳定经济机制。尚未产出条件效应曲面，后续需在完整内部参与面与市场状态交叉覆盖后再解释。尚未做连续现金组合，年化/夏普/Alpha/Beta/回撤/换手及四档账户回测不适用。无实盘或看板修改。','',
 '![同池信息增量](structured.png)','',
 '另按2023年前广池广度的三分位固定划分连续市场状态作描述，不按收益调阈值；内部层只有弱市，不具备完整强市交叉支持。这些状态分组的点估计不视为条件因果或交易规则。','',
 '[逐年](yearly.csv) · [OLS核对](OLS_reconstruction_checks.csv) · [时点隔离](folds.csv) · [配对增量](paired_information_gains.csv) · [市场状态诊断](breadth_state_diagnostics.csv)']
 (OUT/'A与内部参与面的结构化模型研究.md').write_text('\n'.join(report),encoding='utf-8');print(s.to_string(index=False));print(gains.to_string(index=False));print(cov.to_string(index=False))

if __name__=='__main__':main()
