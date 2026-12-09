"""Capacity ladder: linear, additive spline, interacting boosted trees. No trading change."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler,SplineTransformer
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from research_weak_theme_continuation import block_interval
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/research_nonlinear_market_model_results'
LOCAL=['past5','past20','past60','vol20','activity','relative20']
MARKET=['market_past20','breadth20','dispersion20','market_vol_proxy','mean_activity']


def main():
 OUT.mkdir(exist_ok=True)
 protocol=dict(goal='Upgrade model capacity to nonlinear state-dependent relative-return explanations, not add trading gates',
  target='ETF next1/4week return minus same-week same-pool mean; not original A and not regression alpha',
  training='expanding prior years with all exits strictly before test Jan1; test2020-2026; equal total weight per signal date',
  models=dict(linear='standardized Ridge alpha1',additive='per-variable cubic spline 4 knots, Ridge alpha1',interaction='HistGradientBoosting max_leaf_nodes7 min_samples_leaf100 max_iter100 learning_rate0.05 l2=10 early_stoppingFalse'),
  parameters='capacity controls fixed before run, not market-theoretical constants or searched winners',
  no_live_change=True,no_new_OOS=True,not_cash_backtest=True)
 (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 p=pd.read_parquet(ROOT/'research/results/research_weak_market_winners_results/broad_signal_panel.parquet')
 mapping=pd.read_csv(ROOT/'research/results/research_weak_industry_participation_results/ETF_theme_mapping.csv')
 mapping=mapping[mapping.industry.notna()&~mapping.key.str.contains('AH',case=False)]
 # Market coordinates use the broad historical available index pool, not only mapped industries.
 market=p.groupby('signal').agg(breadth20=('past20',lambda x:x.gt(0).sum()/x.notna().sum()),dispersion20=('past20','std'),market_vol_proxy=('vol20','median'),mean_activity=('activity','mean'))
 q=p.merge(mapping[['key','industry']],on='key',validate='many_to_one').join(market,on='signal')
 q['relative20']=q.past20-q.groupby('signal').past20.transform('mean')
 XCOL=LOCAL+MARKET
 coverage=q.groupby('signal').agg(indexes=('key','nunique'),ETFs=('code','nunique'),industries=('industry','nunique'))
 coverage.to_csv(OUT/'period_coverage.csv')
 known=np.isfinite(q[XCOL]).all(axis=1)
 audit=dict(catalog_ETF=1283,source_ETF=p.code.nunique(),source_indexes=p.key.nunique(),mapped_ETF=q.code.nunique(),mapped_indexes=q.key.nunique(),mapped_industries=q.industry.nunique(),mapped_rows=len(q),missing_feature_rows=int((~known).sum()),missing_future1=int(q.return_1.isna().sum()),missing_future4=int(q.return_4.isna().sum()))
 q=q[known].copy();allpred=[];folds=[]
 for h in [1,4]:
  a=q[q[f'return_{h}'].notna()].copy();a['y']=a[f'return_{h}']-a.groupby('signal')[f'return_{h}'].transform('mean')
  # Missing forward outcomes do not choose leaders or predictors; this is observable-label diagnostics.
  for year in range(2020,2027):
   cut=pd.Timestamp(year,1,1);train=a[(a.signal<cut)&a[f'exit_{h}'].lt(cut)];test=a[a.signal.dt.year.eq(year)]
   if len(train)<500 or train.signal.nunique()<100 or test.empty:continue
   w=1/train.groupby('signal').signal.transform('size');w=w/w.mean()
   models=dict(linear=make_pipeline(StandardScaler(),Ridge(alpha=1)),additive=make_pipeline(SplineTransformer(n_knots=4,degree=3,include_bias=False),Ridge(alpha=1)),interaction=HistGradientBoostingRegressor(max_leaf_nodes=7,min_samples_leaf=100,max_iter=100,learning_rate=.05,l2_regularization=10,early_stopping=False,random_state=1121))
   with threadpool_limits(limits=1):
    for name,model in models.items():
     kw={'sample_weight':w} if name=='interaction' else {'ridge__sample_weight':w}
     model.fit(train[XCOL],train.y,**kw)
     z=test[['signal','code','key','industry','y']].copy();z['prediction']=model.predict(test[XCOL]);z['model']=name;z['horizon']=h;allpred.append(z)
   folds.append(dict(horizon=h,year=year,training_dates=train.signal.nunique(),training_rows=len(train),training_last_exit=str(train[f'exit_{h}'].max().date()),test_dates=test.signal.nunique(),test_rows=len(test),test_ETF=test.code.nunique(),test_indexes=test.key.nunique()))
 pred=pd.concat(allpred,ignore_index=True);pred.to_parquet(OUT/'historical_forward_predictions.parquet',index=False)
 dates=[]
 for (h,name,date),g in pred.groupby(['horizon','model','signal']):
  if len(g)<5:continue
  mse=((g.prediction-g.y)**2).mean();null=(g.y**2).mean()
  ic=g.prediction.corr(g.y,method='spearman') if g.prediction.nunique()>1 else np.nan
  # Descriptive equal-count quintiles, no portfolio, dates with ties ordered by key.
  ordered=g.sort_values(['prediction','key']);n=max(1,int(np.ceil(len(g)/5)))
  dates.append(dict(horizon=h,model=name,signal=date,mse=mse,null_mse=null,IC=ic,spread=ordered.tail(n).y.mean()-ordered.head(n).y.mean(),indexes=len(g)))
 d=pd.DataFrame(dates);d.to_csv(OUT/'date_diagnostics.csv',index=False);summary=[]
 for (h,name),g in d.groupby(['horizon','model']):
  lo,hi=block_interval(g,'IC');summary.append(dict(horizon=h,model=name,dates=len(g),relative_R2=1-g.mse.mean()/g.null_mse.mean(),IC=g.IC.mean(),IC_low=lo,IC_high=hi,quintile_spread=g.spread.mean()))
 s=pd.DataFrame(summary);s.to_csv(OUT/'summary.csv',index=False)
 d.assign(year=d.signal.dt.year).groupby(['horizon','model','year']).agg(dates=('signal','size'),mse=('mse','mean'),null_mse=('null_mse','mean'),IC=('IC','mean'),spread=('spread','mean')).to_csv(OUT/'yearly.csv')
 pd.DataFrame(folds).to_csv(OUT/'folds.csv',index=False)
 audit.update(actual_ETF=pred.code.nunique(),actual_indexes=pred.key.nunique(),actual_industries=pred.industry.nunique(),first_test_signal=str(pred.signal.min().date()),last_test_signal=str(pred.signal.max().date()),source_label_end=str(q.exit_4.max().date()),date_count=pred.signal.nunique(),no_new_OOS=True)
 (OUT/'coverage.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
 report=['# 市场模型升级：非线性、状态与交互','',
 '本轮不再给旧换仓框架增加筛选规则，改为建立模型能力阶梯。目标是解释同一特征在不同市场状态下是否有不同作用。','',
        '## 首轮发现','',
        '实际202只ETF、138指数、25行业；2020—2026年318个一周标签观察周，四周308周。四周线性IC约-0.006、加性非线性约+0.010、交互模型约+0.028，区间都跨零；加性模型相对误差改善约0.70%，交互模型约-0.02%。一周三种模型误差改善均为负。复杂度确实能改变学到的关系，但尚未证明稳定优势；不能根据这一轮决定树模型优于原A。','',
        '这是广池价格/成交活跃度和市场状态的能力基线，没有纳入原A、成分参与面、持仓变化或可信资金流，不是完整机制模型。下一阶段应把经济机制分层后逐步加入：市场共同风险、行业趋势与轮动、成分股内部扩散，以及交易拥挤与流动性。先解决观测信息和结构，再评估更多模型容量。','',
 '## 模型结构','',
 '目标 y(i,t,h)=r(i,t,h)-同一期同池ETF的平均后续收益。它刻画相对强弱，不是原A，也不是金融回归中的Alpha。市场坐标只使用信号时点信息：沪深300过去20日涨跌、ETF上涨广度、ETF涨幅离散度、ETF波动中位数和成交活跃度均值。局部特征包括5/20/60日涨幅、20日波动、活跃度以及相对同池20日涨幅。活跃度继承原面板定义，不称真实资金净流入。','',
 '线性层：y=b+Σβj xj；加性非线性层：y=b+Σfj(xj)；交互层：y=F(局部特征,市场坐标)。第二层可表达涨幅过高后反转等弯曲关系，第三层进一步允许动量效果随广度、市场趋势和分化变化。这里的市场状态是连续坐标，没有先规定70%等交易阈值。','',
 '采用线性岭回归、单变量样条加性模型和浅层梯度提升树三种机器学习模型。配置事前固定，仅用于比较复杂度，不宣称这些容量参数由市场理论推导，也不开展寻优。不同模型在同一期同池同标签评价。','',
 '## 时间验证','',
 '2020—2026逐年训练，训练集只包含测试年开始以前且后续持有期已经结束的观察；四周窗口跨年会被隔离。每周训练总权重相同，避免ETF产品扩容后支配训练。不随机拆散ETF记录；这仍是反复研究过的历史向前检验，不能声称真正新样本外。','',
 '## 首轮结果','',s.to_markdown(index=False),'',
 'relative_R2是以同日相对收益零预测为基准、每周等权的误差改善，负数表示复杂模型还不如该基准；IC为同期预测与实际相对收益排名相关。quintile_spread为按预测排序的最高/最低五分组后续收益差，不是扣费组合收益，不含卖空可行性。半年块区间不等于因果证据，也未校正全部历史试验。','',
 '## 解释能力的边界与下一阶段','',
 '更多非线性拟合不自动等于理解机制。若交互模型通过稳定性检验，再画“同一动量在不同广度/趋势下的条件作用”，用年度留出及删除单坐标重训验证依赖；要区分模型怎样预测、经济上为什么发生、以及能否净赚钱三件事。不会凭一轮胜出直接改实盘。本轮没有将相关性称为主力行为或因果资金流。','',
 '## 覆盖','', '```json',json.dumps(audit,ensure_ascii=False,indent=2),'```','',
 '背景目录1283产品，源600历史ETF/405指数；仅可明确映射A股行业的相关产品进入目标研究，AH排除。代表按事前流动性选择、同指数去重，继承静态名称映射、退市不全及短周过滤限制；成分保持率暂不作为强制字段，避免缩成分受限小池。逐期池规模、各年训练与测试规模另存，缺特征行及缺标签数量分别报告；只在标签可观察支持上作诊断，不把缺失当零。当前没有为此下载重复数据，未包含最新尚未成熟的收益标签。','',
 '本轮不是现金账户回测，年化/夏普/Alpha/Beta/最大回撤/换手及2010、近五/三/一年四档账户绩效不适用；后续形成可执行组合再按统一费用与国债利率口径计算。','',
 '[逐年结果](yearly.csv) · [训练隔离审计](folds.csv) · [逐期池规模](period_coverage.csv) · [配置](protocol.json)']
 (OUT/'市场非线性模型首轮研究.md').write_text('\n'.join(report),encoding='utf-8')
 print(s.to_string(index=False));print(json.dumps(audit,ensure_ascii=False))

if __name__=='__main__':main()
