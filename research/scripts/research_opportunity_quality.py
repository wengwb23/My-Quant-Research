"""Nested historical-forward opportunity quality; no future-label selection or live gate."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from research_structured_market_model import model,AF,INTERNAL
from research_nonlinear_market_model import LOCAL,MARKET
from research_weak_theme_continuation import block_interval
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_opportunity_quality_results'


def main():
 OUT.mkdir(exist_ok=True)
 protocol=dict(no_live_change=True,no_new_OOS=True,not_cash_backtest=True,selection='all eligible current rows including missing future labels; no substitution; fixed prior annual absolute-return model',
  calibration='previous YEARs historical-forward chosen-basket errors, labels matured before Jan1; min40 dates; no in-sample residuals',
  Q='(predicted mean + past forward error mean - roundtrip cost proxy - government cash return proxy)/downside RMS of past forward errors',
  L='predicted mean + past forward error10percent quantile - costs - cash proxy, exploratory predictive lower tail, not confidence bound',
  friction='fixed .005 proxy for2000CNY sleeve min5each leg, not full account; threshold zero economic estimated break-even not optimized',
  independence='no breadth residualization; test correlation with available broad ETF B proxy, not yet original S001 exact B',
  risk='weekly overlapping horizon, few years and reused old data; minimum40 is computational support rule not independent sample claim')
 (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 q=pd.read_parquet(ROOT/'research/results/research_allstate_internal_model_results/model_panel.parquet');cols=LOCAL+MARKET+AF+INTERNAL
 rows=[];forecasts=[]
 for h in [1,4]:
  for year in range(2023,2027):
   cut=pd.Timestamp(year,1,1);tr=q[q.signal.lt(cut)&q[f'exit_{h}'].lt(cut)&q[f'return_{h}'].notna()];te=q[q.signal.dt.year.eq(year)].copy()
   if len(tr)<500 or tr.signal.nunique()<40:continue
   w=1/tr.groupby('signal').signal.transform('size');w=w/w.mean();mod=model('interaction')
   with threadpool_limits(limits=1):mod.fit(tr[cols],tr[f'return_{h}'],sample_weight=w);te['prediction']=mod.predict(te[cols])
   te['horizon']=h;forecasts.append(te[['signal','key','code','prediction','horizon']])
   for signal,g in te.groupby('signal'):
    if len(g)<5:continue
    a=g.sort_values(['prediction','key'],ascending=[False,True]).head(int(np.ceil(len(g)/5)))
    known=a[f'return_{h}'].notna().all();exits=a[f'exit_{h}'].dropna().unique()
    rows.append(dict(signal=signal,horizon=h,prediction=a.prediction.mean(),gross=a[f'return_{h}'].mean() if known else np.nan,exit=pd.Timestamp(exits[0]) if len(exits)==1 else pd.NaT,entry=a.entry.iloc[0],weak=bool(a.weak.iloc[0]),B=g.breadth20.iloc[0],codes=','.join(a.code),keys=';'.join(a.key),pool=len(g),chosen=len(a),missing_future=int(a[f'return_{h}'].isna().sum())))
 pd.concat(forecasts).to_parquet(OUT/'eligible_forecasts.parquet',index=False)
 d=pd.DataFrame(rows);d['error']=d.gross-d.prediction
 rates=pd.read_parquet(ROOT/'data/china_cgb_1y.parquet').sort_values('date')
 rate_series=rates.set_index('date').yield_pct
 d['rf_ann']=rate_series.reindex(pd.DatetimeIndex(d.signal)-pd.Timedelta(days=1),method='ffill').to_numpy()/100
 d['cash']=np.expm1(np.log1p(d.rf_ann)*(d.exit-d.entry).dt.days/365.25)
 d['Q']=np.nan;d['L']=np.nan;cal=[]
 for h,g in d.groupby('horizon'):
  for year in range(2024,2027):
   cut=pd.Timestamp(year,1,1);tr=g[g.signal.lt(cut)&g.exit.lt(cut)].dropna(subset=['error']);te=g[g.signal.dt.year.eq(year)]
   if len(tr)<40:continue
   bias=tr.error.mean();down=np.sqrt(np.minimum(tr.error,0).pow(2).mean());tail=tr.error.quantile(.1)
   if down<1e-10:continue
   d.loc[te.index,'Q']=(te.prediction+bias-.005-te.cash)/down
   d.loc[te.index,'L']=te.prediction+tail-.005-te.cash
   cal.append(dict(horizon=h,year=year,dates=len(tr),last_calibration_exit=str(tr.exit.max().date()),bias=bias,downside_RMS=down,error_q10=tail))
 d.to_csv(OUT/'quality_dates.csv',index=False);pd.DataFrame(cal).to_csv(OUT/'calibration.csv',index=False)
 corr=[];summary=[];randoms=[]
 for (h,weak),g in d.dropna(subset=['Q','gross','cash']).groupby(['horizon','weak']):
  for col in ['prediction','Q','L']:
   corr.append(dict(horizon=h,weak=weak,indicator=col,dates=len(g),pearson=g[col].corr(g.B),spearman=g[col].corr(g.B,method='spearman')))
  for col in ['Q','L']:
   for positive,a in g.groupby(g[col].gt(0)):
    a=a.copy();a['net_excess_proxy']=a.gross-.005-a.cash
    lo,hi=block_interval(a,'net_excess_proxy');summary.append(dict(horizon=h,weak=weak,indicator=col,positive=bool(positive),dates=len(a),gross=a.gross.mean(),net_excess_proxy=a.net_excess_proxy.mean(),low=lo,high=hi,hit=a.gross.gt(0).mean()))
   # Cash-matched random timing, within calendar year & state; event diagnostics only.
   values=g.gross-.005-g.cash;mask=g[col].gt(0);actual=(values*mask).mean();rng=np.random.default_rng(1124);sim=[]
   for j in range(2000):
    m=mask.copy()
    for year,ids in g.groupby(g.signal.dt.year).groups.items():m.loc[ids]=rng.permutation(mask.loc[ids].to_numpy())
    sim.append((values*m).mean())
   randoms.append(dict(horizon=h,weak=weak,indicator=col,dates=len(g),keep_fraction=mask.mean(),proxy_advantage_vs_cash=actual,random_mean=np.mean(sim),random_low=np.quantile(sim,.025),random_high=np.quantile(sim,.975),permutation_upper_tail=(1+sum(x>=actual for x in sim))/2001))
 c=pd.DataFrame(corr);s=pd.DataFrame(summary);r=pd.DataFrame(randoms)
 c.to_csv(OUT/'breadth_correlations.csv',index=False);s.to_csv(OUT/'quality_groups.csv',index=False);r.to_csv(OUT/'cash_matched_permutation.csv',index=False)
 d.assign(year=d.signal.dt.year).groupby(['horizon','weak','year']).agg(dates=('signal','size'),quality_known=('Q','count'),Q_mean=('Q','mean'),gross=('gross','mean'),missing=('missing_future','sum')).to_csv(OUT/'yearly.csv')
 cov=dict(catalog_ETF=1283,feature_source_ETF=q.code.nunique(),feature_source_indexes=q.key.nunique(),industries=q.industry.nunique(),forecast_ETF=pd.concat(forecasts).code.nunique(),forecast_indexes=pd.concat(forecasts).key.nunique(),forecast_dates=d.signal.nunique(),quality_dates=d[d.Q.notna()].signal.nunique(),quality_first=str(d.loc[d.Q.notna(),'signal'].min().date()),quality_last=str(d.loc[d.Q.notna(),'signal'].max().date()),future_missing_selected=int(d.missing_future.sum()),no_live_change=True,no_new_OOS=True)
 (OUT/'coverage.json').write_text(json.dumps(cov,ensure_ascii=False,indent=2),encoding='utf-8')
 report=['# 机会质量：收益预期、误差与空仓候选','',
 '## 本轮结论','',
 '质量指标Q在弱市四周63次可评价观察与广池广度Pearson相关-0.141、Spearman-0.079，低于此前下行分散指标，但未核验原S001精确B及完整条件独立性。Q>0仅10次，所选毛收益均值+2.078%，Q<=0的53次仍+1.189%；按Q空仓可能错过正收益。相同年度/弱市持有比例的随机时点对照，单侧尾比例约0.221，未证实择时优势。不能以低相关或少交易升级实盘。','',
 '经验下尾L>0的弱市四周只有1次，实际所选毛收益约-15.971%。它不是置信保证，过去误差分布不稳定时会失效。应先研究预测校准与市场状态漂移，而非在当前结果上调空仓阈值。指标仅2024起有效，样本和周期均有限。','',
 '## 定义','',
 '只用先前年度的历史向前预测误差，先选当前模型预测前20%行业，再评价。所有当前合格ETF都预测，包括未来标签未知者，不能先删未来缺失者再选；所选标签未知整期诊断记未知，不替补。该修正与上一轮已成熟标签预测池有细微差异，不把收益差直接归因于新指标。','',
 '设预测组合均值为m，前序留出年份误差e=实际毛收益-m，b=mean(e)，s-=sqrt(mean(min(e,0)^2))。Q=(m+b-c-r现金)/s-，c=0.005是2000元份额买卖最低各5元的成本代理。Q>0只表示校准后的预期超过成本和现金，不是已经赚钱的保证。L=m+q10(e)-c-r现金，刻画经验下尾，不是置信下界或覆盖保证；10%是明确风险偏好敏感性，未按回测收益选。','',
 '现金基准采用信号前一日已可见的中国1年期国债收益率，按持有日历长度折算，只作机会成本代理，不保证可实现锁定收益；无法预先知道退出日或报价缺失时记未知。该指标为持有期比较诊断，不含实际利息、100份取整、组合剩余资金、动态佣金及持仓路径。','',
 '每测试年只用此前且标签已结束的留出误差，至少40周；四周重叠不能当40个独立样本。2023仅校准预热，质量指标最早2024开始，不能冒称十年独立检验。容量沿用固定模型，不寻优空仓阈值。','',
 '## 与广度关系','',c.to_markdown(index=False),'',
 'B是既有模型广池ETF20日上涨比例，尚非原S001精确行业B，不能宣称对原B独立。Q没有使用B做机械残差化，但底层预测模型包含市场广度，是否重复必须看实际关系及条件增量。','',
 '## 正负分组','',s.to_markdown(index=False),'',
 '## 同空仓比例随机对照','',r.to_markdown(index=False),'',
 '随机仅在同年同弱市状态打乱保留日期，保持事件持有比例；破坏了时间自相关，因此不是独立显著性证明。全年少数观察、不同四周事件重叠，不能将事件代理收益复利为策略。','',
 '## 覆盖','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','',
 '继承原161ETF/125指数/25行业精确成分共同支持、快照滞后、静态映射、退市存续不全及短周限制；更大源600ETF/405指数，不能把目录1283当成全部已用于本因子。截止沿用11月13日成熟标签，不是最新行情。缺失未知不填零；本次仅使用已有数据，不下载重复原始行情。','',
 '无连续现金回测，不给虚构的年化/夏普/Alpha/Beta/回撤/换手和四档账户收益，手续费代理不等于实际扣费账户。未修改原策略和看板。','',
 '[每期指标](quality_dates.csv) · [校准隔离](calibration.csv) · [逐年覆盖](yearly.csv)']
 (OUT/'机会质量与空仓候选研究.md').write_text('\n'.join(report),encoding='utf-8');print(c.to_string(index=False));print(s.to_string(index=False));print(r.to_string(index=False));print(cov)

if __name__=='__main__':main()
