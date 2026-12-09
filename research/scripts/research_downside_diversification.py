"""Downside diversification health: an independent candidate, never a fitted cash gate."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer
from sklearn.linear_model import Ridge
from research_weak_theme_continuation import block_interval
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_downside_diversification_results'


def health(r):
 loss=np.minimum(r,0);den=np.mean(loss**2)
 return 1-np.mean(loss.mean(axis=1)**2)/den if den>1e-16 else np.nan


def main():
 OUT.mkdir(exist_ok=True)
 protocol=dict(candidate='Downside diversification health H=1-E_d[(mean_i min(r_id,0))^2]/E_d[mean_i min(r_id,0)^2]',
  meaning='0 identical downside losses, near1 downside loss scattered; lower means less diversification benefit; invariant to common scale; not a forecast of mean return',
  universe='all mapped A-share industry index groups from broad historical representatives; group same-industry mean first, then industries equal',
  window='20 trading-day main,60 sensitivity; all20/60 quotes complete; >=10 industries; current known liquid representative unchanged retrospectively inside lookback',
  orthogonalization='yearly prior-history spline B20 -> H residual, >=80 dates; learned without future outcomes; not proof independence',
  thresholds='no cash threshold optimized or implemented; lower historical tertile diagnostic only',no_live_change=True,no_new_OOS=True,not_cash_backtest=True)
 (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 p=pd.read_parquet(ROOT/'research/results/research_weak_market_winners_results/broad_signal_panel.parquet')
 m=pd.read_csv(ROOT/'research/results/research_weak_industry_participation_results/ETF_theme_mapping.csv');m=m[m.industry.notna()&~m.key.str.contains('AH',case=False)]
 q=p.merge(m[['key','industry']],on='key',validate='many_to_one')
 cal=pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet').trade_date)).sort_values()
 prices={}
 for code in q.code.unique():
  path=ROOT/f'data/etf_full_history_2010/daily/{code}.parquet'
  if path.exists():prices[code]=pd.read_parquet(path,columns=['date','adj_close']).set_index('date').adj_close.reindex(cal)
 px=pd.DataFrame(prices,index=cal);r=px.pct_change(fill_method=None);rows=[];audit=[];used=set();keys=set()
 for signal,g in q.groupby('signal'):
  i=cal.get_loc(signal)
  for window in [20,60]:
   g=g[g.code.isin(px.columns)].copy();sample=r.iloc[max(0,i-window+1):i+1].reindex(columns=g.code)
   valid=sample.notna().all(axis=0).to_numpy() if len(sample)==window else np.zeros(len(g),bool)
   eligible=g.loc[valid];ac=dict(signal=signal,window=window,candidates=len(g),complete_quotes=len(eligible),industries=eligible.industry.nunique());audit.append(ac)
   if eligible.industry.nunique()<10:continue
   v=sample.loc[:,eligible.code].copy();v.columns=eligible.industry.to_numpy();v=v.T.groupby(level=0).mean().T
   # Industry B20 comes from known individual 20day returns on this same eligible universe.
   b=eligible.groupby('industry').past20.mean().gt(0).mean()
   rows.append(dict(signal=signal,window=window,H=health(v.to_numpy()),B=b,market_past20=g.market_past20.iloc[0],weak=bool(g.weak.iloc[0]),industries=v.shape[1],index_groups=len(eligible)))
   used.update(eligible.code);keys.update(eligible.key)
 f=pd.DataFrame(rows);pd.DataFrame(audit).to_csv(OUT/'period_coverage.csv',index=False)
 np.testing.assert_allclose(health(np.tile(np.array([-.01,.02,-.02])[:,None],(1,12))),0,atol=1e-12)
 test=np.array([[-.01,.02],[-.03,-.02],[.01,-.01]]);np.testing.assert_allclose(health(test),health(test*5))
 f['H_residual']=np.nan;training=[]
 for w,g in f.groupby('window'):
  for year in range(2020,2027):
   tr=g[g.signal.lt(pd.Timestamp(year,1,1))].dropna(subset=['B','H']);te=g[g.signal.dt.year.eq(year)]
   if len(tr)<80 or te.empty:continue
   mod=make_pipeline(SplineTransformer(n_knots=4,degree=3,include_bias=False),Ridge(alpha=1));mod.fit(tr[['B']],tr.H)
   f.loc[te.index,'H_residual']=te.H-mod.predict(te[['B']]);training.append(dict(window=w,year=year,train_dates=len(tr),last_train_signal=str(tr.signal.max().date())))
 f.to_csv(OUT/'indicators.csv',index=False);pd.DataFrame(training).to_csv(OUT/'training.csv',index=False)
 correlations=[]
 for (w,weak),g in f.groupby(['window','weak']):
  for col in ['H','H_residual']:
   a=g.dropna(subset=[col]);correlations.append(dict(window=w,weak=weak,indicator=col,dates=len(a),pearson=a[col].corr(a.B),spearman=a[col].corr(a.B,method='spearman')))
 c=pd.DataFrame(correlations);c.to_csv(OUT/'breadth_correlations.csv',index=False)
 # Evaluate the already-frozen absolute-return model picks, not new future-selected opportunities.
 d=pd.read_csv(ROOT/'research/results/research_allstate_internal_model_results/date_results.csv',parse_dates=['signal'])
 d=d[d.group.eq('full_internal')&d.target.eq('absolute')].merge(f,on='signal',suffixes=('','_indicator'))
 diagnostics=[];bounds=[]
 for (window,h),a in d.groupby(['window','horizon']):
  for indicator in ['H','H_residual']:
   for year in range(2023,2027):
    train=f[f.window.eq(window)&f.signal.lt(pd.Timestamp(year,1,1))][indicator].dropna()
    if len(train)<80:continue
    edges=np.unique(train.quantile([1/3,2/3]).to_numpy());te=a[a.signal.dt.year.eq(year)].dropna(subset=[indicator]).copy()
    te['bin']=np.searchsorted(edges,te[indicator],side='left');te['indicator']=indicator;bounds.append(dict(window=int(window),year=year,indicator=indicator,edges=edges.tolist()))
    diagnostics.append(te)
 dd=pd.concat(diagnostics,ignore_index=True);dd.to_csv(OUT/'same_model_date_diagnostics.csv',index=False);summary=[]
 for (w,h,col,weak,b),a in dd.groupby(['window','horizon','indicator','weak','bin']):
  lo,hi=block_interval(a,'selected');summary.append(dict(window=w,horizon=h,indicator=col,weak=weak,bin=b,dates=len(a),gross=a.selected.mean(),low=lo,high=hi,positive_fraction=a.selected.gt(0).mean(),baseline=a.baseline.mean()))
 s=pd.DataFrame(summary);s.to_csv(OUT/'conditional_summary.csv',index=False)
 dd.assign(year=dd.signal.dt.year).groupby(['window','horizon','indicator','weak','bin','year']).agg(dates=('signal','size'),gross=('selected','mean')).to_csv(OUT/'yearly.csv')
 (OUT/'bin_boundaries.json').write_text(json.dumps(bounds,ensure_ascii=False,indent=2))
 cov=dict(catalog_ETF=1283,source_ETF=p.code.nunique(),source_indexes=p.key.nunique(),actual_ETF=len(used),indexes=len(keys),industries=int(f.industries.max()),dates=f.signal.nunique(),first=str(f.signal.min().date()),last=str(f.signal.max().date()),model_label_end='2026-11-13',no_live_change=True,no_new_OOS=True)
 (OUT/'coverage.json').write_text(json.dumps(cov,ensure_ascii=False,indent=2),encoding='utf-8')
 report=['# 弱市独立风险坐标：下行分散健康度','',
 '## 本轮结论','',
 '不采用低H空仓。20日H在弱市与同池行业广度Pearson相关约0.384、Spearman约0.470，不能称独立；历史残差化后约-0.047/-0.075，但不代表增加可预测信息，也不保证对原S001广度独立。模型弱市四周所选组在低/中/高H历史分组平均毛收益约+3.913%/-0.455%/-2.782%，低H反而可能处在随后反弹阶段。残差H分组非单调且样本不相同，不能据此反向寻优交易规则。','',
 '该指标只描述风险同步性、不度量亏损幅度；同时下跌的历史环境和下一期回报不是同一个问题。要寻找空仓坐标，应另检验机会收益相对下行风险及预测不确定性，而不是把高风险直接换算为不值得投资。此处没有完成对原实盘B的独立性检验，只有同池广度对照。','',
 '## 定义','',
 '行业日收益先由同指数去重ETF组成行业内均值，然后行业等权。令l(i,d)=min(r(i,d),0)，H=1-[平均d(平均i l)^2]/[平均d平均i(l²)]。所有行业下跌幅度完全一致时H=0；下跌集中于少数行业时H更高。它衡量下行损失分散性，不是预期收益。没有损失分母为0时未知。全体收益共同放大不改变H，所以它不能独自衡量亏损严重程度。','',
 '它与涨跌广度在定义上不同，但经济上可能相关，不能凭公式就宣称独立。B为同一候选池的行业20日上涨比例，不是原实盘B的完全重现。另用之前年度H对B的样条拟合残差H_residual作对照；这只去除历史可估计关系，不保证未来独立。不得把机械残差化当作新经济信息。','',
 '20交易日主窗口，60日敏感性；至少10行业。当前信号已选定的事前流动性ETF代表回看其真实历史日收益，20/60日必须完整，停牌缺失不填充。窗口和样条容量为先验研究设置，不是市场理论推导出的最优参数。','',
 '## 与广度相关性','',c.to_markdown(index=False),'',
 '## 冻结行业模型在不同健康度下的表现','',s.to_markdown(index=False),'',
 '不重新选未来赢家，沿用上一轮全状态绝对收益模型的前20%所选组。每测试年用此前历史指标三分位划分低/中/高；不是空仓门槛，不按未来收益挑边界。弱市按CSI300过去20日收益负值定义。分组gross是后续独立事件均值，非账户收益；四周标签重叠、半年块区间不校正多次尝试，少数半年块时区间未知。','',
 '## 覆盖及边界','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','',
 '覆盖全部可映射相关A股行业ETF，背景600产品/405指数，避免只用原5持仓。依赖静态行业/指数名称映射与原代表资料，退市覆盖不全、短周过滤等限制继承；扩旧数据不等于新增样本外。本轮为统一比较沿用成熟标签至11月13日，并非最新11月24日行情。绝对亏损与低H不必同向，风险升高也可能对应后续反弹，未据此空仓或修改S001。','',
 '无资金账本，手续费/整手/收益年化/夏普/Alpha/Beta/回撤修复/换手及四档账户回测不适用。正式空仓规则需收益分布及切换成本和错失反弹共同验证。','',
 '[逐年](yearly.csv) · [逐期池规模](period_coverage.csv) · [全部指标](indicators.csv) · [训练隔离](training.csv)']
 (OUT/'下行分散健康度与广度独立性研究.md').write_text('\n'.join(report),encoding='utf-8')
 print(c.to_string(index=False));print(s[(s.window==20)&(s.horizon==4)&s.weak].to_string(index=False));print(cov)

if __name__=='__main__':main()
