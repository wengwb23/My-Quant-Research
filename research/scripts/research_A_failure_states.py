"""Describe failure mechanisms without changing live strategy or optimizing thresholds."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/research_A_failure_states_results'

def main():
 OUT.mkdir(exist_ok=True)
 src=ROOT/'research/results/research_etf_A_time_scales_results'
 d=pd.read_parquet(src/'input_prices.parquet')
 px=d.pivot(index='date',columns='ts_code',values='adj_close').sort_index()
 op=d.pivot(index='date',columns='ts_code',values='open').reindex_like(px)
 cl=d.pivot(index='date',columns='ts_code',values='close').reindex_like(px)
 ret=px.pct_change(fill_method=None)
 beta=pd.read_parquet(src/'beta_audit.parquet').set_index(['signal','code'])
 ranks=pd.read_parquet(src/'paired_scores.parquet')
 periods=pd.read_csv(ROOT/'research/results/research_etf_time_scales_results/periods.csv',parse_dates=['prior','end'])
 pools=pd.read_csv(ROOT/'research/results/review_etf_history_regimes_results/etf_year_returns.csv')
 rows=[];details=[]
 for q in ranks[(ranks.scale=='month')&ranks.score.eq('A_period')].itertuples():
  codes=sorted(pools[(pools.year==q.year)&pools.scope.eq('annual_pool' if q.scope=='annual_pool' else 'common_sectors')].code)
  p=periods[(periods.scope==q.scope)&periods.scale.eq('month')&periods.period.eq(q.period)].iloc[0]
  b=beta.loc[q.signal].loc[codes];r=px.loc[q.signal,codes]/px.loc[p.prior,codes]-1
  market=px.loc[q.signal,'510300.SH']/px.loc[p.prior,'510300.SH']-1
  style=px.loc[q.signal,'510500.SH']/px.loc[p.prior,'510500.SH']-1-market
  a=r-b.beta_m*market-b.beta_s*style
  future=px.loc[q.exit,codes]/px.loc[q.entry,codes]*cl.loc[q.entry,codes]/op.loc[q.entry,codes]-1
  vol=ret.loc[:q.signal,codes].tail(20).std()*np.sqrt(252)
  top=a.sort_values(ascending=False,kind='stable').head(5).index
  low=vol.sort_values(kind='stable').head(5).index
  nxt=future.sort_values(ascending=False,kind='stable').head(5).index
  prior_top=r.sort_values(ascending=False,kind='stable').head(5).index
  # Ex ante low volatility: trailing20 market volatility relative to strictly prior history.
  mv=ret['510300.SH'].rolling(20,min_periods=20).std()*np.sqrt(252)
  history=mv.loc[mv.index<q.signal].dropna()
  low_market_vol=bool(mv.loc[q.signal]<=history.median())
  value=float(future[top].mean());excess=value-float(future.mean())
  assert np.isclose(excess,q.top_excess)
  rec=dict(scope=q.scope,period=q.period,signal=q.signal,entry=q.entry,exit=q.exit,breadth=q.breadth,
   market_return=market,market_vol=float(mv.loc[q.signal]),low_market_vol=low_market_vol,
   A_return=value,pool_return=float(future.mean()),A_excess=excess,lowvol_return=float(future[low].mean()),
   future_up=int(future.gt(0).sum()),n=len(codes),best_return=float(future.max()),
   top5_oracle_return=float(future[nxt].mean()),leader_overlap=len(set(prior_top)&set(nxt))/5,
   A_fail=excess<0,capital_loss=value<0,
   relative_only=int(((a>0)&(r<=0)).loc[top].sum()),
   selected=','.join(top),winners=','.join(nxt))
  rows.append(rec)
  for code in codes:
   details.append(dict(scope=q.scope,period=q.period,code=code,category=pools[(pools.year==q.year)&pools.code.eq(code)].iloc[0].category,A=float(a[code]),past_return=float(r[code]),vol=float(vol[code]),future_return=float(future[code]),selected=code in top,next_top5=code in nxt))
 z=pd.DataFrame(rows);detail=pd.DataFrame(details);z.to_csv(OUT/'monthly_diagnostics.csv',index=False);detail.to_csv(OUT/'industry_details.csv',index=False)
 summaries=[]
 for scope,g in z.groupby('scope'):
  for label,s in [('all',g),('A_fail',g[g.A_fail]),('A_work',g[~g.A_fail]),('low_vol',g[g.low_market_vol]),('low_vol_A_fail',g[g.low_market_vol&g.A_fail]),('breadth_minority',g[g.breadth<=.5]),('breadth_majority',g[g.breadth>.5])]:
   summaries.append(dict(scope=scope,state=label,n=len(s),loss_rate=s.capital_loss.mean(),A_fail_rate=s.A_fail.mean(),months_any_up=s.future_up.gt(0).mean(),A_return=s.A_return.mean(),pool_return=s.pool_return.mean(),A_excess=s.A_excess.mean(),lowvol_return=s.lowvol_return.mean(),leader_overlap=s.leader_overlap.mean(),positive_A_negative_price=s.relative_only.mean(),best_return=s.best_return.mean(),oracle_top5=s.top5_oracle_return.mean()))
 summary=pd.DataFrame(summaries);summary.to_csv(OUT/'state_summary.csv',index=False)
 fail=z[(z.scope=='annual_pool')&z.A_fail];win=detail.merge(fail[['scope','period']],on=['scope','period']);win=win[win.next_top5]
 win.groupby('category').agg(top5_count=('code','size'),mean_return=('future_return','mean')).sort_values('top5_count',ascending=False).to_csv(OUT/'failure_winners.csv')
 lines=['# A失效时的市场结构','','2020—2026-11-17，沿用上一轮75个月度配对及年度固定行业池；并以共同10行业对照。主分析是同窗口A排序前五等权，不是含双窗口门槛和倾斜权重的正式账户策略。',
 '', '相对失效：下一月A前五收益低于同池均值；绝对亏损：A前五下一月收益<0。两者分别记录。未来涨幅前五仅用于解释事后机会，不能交易或作为可实现收益。下一月首日开盘至末日收盘，未扣费用。',
 '', '低波定义：信号日沪深300ETF过去20日日收益标准差，不高于该信号日之前全部有效20日波动率的历史中位数。这是事前可见的描述分组，不是优化出的交易阈值；低广度与低波不同。',
 '', '| 池 | 分组 | 月数 | A失效率 | 有行业上涨月份比例 | A前五均收益 | 同池均收益 | 低波前五均收益 | 领涨前五重合 |', '|---|---|---:|---:|---:|---:|---:|---:|---:|']
 for q in summary.itertuples():
  lines.append(f'| {q.scope} | {q.state} | {q.n} | {q.A_fail_rate:.1%} | {q.months_any_up:.1%} | {q.A_return:.2%} | {q.pool_return:.2%} | {q.lowvol_return:.2%} | {q.leader_overlap:.1%} |')
 lines+=['', '## 解释与后续约束','','按未来结果定义的失效组只能做事后诊断，不能凭组内差异声称已找到预警指标。获胜行业频次受年度池构成和行业持续性影响，不等于可预测资金流。低波、广度、领先行业延续三者分别测量风险幅度、上涨覆盖和排序稳定性。',
 '', 'A可能把“跌得比模型预期少”排在前列，正A不保证价格上涨；模型只调整300与500-300代理，不剥离所有风格。下一步优先预注册三条独立假设：绝对趋势限制能否减少相对强但仍下跌的持仓；滚动样本外系数能否减轻关系漂移；行业内共同趋势和短期反转能否识别快速轮动。须保持同池、同成本，并与原A配对检验，不能同时修改后择优。',
 '', '这里未拟合新A、未选择最优阈值、未修改实盘。旧历史探索无独立样本外；本报告描述均值不构成显著性证据，也不报告虚构的净账户收益、夏普或回撤。',
 '', '[逐月诊断](monthly_diagnostics.csv) · [行业明细](industry_details.csv) · [失效期事后领先行业](failure_winners.csv)']
 (OUT/'A失效机制初检.md').write_text('\n'.join(lines),encoding='utf-8')
 (OUT/'checks.json').write_text(json.dumps(dict(rows=len(z),raw_excess_reproduced=True,months_per_scope=z.groupby('scope').size().to_dict(),no_live_changes=True),indent=2))
 print(summary.to_string(index=False))

if __name__=='__main__':
 import sys
 sys.stdout.reconfigure(encoding='utf-8');main()
