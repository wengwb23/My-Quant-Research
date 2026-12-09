"""Industry continuation versus rebound in low breadth; no executable strategy change."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from project_paths import source_path
import json
from datetime import datetime
import numpy as np
import pandas as pd
from research_etf_frozen_validation import context

OUT=ROOT/'research/results/research_etf_low_breadth_continuity_results'

def main():
 OUT.mkdir(exist_ok=True)
 protocol=dict(created=datetime.now().astimezone().isoformat(),definitions='Original historical monthly industry representatives. Low B<.7. Continuing: current20>0 and prior nonoverlap20>0; rebound: current20>0 and prior20<=0. Negative: current20<=0. No return-optimized thresholds.',test='Same-month groups vs same-pool equal industry price return; continuation minus rebound paired spread. Circular6month bootstrap5000. Yearly leave-year. No executable net backtest; adjusted price returns, no fee/Alpha claims.',scope='2020-2026 original point-in-time pool, not full market; historical exploratory, original branch unchanged')
 (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 base,groups,px,_=context();rows=[]
 for j,r in enumerate(base.itertuples()):
  g=groups[j];t=px.index.get_loc(r.signal)
  current=px.iloc[t]/px.iloc[t-20]-1;prior=px.iloc[t-20]/px.iloc[t-40]-1
  future=px.loc[r.exit]/px.loc[r.entry]-1;benchmark=future[g.index].mean()
  for code,a in g.iterrows():
   state='continuing' if current[code]>0 and prior[code]>0 else 'rebound' if current[code]>0 else 'negative'
   rows.append(dict(entry=r.entry,signal=r.signal,code=code,category=a.category,breadth=r.breadth,low=r.breadth<.7,state=state,current=current[code],prior=prior[code],next=future[code],pool_excess=future[code]-benchmark,vol20=a.vol20,beta=a.beta_market))
 z=pd.DataFrame(rows);assert z['next'].notna().all();z.to_parquet(OUT/'panel.parquet',index=False)
 calendar=pd.DatetimeIndex(base.entry);n=len(calendar);rng=np.random.default_rng(2026111327)
 idx=((rng.integers(0,n,(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def ci(v):
  x=v.reindex(calendar).to_numpy();den=np.isfinite(x)[idx].sum(1);v=np.nan_to_num(x)[idx].sum(1)/np.maximum(den,1)
  return np.quantile(v[den>0],[.025,.975]) if np.isfinite(x).sum()>1 else [np.nan,np.nan]
 summaries=[];paired=[]
 for label,s in [('all',z),('low',z[z.low]),('high',z[~z.low]),('B_lt_30',z[z.breadth.lt(.3)]),('B_30_50',z[z.breadth.ge(.3)&z.breadth.lt(.5)]),('B_50_70',z[z.breadth.ge(.5)&z.breadth.lt(.7)])]:
  for state,g in s.groupby('state'):
   v=g.groupby('entry').pool_excess.mean();lo,hi=ci(v);summaries.append(dict(scope=label,state=state,observations=len(g),months=len(v),mean=v.mean(),ci_low=lo,ci_high=hi))
  v=pd.Series({d:g[g.state.eq('continuing')]['next'].mean()-g[g.state.eq('rebound')]['next'].mean() for d,g in s.groupby('entry') if g.state.eq('continuing').any() and g.state.eq('rebound').any()},dtype=float)
  lo,hi=ci(v);paired.append(dict(scope=label,months=len(v),mean=v.mean(),ci_low=lo,ci_high=hi))
 pd.DataFrame(summaries).to_csv(OUT/'group_results.csv',index=False);pd.DataFrame(paired).to_csv(OUT/'paired_results.csv',index=False)
 low=z[z.low];year=[]
 for yr,g in low.groupby(low.entry.dt.year):
  v=pd.Series({d:s[s.state.eq('continuing')]['next'].mean()-s[s.state.eq('rebound')]['next'].mean() for d,s in g.groupby('entry') if s.state.eq('continuing').any() and s.state.eq('rebound').any()},dtype=float)
  year.append(dict(year=yr,months=len(v),mean=v.mean()))
 pd.DataFrame(year).to_csv(OUT/'yearly.csv',index=False)
 lines=['# 低广度：持续上涨与反弹的区别','','这是行业价格结构的历史诊断，不是新策略回测。当前广度择势策略不变。','','过去20日与此前不重叠20日都上涨，称为持续上涨；只有最近20日上涨，称为反弹。分类只用信号当时已知数据，不代表经济意义上的真趋势已经被识别。','','收益减去同月、同一可投资行业池的等权收益，避免仅因市场整体反弹而误判。未扣交易费用，不称为Alpha。','','| 广度区间 | 类别 | 行业月数 | 月份数 | 下一月相对同行均值 | 95%区间 |','|---|---|---:|---:|---:|---|']
 for r in summaries:lines.append(f'| {r["scope"]} | {r["state"]} | {r["observations"]} | {r["months"]} | {r["mean"]:.2%} | [{r["ci_low"]:.2%}, {r["ci_high"]:.2%}] |')
 lines+=['','## 同月持续上涨组减反弹组','','| 区间 | 配对月数 | 下一月收益差 | 95%区间 |','|---|---:|---:|---|']
 for r in paired:lines.append(f'| {r["scope"]} | {r["months"]} | {r["mean"]:.2%} | [{r["ci_low"]:.2%}, {r["ci_high"]:.2%}] |')
 lines+=['','区间来自5000次、6个月分块重采样。三个低广度区间是描述性分组，不能据此挑最优交易阈值。行业样本在同月相关，行业月数不是独立样本数。','','没有构造可成交账户，因此不伪造净收益、夏普、Alpha/Beta、回撤与换手率。后续若产生固定交易规则，再按统一费用、国债无风险利率和完整指标进行回测。']
 lines+=['','## 逐年配对差','','| 年份 | 配对月份 | 持续上涨减反弹 |','|---|---:|---:|']
 for r in year:lines.append(f'| {r["year"]} | {r["months"]} | {r["mean"]:.2%} |')
 lines+=['','## 本轮解读','','低广度总体没有出现“连续上涨行业显著优于反弹行业”的稳定关系。极低广度时，刚反弹行业落后同行的现象可作为线索，但分组后样本更少，且未做多重检验校正；不能直接变成30%阈值交易规则。2021与2022年持续上涨组反而落后反弹组，近年关系方向不同，不应只根据2024—2026决定替换规则。','','这不等于证明弱市没有机会，而是说明过去涨了两段本身不足以确认上涨的持续性。下一步需要结合独立的盈利预期信息及广度变化方向，而不是继续增加价格窗口数量。']
 (OUT/'低广度趋势与反弹.md').write_text('\n'.join(lines),encoding='utf-8')
 print(pd.DataFrame(summaries).round(5).to_string(index=False));print(pd.DataFrame(paired).round(5).to_string(index=False));print(pd.DataFrame(year).round(5).to_string(index=False))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
