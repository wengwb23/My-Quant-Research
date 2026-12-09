"""Pre-trading gate: does historical two-way movement persist? No grid PnL claim."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_etf_frozen_validation import context
from research_leadership_participation import hashes
OUT=ROOT/'research/results/research_grid_path_results'

def excursions(prices,step):
 x=np.log(np.asarray(prices,dtype=float));anchor=x[0];side=0;finished=0
 for v in x[1:]:
  if side==0:
   if v>=anchor+step:side=1
   elif v<=anchor-step:side=-1
  elif (side==1 and v<=anchor) or (side==-1 and v>=anchor):finished+=1;side=0
 return finished,int(side!=0)

def main():
 OUT.mkdir(exist_ok=True);before=hashes()
 protocol=dict(date='2026-11-15',stage='Path-persistence diagnostic before executable grid testing; no transactions, net PnL or Sharpe claims.',
  definition='Historical20 sessions efficiency abs(sum logret)/sum(abs(logret)); step2*historical20 logret sample std, frozen for future. Excursion from fixed first close reaches +/-step and later returns to anchor, one state change per close, no intraday inference. Future20 sessions from original entry close. No optimal grid search.',
  tests='Within each monthly ETF eligible pool, low efficiency <=median vs high; secondary historical completed excursions>0 vs0. Same-month differences in future completed excursions and absolute displacement/step. Continuous prior-vs-future excursion Spearman per month. Equal months, circular6month5000 bootstrap; high/low breadth inherited .7.',
  limitations='Adjusted close paths, no tick sequence or fill simulation. Two-sigma distance descriptive not optimized. Future labels not features; reused history, no causal claim.',live_before=before)
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
 base,groups,px,_=context();rows=[]
 for j,r in enumerate(base.itertuples()):
  t=px.index.get_loc(r.signal);e=px.index.get_loc(r.entry)
  if e+20>=len(px):continue
  for code in groups[j].index:
   past=px[code].iloc[t-20:t+1];future=px[code].iloc[e:e+21]
   if past.isna().any() or future.isna().any():continue
   lr=np.diff(np.log(past));step=2*np.std(lr,ddof=1)
   if step<=0 or np.abs(lr).sum()==0:continue
   n,u=excursions(past,step);nf,uf=excursions(future,step)
   rows.append(dict(entry=r.entry,signal=r.signal,code=code,breadth=r.breadth,efficiency=abs(lr.sum())/abs(lr).sum(),step=step,past_roundtrips=n,future_roundtrips=nf,future_unfinished=uf,future_displacement=abs(np.log(future.iloc[-1]/future.iloc[0]))/step,future_return=future.iloc[-1]/future.iloc[0]-1))
 z=pd.DataFrame(rows);z['low_eff']=z.efficiency.le(z.groupby('entry').efficiency.transform('median'));z['past_roundtrip']=z.past_roundtrips.gt(0)
 z.to_parquet(OUT/'panel.parquet',index=False)
 calendar=pd.DatetimeIndex(sorted(z.entry.unique()));n=len(calendar);rng=np.random.default_rng(202611153)
 ix=((rng.integers(0,n,(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def bounds(v):
  a=v.reindex(calendar).to_numpy();den=np.isfinite(a)[ix].sum(1);b=np.nan_to_num(a)[ix].sum(1)/np.maximum(den,1)
  return np.quantile(b[den>0],[.025,.975]) if v.count()>=6 else [np.nan,np.nan]
 results=[];pairs=[]
 scopes=[('all',z),('low_breadth',z[z.breadth<.7]),('high_breadth',z[z.breadth>=.7]),('2020_2022',z[z.entry.dt.year<=2022]),('2023_2026',z[z.entry.dt.year>=2023])]
 for scope,s in scopes:
  for flag in ['low_eff','past_roundtrip']:
   for target in ['future_roundtrips','future_displacement','future_return']:
    a=s.groupby(['entry',flag])[target].mean().unstack().reindex(columns=[False,True]);v=(a[True]-a[False]).dropna();lo,hi=bounds(v)
    results.append(dict(scope=scope,flag=flag,target=target,months=len(v),mean=v.mean(),ci_low=lo,ci_high=hi))
    for d,value in v.items():pairs.append(dict(scope=scope,flag=flag,target=target,entry=d,difference=value))
 pd.DataFrame(results).to_csv(OUT/'summary.csv',index=False);pd.DataFrame(pairs).to_csv(OUT/'monthly_pairs.csv',index=False)
 assert excursions([100,103,100],.02)==(1,0)
 assert excursions([100,103,105],.02)==(0,1)
 assert excursions([100,97,100],.02)==(1,0)
 assert hashes()==before
 lines=['# 网格研究第一关：过去的往返，是否延续？','','本轮是路径机制检验，不是网格账户回测。原策略不变。先检查历史震荡形态是否包含未来往返的信息，再决定是否值得搭建交易规则。',
 '',f'使用原月度行业池，共{len(z)}个ETF月观察、{n}个信号期。信号仅使用当时之前20交易日；未来固定20交易日从原入场日收盘起算。',
 '', '路径效率=|20日对数收益之和|/20日日对数收益绝对值之和。同月低于或等于中位数称低效率。往返幅度固定为信号日前日对数收益标准差的2倍，未来不重估。每个观察窗以首个收盘为固定中心：先偏离中心至少一个幅度，再回到中心，才完成一次往返。未返回单独标记，不算完成。每天最多一次状态变化，不假设日内先高后低。',
 '', '低效率未必有可交易价差；完成往返也不等于利润，因为尚未指定持仓、订单和成交。标准差倍数只作统一尺度，不是理论最优网格间隔。本轮没有用未来价格选中心，也没有搜索盈利最优参数。',
 '', '| 区间 | 分组（前者减后者） | 未来目标 | 月数 | 差值 | 95%条件区间 |','|---|---|---|---:|---:|---|']
 for r in results:lines.append(f'| {r["scope"]} | {r["flag"]} | {r["target"]} | {r["months"]} | {r["mean"]:+.4f} | [{r["ci_low"]:+.4f},{r["ci_high"]:+.4f}] |')
 lines+=['','low_eff为低效率减高效率；past_roundtrip为过去完成往返减未完成。future_roundtrips单位为次数；future_displacement为终点偏离中心的绝对对数距离/固定幅度；future_return为简单价格收益，0.01即1个百分点。各月先跨ETF平均、再对月份等权；区间5000次6月循环分块，行业相关和反复探索仍有限制。',
 '', '## 进入交易回测之前的成本边界','',
 '按现有约定佣金每边万五、最低5元，ETF印花税0。若每次一买一卖各约1000元，两笔最低佣金合计10元，约占单次买入金额1%；尚未计滑点和库存亏损。每边约2000元时约0.5%。这是费用示例，不是回测收益。',
 '', '后续账户必须计现金与全部剩余持仓，核验100份整手和现金约束、拆分分红与涨跌停，并用收盘信号下一开盘交易避免日内顺序假设；与相同起始持仓及近似平均风险暴露的被动持有比较。未完成这些前，不报告净收益、夏普、alpha或网格胜率。',
 '', '没有将“低广度=震荡”或本次形态分组加进原策略。当前研究不能直接回答实际网格是否赚钱。']
 (OUT/'路径持续性检验.md').write_text('\n'.join(lines),encoding='utf-8')
 print(pd.DataFrame(results).query("scope=='all'").to_string(index=False))

if __name__=='__main__':main()
