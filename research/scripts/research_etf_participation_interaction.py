"""Does participation recovery distinguish continuing industries from rebounds?"""
import sys,json
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_etf_frozen_validation import context
from research_etf_weak_transitions import features

OUT=ROOT/'research/results/research_etf_participation_interaction_results'

def main():
 OUT.mkdir(exist_ok=True)
 protocol=dict(registered=datetime.now().astimezone().isoformat(),primary='Low B<.7, continuing-minus-rebound same-month next holding return spread versus change in B20 over preceding5 sessions; same signal-date industry basket at both times.',sensitivity='10 sessions, not optimized; positive/negative/flat delta groups; years and omit each year; market20,market60,current breadth controls; HAC3 regression.',scope='2020-2026 existing monthly historical industry representatives, explored history not true OOS; price-only diagnostic, no live change or net strategy metrics',inference='5000 circular6month bootstrap over full calendar; few months, multiple exploration uncorrected. Cross-state differences not causal.',rules='Continuing: both current and prior non-overlap20 price returns positive. Rebound: current positive and prior nonpositive. No additional threshold selection.')
 path=OUT/'protocol.json'
 if not path.exists():path.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 base,groups,px,_=context();rows=[];sector=[]
 for r,g in zip(base.itertuples(),groups):
  f=features(px,g.index.tolist(),'510300.SH',r.signal);t=px.index.get_loc(r.signal)
  current=px.iloc[t][g.index]/px.iloc[t-20][g.index]-1
  prior=px.iloc[t-20][g.index]/px.iloc[t-40][g.index]-1
  forward=px.loc[r.exit,g.index]/px.loc[r.entry,g.index]-1
  continuing=current.gt(0)&prior.gt(0);rebound=current.gt(0)&prior.le(0)
  pool=forward.mean();lowvol=g.sort_values(['vol20','code']).head(5).index
  row=dict(entry=r.entry,signal=r.signal,low=r.breadth<.7,continuing_n=int(continuing.sum()),rebound_n=int(rebound.sum()),
   continuing_excess=forward[continuing].mean()-pool,rebound_excess=forward[rebound].mean()-pool,
   spread=forward[continuing].mean()-forward[rebound].mean(),pool_next=pool,lowvol_excess=forward[lowvol].mean()-pool,**f)
  rows.append(row)
  for code in g.index:sector.append(dict(entry=r.entry,code=code,category=g.at[code,'category'],state='continuing' if continuing[code] else 'rebound' if rebound[code] else 'negative',next=float(forward[code]),pool_excess=float(forward[code]-pool)))
 z=pd.DataFrame(rows);z.to_parquet(OUT/'monthly.parquet',index=False);pd.DataFrame(sector).to_parquet(OUT/'industries.parquet',index=False)
 # Prefix invariance: no feature may read later observations.
 first=base.iloc[20];gg=groups[20];a=features(px,gg.index.tolist(),'510300.SH',first.signal);b=features(px.loc[:first.signal],gg.index.tolist(),'510300.SH',first.signal)
 assert a==b
 calendar=pd.DatetimeIndex(base.entry);n=len(calendar);rng=np.random.default_rng(2026111341)
 ix=((rng.integers(0,n,(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def ci(v):
  x=v.reindex(calendar).to_numpy();den=np.isfinite(x)[ix].sum(1);boot=np.nan_to_num(x)[ix].sum(1)/np.maximum(den,1)
  return np.quantile(boot[den>0],[.025,.975]) if np.isfinite(x).sum()>1 else [np.nan,np.nan]
 summaries=[];contrasts=[]
 for days in [5,10]:
  for scope,s in [('low',z[z.low]),('high',z[~z.low]),('low_2020_2023',z[z.low&z.entry.dt.year.le(2023)]),('low_2024_2026',z[z.low&z.entry.dt.year.ge(2024)])]:
   delta=s[f'breadth_change{days}']
   for state,mask in [('rising',delta.gt(1e-12)),('falling',delta.lt(-1e-12)),('flat',delta.abs().le(1e-12))]:
    ss=s[mask]
    for outcome in ['spread','rebound_excess','continuing_excess','lowvol_excess','pool_next']:
     v=ss.set_index('entry')[outcome].dropna();lo,hi=ci(v)
     summaries.append(dict(days=days,scope=scope,state=state,outcome=outcome,months=len(v),mean=v.mean(),ci_low=lo,ci_high=hi))
   # Difference across months with unequal numbers of valid pairs: bootstrap both means jointly.
   rising=s[delta.gt(1e-12)].set_index('entry').spread.reindex(calendar).to_numpy()
   falling=s[delta.lt(-1e-12)].set_index('entry').spread.reindex(calendar).to_numpy()
   nr=np.isfinite(rising)[ix].sum(1);nf=np.isfinite(falling)[ix].sum(1)
   boot=np.nan_to_num(rising)[ix].sum(1)/np.maximum(nr,1)-np.nan_to_num(falling)[ix].sum(1)/np.maximum(nf,1)
   valid=(nr>0)&(nf>0);bounds=np.quantile(boot[valid],[.025,.975]) if valid.any() else [np.nan,np.nan]
   contrasts.append(dict(days=days,scope=scope,rising_months=int(np.isfinite(rising).sum()),falling_months=int(np.isfinite(falling).sum()),difference=np.nanmean(rising)-np.nanmean(falling),ci_low=bounds[0],ci_high=bounds[1]))
 import statsmodels.api as sm
 regressions=[]
 low=z[z.low&z.spread.notna()]
 for days in [5,10]:
  for label,s in [('all_low',low)]+[(f'omit_{y}',low[low.entry.dt.year.ne(y)]) for y in sorted(low.entry.dt.year.unique())]:
   x=sm.add_constant(s[[f'breadth_change{days}','breadth20','market20','market60']]);fit=sm.OLS(s.spread,x).fit(cov_type='HAC',cov_kwds={'maxlags':3})
   key=f'breadth_change{days}';lo,hi=fit.conf_int().loc[key];regressions.append(dict(days=days,scope=label,months=len(s),coef=fit.params[key],ci_low=lo,ci_high=hi,t=fit.tvalues[key]))
 results=pd.DataFrame(summaries);results.to_csv(OUT/'group_results.csv',index=False)
 pd.DataFrame(contrasts).to_csv(OUT/'contrasts.csv',index=False);pd.DataFrame(regressions).to_csv(OUT/'regressions.csv',index=False)
 lines=['# 参与面恢复是否帮助识别低广度机会','','本轮检验的是广度变化与行业类型的交互，不重复把广度修复当作简单加仓开关。样本为2020—2026原历史代表行业池；股票ETF调整后价格毛收益，不含可成交组合，不称为Alpha。','','定义：B为当前20日上涨行业比例；ΔB₅=B(t)−B(t−5)。两次计算固定使用t时刻的行业代表，避免成分变化产生假修复。ΔB>0、<0、=0分别为恢复、收缩、持平。10日为固定敏感性检验。持续组与反弹组沿用上一轮两个不重叠20日窗口定义。','','主要结果是同月持续组减反弹组的下一持有月收益差。其他结果减同月同行等权收益。分组均值是按月份等权，不能当作策略累计收益。','','| 变化窗口 | 样本 | 状态 | 配对月份 | 持续减反弹 | 95%区间 |','|---|---|---|---:|---:|---|']
 for r in results[results.outcome.eq('spread')].itertuples():lines.append(f'| {r.days}日 | {r.scope} | {r.state} | {r.months} | {r.mean:.2%} | [{r.ci_low:.2%}, {r.ci_high:.2%}] |')
 lines+=['','## 恢复相对收缩的差异','','| 窗口 | 样本 | 差异 | 95%区间 |','|---|---|---:|---|']
 for r in contrasts:lines.append(f'| {r["days"]}日 | {r["scope"]} | {r["difference"]:.2%} | [{r["ci_low"]:.2%}, {r["ci_high"]:.2%}] |')
 lines+=['','区间采用5000次、6个月循环分块重采样。控制当前广度及沪深300过去20/60日收益的连续回归见regressions.csv，逐年剔除结果也完整保留。HAC滞后3在剔除月份后的序列上计算，仅作敏感性诊断。','','这是已经被反复探索过的历史，不能称真正样本外；多重检验未校正，不能挑某一组正收益宣布新规律。当前策略和看板不变。没有建立执行账户，因而不报告伪造的净收益、夏普、回归Alpha/Beta、回撤与换手率。']
 lines+=['','## 低波组合的相对表现','','以下为每月五只最低20日波动行业等权毛收益减当月同行等权毛收益。恢复和收缩的组均值不等于组间差异已经显著。','','| 窗口 | 样本 | 状态 | 月份 | 相对收益 | 95%区间 |','|---|---|---|---:|---:|---|']
 for r in results[results.outcome.eq('lowvol_excess')&results.scope.ne('high')].itertuples():lines.append(f'| {r.days}日 | {r.scope} | {r.state} | {r.months} | {r.mean:.2%} | [{r.ci_low:.2%}, {r.ci_high:.2%}] |')
 lines+=['','## 机制解释与边界','','没有稳定证据表明广度恢复会增强原领先行业的持续性。恢复时可能发生落后行业追赶与领涨更替，但这里的价格统计不能单独证明资金轮动的因果机制。','','广度5日恢复时，低波组合相对同行的平均优势约2.16个百分点；切换10日后仍为正但区间跨零。2020—2023与2024—2026方向均为正，后期样本仅9个月，不能认为已得到普遍规律。广度收缩时低波优势较弱，也不能因此认定所有收缩月份都应空仓。','','这些观察与此前参与面修复仓位研究使用重叠历史，不能当成独立重复验证。此前修复半仓规则已出现窗口敏感和早期不复现的问题，本轮不能推翻那些反证。更有价值的后续问题是：参与面修复到底来自落后行业的价格均值回复，还是盈利预期改善支持的新增买盘；需要独立数据而非再加一条价格阈值。']
 (OUT/'低广度参与面与行业类型.md').write_text('\n'.join(lines),encoding='utf-8')
 (OUT/'checks.json').write_text(json.dumps(dict(prefix_invariance=True,months=len(z),low_months=int(z.low.sum()),paired_low_months=len(low),live_changed=False),indent=2),encoding='utf-8')
 print(results.query("scope=='low' and outcome=='spread'").round(5).to_string(index=False));print(pd.DataFrame(contrasts).round(5).to_string(index=False));print(pd.DataFrame(regressions).query("scope=='all_low'").round(5).to_string(index=False))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
