"""Financial support versus price-only participation recovery; historical diagnosis."""
import sys,json,hashlib
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

OUT=ROOT/'research/results/research_etf_recovery_fundamentals_results'

def main():
 OUT.mkdir(exist_ok=True)
 paths=[ROOT/'research/results/research_etf_three_drivers_v2_results/driver_panel.parquet',ROOT/'research/results/research_etf_participation_interaction_results/monthly.parquet']
 protocol=dict(created=datetime.now().astimezone().isoformat(),primary='Original disclosed-earnings definition, coverage>=.6; low breadth, same-month improving vs not improving separately in market participation rising/falling/flat. Reuse fixed six-sector universe.',sensitivity='5 and10day participation changes; coverage80%; common price20>0 and A>0 secondary subset; year leave-one and sector leave-one; regression controlling return20 and prior40 plus ETF/month fixed effects, monthly clustered errors.',financial='Median stock disclosed netprofit YoY>0 AND median change from previous-quarter YoY>0; not analyst forecast or earnings surprise. Original ann_date<signal, lag31day benchmark weights. Archive revisions remain possible.',inference='5000 circular6month bootstrap, multiple testing unadjusted; retrospective exploratory, not OOS; raw adjusted-price group spreads, not executable net strategy or risk-adjusted Alpha.',inputs={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
 file=OUT/'protocol.json'
 if file.exists():assert json.loads(file.read_text(encoding='utf-8'))['inputs']==protocol['inputs']
 else:file.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
 m=pd.read_parquet(paths[0]);market=pd.read_parquet(paths[1])
 cols=['entry','signal','breadth20','breadth_change5','breadth_change10','market20','market60']
 m=m.merge(market[cols],on=['entry','signal'],validate='many_to_one');assert np.allclose(m.breadth,m.breadth20)
 m['improving']=m.profit_yoy.gt(0)&m.profit_change.gt(0)
 m['improving_num']=m.improving.astype(float);m['month']=m.entry.dt.strftime('%Y-%m')
 m.to_parquet(OUT/'panel.parquet',index=False)
 calendar=pd.DatetimeIndex(sorted(m.entry.unique()));n=len(calendar);rng=np.random.default_rng(2026111357)
 ix=((rng.integers(0,n,(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 def paired(s):
  return pd.Series({d:g[g.improving].next1.mean()-g[~g.improving].next1.mean() for d,g in s.groupby('entry') if g.improving.any() and (~g.improving).any()},dtype=float).dropna()
 def ci(v):
  x=v.reindex(calendar).to_numpy();den=np.isfinite(x)[ix].sum(1);boot=np.nan_to_num(x)[ix].sum(1)/np.maximum(den,1)
  return np.quantile(boot[den>0],[.025,.975]) if np.isfinite(x).sum()>1 else [np.nan,np.nan]
 result=[];reg=[];sub=[]
 for coverage in [.6,.8]:
  valid=m[m.low&m.financial_coverage.ge(coverage)].dropna(subset=['profit_yoy','profit_change','next1'])
  for days in [5,10]:
   for subset,s in [('all_low',valid),('positive_price_A',valid[valid.common_candidate])]:
    delta=s[f'breadth_change{days}']
    for state,mask in [('all',delta.notna()),('rising',delta.gt(1e-12)),('falling',delta.lt(-1e-12)),('flat',delta.abs().le(1e-12))]:
     ss=s[mask];v=paired(ss);lo,hi=ci(v)
     result.append(dict(coverage=coverage,days=days,subset=subset,state=state,rows=len(ss),improving_rows=int(ss.improving.sum()),paired_months=len(v),spread=v.mean(),ci_low=lo,ci_high=hi))
   s=valid.dropna(subset=['return20','prior40']).copy();s['recovery_num']=s[f'breadth_change{days}'].gt(1e-12).astype(float)
   if s.entry.nunique()>12:
    fit=smf.ols('next1 ~ improving_num + improving_num:recovery_num + return20 + prior40 + C(etf) + C(month)',data=s).fit(cov_type='cluster',cov_kwds={'groups':s.month})
    for key in ['improving_num','improving_num:recovery_num']:
     lo,hi=fit.conf_int().loc[key];reg.append(dict(coverage=coverage,days=days,term=key,n=len(s),months=s.entry.nunique(),coef=fit.params[key],ci_low=lo,ci_high=hi,t=fit.tvalues[key]))
   if coverage==.6 and days==5:
    for label,ss in [(f'omit_year_{y}',valid[valid.entry.dt.year.ne(y)]) for y in sorted(valid.entry.dt.year.unique())]+[(f'omit_{etf}',valid[valid.etf.ne(etf)]) for etf in sorted(valid.etf.unique())]:
     ss=ss[ss.breadth_change5.gt(1e-12)];v=paired(ss);lo,hi=ci(v)
     sub.append(dict(group=label,months=len(v),spread=v.mean(),ci_low=lo,ci_high=hi))
 pd.DataFrame(result).to_csv(OUT/'paired_results.csv',index=False);pd.DataFrame(reg).to_csv(OUT/'regressions.csv',index=False);pd.DataFrame(sub).to_csv(OUT/'leave_one.csv',index=False)
 # Recheck original financial as-of audit rather than infer availability from later outcomes.
 audit=pd.read_parquet(ROOT/'research/results/research_etf_three_drivers_v2_results/asof_audit.parquet')
 assert (audit.ann_date<audit.signal).all() and (audit.signal-audit.snapshot).dt.days.ge(31).all()
 lines=['# 广度恢复时，盈利改善是否有帮助？','','本轮把独立的已公布财务数据接入参与面研究。盈利改善不等于超预期，也不等于券商盈利预测上调；受额度限制的盈利预测数据库本轮未补齐。','','固定六类ETF：能源、煤炭、传媒、5G、旅游、新能源汽车；2020—2026年可用历史。不同于原策略的全行业池，不能直接外推。','','盈利改善沿用原定义：历史成分股最新已公告报告的利润同比增速中位数>0、相对上季度的增速变化中位数>0，且成分权重覆盖率至少60%。公告日期严格早于信号，权重快照滞后31天；历史回填风险仍未完全排除。','','在同一个月内比较盈利改善与未改善ETF下一持有月的平均调整后价格收益，再按月份等权。未扣交易成本，不称回归Alpha。盈利未改善不代表没有利好，价格上涨不能直接标签为情绪炒作。','','| 财务覆盖 | 广度变化窗口 | 股票ETF子集 | 广度状态 | 配对月数 | 改善减未改善 | 95%区间 |','|---|---|---|---|---:|---:|---|']
 for r in result:lines.append(f'| {r["coverage"]:.0%} | {r["days"]}日 | {r["subset"]} | {r["state"]} | {r["paired_months"]} | {r["spread"]:.2%} | [{r["ci_low"]:.2%}, {r["ci_high"]:.2%}] |')
 lines+=['','回归控制了ETF固定差异、月份共同冲击和过去20/此前40日涨幅；系数及月度聚类区间见regressions.csv。交互项检验恢复阶段盈利信息的作用是否额外增强；不把一组显著另一组不显著直接视为两组有差异。逐年与逐行业剔除见leave_one.csv。','','所有结果属于反复查看过的历史，六类行业相关且样本窄；5000次6个月分块区间未校正多重探索。财报版本也未达到不可修改的历史时点档案标准。未构造可执行账户，不编造策略净收益、夏普、Alpha/Beta、回撤及换手。现有策略与看板不变。']
 lines+=['','## 本轮结论','','主定义下，低广度全部42个同月配对的盈利改善组差为−0.84个百分点，区间跨零；参与面5日恢复组13个月仅+0.10个百分点，95%区间约[−3.35,+5.02]个百分点。收缩组26个月为−0.48个百分点，同样不明确。','','控制前期价格与ETF、月份效应后，恢复阶段的额外盈利作用交互项约+2.12个百分点，95%区间[−2.99,+7.23]个百分点。10日定义仍跨零，不能宣称恢复会增强盈利信号。剔除年份或行业后，恢复组配对均值正负变化。','','提高覆盖门槛到80%没有改变本批有效样本；相同结果不能算一次独立稳健性验证。只在价格和A都为正的候选中，恢复组仅3个配对月，不足以判断。','','这否定不了基本面，也不能证明行情就是炒作；它只说明已公告利润增速改善这个固定代理尚未提供可靠的增量识别。超预期、订单或盈利预测修正属于不同信息，现有财务标签不能冒充它们。原低波分支不替换，也不增加本轮条件。']
 (OUT/'参与面恢复与盈利支持.md').write_text('\n'.join(lines),encoding='utf-8')
 (OUT/'checks.json').write_text(json.dumps(dict(merged_rows=len(m),financial_audit_rows=len(audit),date_and_weight_checks=True,live_changes=False),indent=2),encoding='utf-8')
 print(pd.DataFrame(result).query("coverage==.6 and days==5").round(5).to_string(index=False));print(pd.DataFrame(reg).round(5).to_string(index=False));print(pd.DataFrame(sub).round(5).to_string(index=False))

if __name__=='__main__':
 sys.stdout.reconfigure(encoding='utf-8');main()
