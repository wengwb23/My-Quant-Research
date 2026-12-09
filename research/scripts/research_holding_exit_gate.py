"""Fixed day-five exit gate: paired slot diagnostics before account simulation."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_etf_frozen_validation import context,select,DATA
from research_leadership_participation import hashes
OUT=ROOT/'research/results/research_holding_exit_gate_results'

def main():
 OUT.mkdir(exist_ok=True);before=hashes()
 protocol=dict(date='2026-11-15',rule='Once per holding month at entry+5 market sessions close. Exit selected ETF only if its entry-close return<0 AND below equal eligible-pool return over same window. No numerical loss threshold. Execute next session open. No subsequent reentry before next monthly plan.',
  choices='Cash or equal original eligible pool until original monthly exit close; comparator keep original ETF. Counterfactual slots reset monthly, not continuous actual holdings.',
  scope='Original plans incl high tilt and low equal. Fixed five-session checkpoint inherited from existing exit pilot, not theoretical optimum; no window search. Gross paired deltas; costs only separate illustrative threshold. Full account, passive500, dividends/lot inventory not simulated.',live_before=before)
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
 base,groups,px,codes=context();raw=pd.read_parquet(DATA/'daily.parquet');op=raw.pivot(index='date',columns='ts_code',values='open');cl=raw.pivot(index='date',columns='ts_code',values='close')
 records=[];months=[]
 for j,r in enumerate(base.itertuples()):
  e=px.index.get_loc(r.entry);check=e+5;fill=check+1
  if fill>=len(px) or px.index[fill]>=r.exit:continue
  g=groups[j];chosen,w,*_=select(g,px,r.signal,fixed_breadth=r.breadth)
  past=px.iloc[check][g.index]/px.iloc[e][g.index]-1;bench=past.mean();weighted_cash=weighted_pool=0.;triggers=0
  day=px.index[fill]
  # Future remaining return starts at next OPEN; exclude overnight already experienced.
  ratio=cl.loc[day,g.index]/op.loc[day,g.index];remaining=px.loc[r.exit,g.index]/px.loc[day,g.index]*ratio-1
  if remaining.isna().any():continue  # Whole-month complete-case diagnostic, never replace missing names.
  pool=remaining.mean()
  for code,weight in zip(chosen,w):
   if not(past[code]<0 and past[code]<bench):continue
   mark=px.at[day,code]*op.at[day,code]/cl.at[day,code]/px.at[r.entry,code]
   keep=remaining[code];cash_delta=-keep*mark*weight;pool_delta=(pool-keep)*mark*weight
   weighted_cash+=cash_delta;weighted_pool+=pool_delta;triggers+=1
   records.append(dict(entry=r.entry,exit=r.exit,check=px.index[check],fill=day,code=code,weight=weight,breadth=r.breadth,past_return=past[code],past_pool=bench,remaining_keep=keep,remaining_pool=pool,cash_delta=cash_delta,pool_delta=pool_delta))
  months.append(dict(entry=r.entry,breadth=r.breadth,triggers=triggers,cash_delta=weighted_cash,pool_delta=weighted_pool))
 z=pd.DataFrame(records);m=pd.DataFrame(months);z.to_csv(OUT/'exit_events.csv',index=False);m.to_csv(OUT/'monthly.csv',index=False)
 rng=np.random.default_rng(202611154);n=len(m);ix=((rng.integers(0,n,(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
 rows=[]
 for scope,mask in [('all',np.ones(n,dtype=bool)),('low_breadth',m.breadth.lt(.7)),('high_breadth',m.breadth.ge(.7)),('2021_2023',m.entry.dt.year.between(2021,2023)),('2026_Jun',m.entry.ge('2026-06-01'))]:
  for col in ['cash_delta','pool_delta']:
   a=m[col].where(mask).to_numpy();den=np.isfinite(a)[ix].sum(1);boot=np.nan_to_num(a)[ix].sum(1)/np.maximum(den,1);lo,hi=np.quantile(boot[den>0],[.025,.975]) if sum(mask)>=12 else [np.nan,np.nan]
   rows.append(dict(scope=scope,action=col,months=int(sum(mask)),triggered_months=int(m.loc[mask,'triggers'].gt(0).sum()),mean=np.nanmean(a),ci_low=lo,ci_high=hi))
 s=pd.DataFrame(rows);s.to_csv(OUT/'summary.csv',index=False)
 assert (z['fill']>z['check']).all() and hashes()==before
 assert np.allclose(z.groupby('entry').cash_delta.sum().reindex(m.entry,fill_value=0),m.cash_delta)
 lines=['# 持仓恶化退出：固定第五日检查','','本轮是月度独立持仓槽位诊断，原策略未修改。尚未构造连续账户，不能将结果称为净收益或实际可成交改善。',f'原有{len(base)}期，完整开盘及收盘价格后保留{len(m)}期；有任一行业缺端点即排除整月，不替换股票。完整样本筛选有选择偏差，结果需后续补价复核。',
 '', '规则：原月初收盘建仓后第5个交易日收盘检查；只有持仓累计收益为负，且低于同月原可投行业池等权收益，才触发。下一交易日开盘卖出；随后持现金或等权行业池，直到原月末执行边界。未来收益起点严格使用开盘，公告式已发生价格变动不计作节省。没有搜索止损百分比或检查天数。',
 '', '此检查点继承已有退出试验，属于研究设定，不能解释为数学最优。行业池只用原月初已知名单，始终锁定，不用未来赢家。原高广度倾斜与低广度等权均按原计划生成。',
 '', '| 区间 | 退出后去向 | 月数 | 触发月份 | 月均毛收益差 | 95%条件区间 |','|---|---|---:|---:|---:|---|']
 for r in s.itertuples():lines.append(f'| {r.scope} | {r.action} | {r.months} | {r.triggered_months} | {r.mean*100:+.3f}个百分点 | [{r.ci_low*100:+.3f},{r.ci_high*100:+.3f}] |')
 lines+=['','cash_delta为持现金减继续持有，pool_delta为转入同行池减继续持有；平均包括未触发月份的0。区间按6个月循环分块5000次，少于12个月不报告区间。旧数据反复探索，不能视为独立样本外。',
 '', '## 成本与适用边界','','这些差值未扣费用。退出持现金可能改变月末原有卖单时点，不能机械给每次触发多扣一次卖费；若下月继续持有原ETF，提前卖出再买回又确实增加费用。转入全行业池需要大量小单，1万元下受最低5元和100份整手约束，这里只作去向机制对照，不是可实施配置。必须连续账户才能正确计费。',
 '', '原计划每月重新生成，诊断未模拟退出后下月原股持有惯性、小额500过滤或复利资金路径；复权开盘由复权收盘乘原始开收比获得，不替代已核验的现金分红账本。因而不提供伪造夏普、alpha、回撤修复或换手指标。',
 '', '[逐笔信号与后续表现](exit_events.csv) · [月度差额](monthly.csv) · [统计](summary.csv)']
 (OUT/'退出机制初检.md').write_text('\n'.join(lines),encoding='utf-8')
 print(s.to_string(index=False))
if __name__=='__main__':main()
