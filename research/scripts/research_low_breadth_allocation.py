"""Fixed low-breadth allocation levels using the verified cash-account engine."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_etf_frozen_validation import context,market_arrays,arrays_for
from research_etf_passive_filter import setup,MODULES
from etf_validation_engine import risk_metrics
from research_leadership_participation import hashes
OUT=ROOT/'research/results/research_low_breadth_allocation_results'

def main():
 OUT.mkdir(exist_ok=True);before=hashes()
 sys.path.insert(0,str(ROOT/'research/results/research_etf_passive_filter_results'))
 from passive_engine import simulate_passive as simulate
 base,_,_,codes=context()
 specs=json.loads((MODULES/'specifications.json').read_text());j=next(k for k,v in enumerate(specs) if v['name']=='A_dual_tilt')
 plans=np.load(MODULES/'plans.npz');original_ids=plans['ids'][j];original_w=plans['weights'][j]
 dates,mark,opening,closing,split,rounding,div,pay,rf,market=market_arrays(codes)
 levels=[1.,.75,.5,0.];rows=[];navs={}
 protocol=dict(date='2026-11-15',levels=levels,definition='Original monthly A/high-breadth targets unchanged; B<.7 scale all five original weights by fixed exposure, rest cash zero yield. Passive-only500 filter retained. No parameter optimization.',execution='10000 initial CNY, each account cold reset, original monthly close fills, commission each side .0005 min5, ETFstamp0,100share lots,verified dividends/splits, terminal liquidation. Market CSI300, historical China1y government yield for excess-return metrics.',scope='Original historical universe 2020-Jan02 through2026-Nov02; recent June also endsNov02, notNov12. No independent OOS. Combined stress and expanded universe not run this round.',live_before=before)
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
 tests=[('full',0,None),('2021_2023',int(np.flatnonzero(base.entry.dt.year.eq(2021))[0]),int(np.flatnonzero(base.entry.dt.year.eq(2024))[0])),('2026_Jun',int(np.flatnonzero(base.entry.ge('2026-06-01'))[0]),None)]
 for year in range(2020,2027):
  starts=np.flatnonzero(base.entry.dt.year.eq(year));nexts=np.flatnonzero(base.entry.dt.year.gt(year))
  if len(starts):tests.append((str(year),int(starts[0]),int(nexts[0]) if len(nexts) else None))
 for test,start,stop in tests:
  n=len(levels);entries,ends,modes,commission,minimum=arrays_for([dict(name='original')]*n,base,dates)
  if stop is not None:ends[:]=entries[:,stop]
  offset=int(entries[0,start]);entries=entries[:,start:]-offset;ends-=offset
  spay=pay[offset:].copy();spay[spay>=0]-=offset
  ids=np.repeat(original_ids[None,start:],n,axis=0);w=np.repeat(original_w[None,start:],n,axis=0)
  low=base.breadth.iloc[start:].lt(.7).to_numpy()
  for k,l in enumerate(levels):w[k,low,:]*=l
  result=simulate(np.ascontiguousarray(ids),np.ascontiguousarray(w),entries,ends,modes,commission,minimum,mark[offset:],opening[offset:],closing[offset:],split[offset:],rounding[offset:],div[offset:],spay,
   np.full((n,len(base)-start),500.),np.ones(n,dtype=np.int32),np.ones((n,len(base)-start,len(codes)),dtype=np.float32),np.zeros(n))
  metrics=risk_metrics(*result[:5],dates[offset:],ends,rf[offset:],market[offset:])
  for k,l in enumerate(levels):
   row=metrics.iloc[k].to_dict();row.update(test=test,low_exposure=l,start=str(dates[offset].date()),end=str(dates[offset+ends[k]].date()));rows.append(row)
   if test=='full':navs[str(l)]=pd.Series(result[0][k,:ends[k]+1],index=dates[offset:offset+ends[k]+1])
 resultdf=pd.DataFrame(rows);resultdf.to_csv(OUT/'metrics.csv',index=False);pd.DataFrame(navs).to_parquet(OUT/'daily_nav.parquet')
 reference=pd.read_parquet(ROOT/'research/results/research_etf_passive_filter_results/full_nav.parquet')['10000_standard_passive_500'].dropna()
 assert np.allclose(navs['1.0'].reindex(reference.index),reference,atol=1e-7)
 assert hashes()==before
 (OUT/'checks.json').write_text(json.dumps(dict(full_exposure_daily_parity=True,live_unchanged=True,accounts=len(rows)),indent=2),encoding='utf-8')
 lines=['# 低广度整体仓位：固定档位账户回测','','固定比较100%、75%、50%、0%，高广度分支原样；低广度其余为不计息现金。小额被动500元过滤作为共同基准，不选择本轮最佳档位写入实盘。每个区间重新投入1万元，无虚构前期持仓。',
 '', '双边佣金万五、最低5元，ETF印花税0、100份整手，现金约束、已核验分红拆并、终点清仓。交易为原月初收盘，未额外添加滑点。无风险收益沿用中国1年期国债历史收益率；现金自身不计息，因此有机会成本。',
 '', '| 区间 | 低广度仓位 | 净收益 | 年化 | 波动率 | 夏普 | 年化α | β | 最大回撤 | 费用 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in resultdf.to_dict('records'):
  lines.append(f'| {r["test"]} | {r["low_exposure"]:.0%} | {r["net_return"]:.2%} | {r["cagr"]:.2%} | {r["volatility"]:.2%} | {r["sharpe"]:.3f} | {r["alpha"]:.2%} | {r["beta"]:.3f} | {r["max_drawdown"]:.2%} | {r["fees"]:.1f} |')
 lines+=['','完整metrics.csv保存账户引擎原有全部指标，包括回撤修复、换手和调仓；以列名为准。年度结束在下一年首个执行日，2026及6月起终点均2026-11-02；不能与到11-12的旧个人区间混比。短区间年化仅作算术展示。',
 '', '100%仓位每日净值与已核验被动过滤基准一致。候选共享旧历史、没有独立样本外；少仓降低市场参与也会错过反弹，不能将较低β产生的变化都叫选行业能力。没有对阈值或档位择优调参，未完成扩容池及成本压力，不立即替换原策略。']
 (OUT/'仓位回测.md').write_text('\n'.join(lines),encoding='utf-8');print(resultdf.to_string(index=False))
if __name__=='__main__':main()
