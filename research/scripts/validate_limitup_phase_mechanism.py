"""Strict quote coverage, timing on common cells, and industry contribution checks."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
from research_limitup_phases import OUT,BASE
from research_limitup_leaders import inference

def contrast(z,phase,metric,minimum=2):
    a=z[z.phase.eq(phase)].groupby('date')[metric].agg(['mean','count'])
    b=z[z.phase.ne(phase)].groupby('date')[metric].agg(['mean','count'])
    q=a.join(b,lsuffix='_a',rsuffix='_b',how='inner')
    q=q[q.count_a.ge(minimum)&q.count_b.ge(minimum)]
    return q.mean_a-q.mean_b

def main():
    z=pd.read_parquet(OUT/'phase_panel.parquet');z['row']=z.row.astype(int)
    ci=inference(pd.DatetimeIndex(z.date.unique()).sort_values());rows=[]
    strict=z[z.coverage5.eq(1)]
    for phase in ['new_heat','expanding','fading']:
        for minimum in [2,1]:
            v=contrast(strict,phase,'peer_next5',minimum);lo,hi=ci(v)
            rows.append(dict(test='strict_all_original_peers_quoted',phase=phase,metric='peer_next5',min_sectors=minimum,days=len(v),spread=v.mean(),ci_low=lo,ci_high=hi))
    dist=pd.read_parquet(BASE/'peer_distribution.parquet')[['gap']].rename(columns={'gap':'peer_gap'})
    common=strict.merge(dist,left_on='row',right_index=True,validate='one_to_one').dropna(subset=['peer_today','peer_gap','peer_next5'])
    for phase in ['new_heat','expanding','fading']:
        expected=None
        for metric in ['peer_today','peer_gap','peer_next5']:
            v=contrast(common,phase,metric)
            if expected is None:expected=v.index
            else:assert v.index.equals(expected)
            lo,hi=ci(v);rows.append(dict(test='timing_same_industry_dates',phase=phase,metric=metric,min_sectors=2,days=len(v),spread=v.mean(),ci_low=lo,ci_high=hi))
    result=pd.DataFrame(rows);result.to_csv(OUT/'mechanism_checks.csv',index=False)
    leave=[]
    for sector in sorted(z.sector.unique()):
        for phase in ['new_heat','expanding','fading']:
            v=contrast(z[z.sector.ne(sector)],phase,'peer_next5')
            leave.append(dict(omitted_sector=sector,phase=phase,days=len(v),spread=v.mean()))
    leave=pd.DataFrame(leave);leave.to_csv(OUT/'leave_one_industry.csv',index=False)
    checks=dict(primary_phase_rows=len(z),complete_peer_rows=len(strict),timing_common_rows=len(common),same_industry_date_pairing_asserted=True,industry_exclusions=int(leave.omitted_sector.nunique()),phase_labels_preserved_when_omitting_industry=True)
    (OUT/'mechanism_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    lines=['# 热度阶段：报价、价格时序及行业贡献复核','','本补充没有改阶段定义或调参数，主窗口仍为此前5个市场交易日。严格报价要求信号日原始未涨停同业全部具有完整五日价格；不换股票、不把缺失收益当作零。价格时序使用严格名单与相同的行业/日期，逐阶段断言三条路径的冷热比较日期完全相同。各指标是行业等权均值之差，不是逐股票可相加的收益分解。','','| 检查 | 阶段 | 指标 | 每组最少行业 | 配对日 | 差值 | 95%区间 |','|---|---|---|---:|---:|---:|---|']
    for r in result.itertuples():lines.append(f'| {r.test} | {r.phase} | {r.metric} | {r.min_sectors} | {r.days} | {r.spread:.3%} | [{r.ci_low:.3%}, {r.ci_high:.3%}] |')
    lines+=['','## 逐行业剔除的点估计范围','','这里只剔除某行业的收益观测，保留原池计算的热组与阶段标签；用于检验结果是否依赖某行业贡献，不是剔除行业后重算整个策略池。有效配对日期可能改变，完整结果见leave_one_industry.csv。','','| 阶段 | 剔除次数 | 最低价差 | 最高价差 | 负向次数 |','|---|---:|---:|---:|---:|']
    for phase,g in leave.groupby('phase'):lines.append(f'| {phase} | {len(g)} | {g.spread.min():.3%} | {g.spread.max():.3%} | {int(g.spread.lt(0).sum())} |')
    lines+=['','这些均为同一批历史上的探索性检查，并非独立样本外或因果证据。连续扩散时同日涨幅更高，有部分来自阶段定义本身，不能将其当成新的预测发现。当前涨幅控制后的回归用于检验增量信息，不能证明过度反应或识别资金身份。未建立可交易账户，原ETF执行策略不变。']
    (OUT/'时序与行业贡献复核.md').write_text('\n'.join(lines),encoding='utf-8')
    print(result.round(6).to_string(index=False));print(leave.groupby('phase').spread.agg(['min','max']).round(6).to_string());print(checks)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
