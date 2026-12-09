
# Shared project locations and imports, independent of the script folder.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_root = getattr(_layout_sys.modules.get('project_paths'), 'ROOT', None)
if _layout_root is None:
    _layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '_generated.py')).resolve()
    _layout_root = next(p for p in _layout_file.parents if (p / 'project_paths.py').is_file())
if str(_layout_root) not in _layout_sys.path:
    _layout_sys.path.insert(0, str(_layout_root))
from project_paths import ROOT as PROJECT_ROOT, source_path

from pathlib import Path
import numpy as np
import pandas as pd
from research_context import hac
from research_monthly_peer_turnover import peer_features

Q=PROJECT_ROOT/'research/results/research_monthly_peer_turnover_results'
ROOT=PROJECT_ROOT

def main():
    # Recompute historical features with all later observations removed.
    p=pd.read_parquet(ROOT/'data/prices.parquet');b=pd.read_parquet(ROOT/'data/daily_basic.parquet')
    d={'adj_close':p.pivot(index='date',columns='code',values='adj_close'),
       'turn':b.pivot(index='date',columns='code',values='turnover_rate')}
    full=peer_features(d);cut=pd.Timestamp('2021-12-31');prefix=peer_features({k:v.loc[:cut] for k,v in d.items()})
    for name in full:np.testing.assert_allclose(full[name].loc[cut].sort_index(),prefix[name].loc[cut].sort_index(),equal_nan=True)
    z=pd.read_parquet(Q/'scored_panel.parquet')
    assert (z.relative_up_frequency+z.relative_down_frequency<=z.idiosyncratic_frequency+1e-10).all()
    a=pd.read_csv(Q/'monthly_returns.csv',parse_dates=['entry']);a=a[a.roundtrip_bps.eq(20)].pivot(index='entry',columns='strategy',values='return')
    extra=[]
    for name,other in [('selected_full_ridge','selected_low_turn'),('selected_full_ridge','selected_industry_all')]:
        diff=a[name]-a[other];v=diff.to_numpy();rng=np.random.default_rng(42)
        boot=[v[((rng.integers(0,len(v),int(np.ceil(len(v)/6)))[:,None]+np.arange(6))%len(v)).ravel()[:len(v)]].mean() for _ in range(2000)]
        lo,hi=np.quantile(boot,[.025,.975]);extra.append([name,other,diff.mean(),hac(diff,lag=3),lo,hi])
    pd.DataFrame(extra,columns=['strategy','benchmark','mean_monthly_active','hac_t','ci_low','ci_high']).to_csv(Q/'additional_comparisons.csv',index=False)
    # Temporal stability and the prevalence of ties are diagnostics, not new rules.
    a.groupby(a.index.year).apply(lambda g:(g.selected_full_ridge-g.selected_base_ridge).mean()).to_csv(Q/'yearly_model_increment.csv')
    dist=z.groupby('signal')[['idiosyncratic_frequency','common_frequency','relative_up_frequency','relative_down_frequency']].agg(['mean',lambda v:v.eq(0).mean()])
    dist.to_csv(Q/'event_distribution.csv')
    s=pd.read_csv(Q/'summary.csv');s=s[s.roundtrip_bps.eq(20)].set_index('strategy')
    labels={'selected_industry_all':'同样行业、行业内全部等权','selected_low_turn':'低换手选股',
      'selected_idiosyncratic':'个股独立放量频率高','selected_common':'行业共同放量频率高',
      'selected_relative_up':'放量相对上涨频率倾向','selected_relative_down':'放量相对下跌频率倾向',
      'selected_base_ridge':'基础模型＋自身异常频率','selected_anomaly_ridge':'再加同行相对换手信息',
      'selected_full_ridge':'再加放量后的相对涨跌'}
    table='\n'.join(f'|{label}|{s.at[key,"cagr"]:.2%}|{s.at[key,"max_drawdown"]:.2%}|' for key,label in labels.items())
    text=f'''# 月抛个股：异常换手与行业相对异常

这次出现了值得继续核验的模型增量，但还不能认定策略拥有稳定超额收益。行业相对量价模型比旧基础模型好，仍未超过低换手对照。

## 样本与交易

2020年1月至2026年9月，共81个月、{len(z):,}个候选股票月；历史沪深300成分池，沿用严格早于信号日的成分快照。数据截至2026年10月21日，不包含未完成的10月持仓月。月末信号，下月首日开盘买、月末收盘卖。沿用每月5个低波动行业，每行业4股、各5%，行业配置完全一致。同行指标来自当日历史成分样本，最低4个有效同行，排除个股自身。行业代理并非行业全部上市公司。

买不进时留现金，卖出受阻时延期并保留占用资金。基础费用情景为买入5、卖出15基点，另有0和30基点敏感性情景；这些并非精确历史税费重建。不按缺失的未来收益筛掉候选股票，保留30条未来标签缺失记录。

## 因子定义

自身异常换手=当日换手率÷此前20日平均换手率；大于等于1.5算自身放量。同行异常=其他同行异常换手的几何平均。

- 独立放量：自身放量，并且自身异常换手÷同行异常大于等于1.5。
- 共同放量：自身放量，并且同行异常也大于等于1.5。两种事件可能重叠，不是互斥分类。
- 相对涨跌：事件当日个股复权收益减去同行平均收益，区分相对上涨和相对下跌。
- 频率：最近20个交易日事件数÷20，要求20天均有有效指标，缺失不当作零。

“异常减去行业中位数后在同行内排序”不会改变原有排序。本研究通过每天不同的同行背景、事件阈值和之后的滚动频率，提取不同信息。所有因子仅用信号日及之前数据。量价无法证明主力拉升或洗盘。

## 同口径净值结果

|方法|年化收益|最大回撤|
|---|---:|---:|
{table}

这里的年化收益是含上述费用的账户结果，采用日历年计算；不是相对指数的年化超额。同行排序相关性IC也是另一种统计量，不能当作账户收益。

基础模型含波动、换手水平、前期收益、自身异常和异常频率；第二层加同行相对异常、独立及共同放量频率；第三层加事件相对涨跌频率。模型为岭回归（线性机器学习），固定alpha=100，每年仅用该年首次信号前已经结束的持仓月训练，至少36个月。输入在当月行业内转为百分位，目标为下月收益减同行平均收益。模型按预测值选股；简单规则只按预先定义的数值排序。

## 如何解读

完整模型相对基础模型，月均收益差约+0.298个百分点，HAC t=2.74，六个月分块自助法95%区间约[+0.072,+0.525]个百分点。这是未经多重比较校正的探索结果，且历史已被多次研究，不是全新留出样本。

完整模型相对同样行业全部等权仅月均约+0.165个百分点，t=1.03，区间跨零；相对低换手选股也没有优势，具体见additional_comparisons.csv。改善一个较弱模型不足以确认可交易优势。

单因子层面，独立放量频率的行业内月收益IC约-0.022，相对上涨放量频率约-0.031；方向更接近过度活跃后回吐，而非简单追涨。直接优先买高独立放量频率的股票，账户结果仍弱于行业内全持有。共同放量规则表现也弱，因此不能把行业热度直接理解为买入信号。负相关本身也不证明将规则反向就能赚钱。

## 核验与局限

过去数据截断后重新计算同行指标，2021年末结果一致；事件计数关系、同行减中位数排序不变、训练截止日、资金权重和账户日/月收益对账通过。完整比较在paired_comparisons.csv，逐年效果在yearly_model_increment.csv。

频率有较多零值，同分使用代码排序，简单规则可能受同分处理影响。现有daily_basic尚无流通市值，本轮未控制市值；不能声称独立于规模效应。历史行业映射可能重述，成分月快照并非精确公告时点。停牌、合并换股、退市及最终清算尚未完整复原；部分策略期末约4.6%资金仍对应未卖持仓，不能当成已兑现现金。最小交易单位、冲击成本也尚未完整模拟。

下一步应先补流通市值，检验相对量价信息是否只是规模/低换手的代理；再将模型与低换手在相同控制变量下比较，冻结规则后用新增月份检验。不要据本轮继续搜索最优阈值或立即实盘。
'''
    (Q/'月抛个股行业相对异常换手研究.md').write_text(text,encoding='utf8')
    (Q/'feature_checks.txt').write_text('PASS prefix recomputation 2021-12-31\nPASS directional event counts bounded by independent events\n',encoding='utf8')
    print(pd.DataFrame(extra).to_string(index=False));print(a.groupby(a.index.year).apply(lambda g:(g.selected_full_ridge-g.selected_base_ridge).mean()).to_string())

if __name__=='__main__':main()
