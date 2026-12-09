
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
import json
import numpy as np
import pandas as pd

ROOT=PROJECT_ROOT
Q=ROOT/'research/results/research_monthly_lowturn_pressure_results'
LABEL={'industry_equal':'行业内全部等权','low_turn':'低换手基准','blend75_raw':'75%低换手＋25%下跌放量',
       'blend75_residual':'75%低换手＋25%剔除控制后的下跌放量','screen_raw':'先筛低换手，再按下跌放量选股',
       'screen_residual':'先筛低换手，再按剔除控制后的下跌放量选股','screen_equal':'低换手候选池全部等权'}

def main():
    s=pd.read_csv(Q/'summary.csv');base=s[s.roundtrip_bps.eq(20)].set_index('strategy')
    comp=pd.read_csv(Q/'paired_comparisons.csv');primary=comp[comp.roundtrip_bps.eq(20)&comp.scope.eq('five')&comp.benchmark.eq('low_turn')]
    diag=pd.read_csv(Q/'conditional_ic_summary.csv');diag=diag[diag.period.eq('all')&diag.target.eq('forward_month')]
    h=pd.read_parquet(Q/'planned_holdings.parquet');z=pd.read_parquet(Q/'scored_panel.parquet')
    # Signal exposures describe planned holdings, not realized fills or future returns.
    r=z.groupby(['signal','industry'])[['turn20','downside_pressure','log_size','vol20','ret20']].rank(pct=True)
    r.columns=['rank_'+c for c in r.columns];features=pd.concat([z[['signal','code']],r],axis=1)
    hh=h.merge(features,on=['signal','code'],how='left',validate='many_to_one')
    exposure=[];overlap=[]
    for name,g in hh.groupby('strategy'):
        values=[(g['rank_'+c]*g.weight).sum()/g.signal.nunique() for c in ['turn20','downside_pressure','log_size','vol20','ret20']]
        exposure.append([name]+values)
        scope=name.split('_')[0];benchmark=h[h.strategy.eq(scope+'_low_turn')]
        count=len(g[['signal','code']].merge(benchmark[['signal','code']],on=['signal','code']))
        overlap.append([name,count/len(g)])
    e=pd.DataFrame(exposure,columns=['strategy','turnover_rank','pressure_rank','size_rank','vol_rank','return20_rank'])
    e.to_csv(Q/'planned_exposures.csv',index=False);pd.DataFrame(overlap,columns=['strategy','overlap_vs_low_turn']).to_csv(Q/'holding_overlap.csv',index=False)
    years=pd.read_csv(Q/'yearly_comparisons.csv');leave=pd.read_csv(Q/'leave_one_year.csv')
    annual=[]
    for rule,g in years[years.scope.eq('five')&years.roundtrip_bps.eq(20)&years.benchmark.eq('low_turn')].groupby('rule'):
        l=leave[leave.scope.eq('five')&leave.rule.eq(rule)&leave.roundtrip_bps.eq(20)&leave.benchmark.eq('low_turn')]
        annual.append([rule,int(g.mean_active.gt(0).sum()),len(g),l.mean_active.min(),l.mean_active.max()])
    annual=pd.DataFrame(annual,columns=['rule','positive_years','years','leave_year_mean_min','leave_year_mean_max']);annual.to_csv(Q/'year_stability.csv',index=False)
    daily=pd.read_parquet(Q/'daily_ledger.parquet');stresses=[]
    for name,g in daily[daily.roundtrip_bps.eq(20)].groupby('strategy'):
        last=g.iloc[-1];years_span=(g.date.iloc[-1]-g.date.iloc[0]).days/365.25
        cash_only=last.wealth*last.cash_weight
        stresses.append([name,1-last.cash_weight,last.wealth,cash_only,cash_only**(1/years_span)-1])
    pd.DataFrame(stresses,columns=['strategy','terminal_invested_fraction','marked_wealth','cash_only_wealth','cash_only_terminal_cagr']).to_csv(Q/'terminal_writeoff_stress.csv',index=False)
    p=pd.read_csv(Q/'screening_pools.csv');pools=p.groupby('scope').selection_possible.mean()
    rows='\n'.join(f'|{LABEL[rule]}|{base.at["five_"+rule,"cagr"]:.2%}|{base.at["five_"+rule,"max_drawdown"]:.2%}|' for rule in LABEL)
    increments='\n'.join(f'|{LABEL[r.rule]}|{r.mean_monthly_active*100:+.3f}|{r.hac_t:.2f}|[{r.ci_low*100:+.3f}, {r.ci_high*100:+.3f}]|' for r in primary.itertuples())
    ic='\n'.join(f'|{"全部候选行业" if r.scope=="all" else "原五个行业"}|{"低换手半组" if r.turn_group=="low" else "高换手半组"}|{r.mean_partial_ic:+.4f}|{r.partial_hac_t:.2f}|' for r in diag.itertuples())
    other='\n'.join(f'|{LABEL[rule]}|{base.at["all_"+rule,"cagr"]:.2%}|' for rule in LABEL)
    stability='\n'.join(f'|{LABEL[r.rule]}|{r.positive_years}/{r.years}|[{r.leave_year_mean_min*100:+.3f}, {r.leave_year_mean_max*100:+.3f}]|' for r in annual.itertuples())
    audit=json.loads((Q/'audit.json').read_text(encoding='utf8'))
    report=f'''# 低换手股票内部，下跌放量是否改善选股

本轮没有支持把下跌放量因子加入原五行业的低换手策略。四种固定加法均低于低换手基准；逐次剔除任意一年后平均增量仍为负。它仍可保留为独立候选因子，但不应依据这一段历史继续微调权重寻优。

## 研究范围与固定规则

沿用上一轮相同候选池、行业选择和下跌放量强度定义，主检验始终为五个既定低波行业、各四只股票、行业各20%、个股各5%。不搜索行业、窗口、阈值和权重。

本轮跨度2020年1月至2026年9月，81个日历持仓月，其中78个有新调仓信号、21,092个股票月。2020年3月、2021年9月和2022年8月因部分固定行业候选不足四只不新增买入；可用资金留现金，未卖持仓保留。因此本轮收益统计明确包含全部81个日历月，IC只统计78个信号月。与上一轮相同低换手基准的计划持仓与年化收益已经精确复现。

信号月末形成，下月首日开盘买入、月底收盘卖出；每轮20基点费用情景为买入5、卖出15基点，另存0和30基点。涨停买不进留现金，卖出受限延期，沿用原资金占用逻辑。

下跌放量强度 = 最近20日 mean[max(log(当日换手/此前20日均值),0) × max(−相对同行日收益/此前20日相对收益标准差,0)]。同行收益排除个股自身，至少四个有效同行。

本轮预先固定四种加法：

- 小幅叠加：低换手排名得分占75%，下跌放量排名得分占25%。分别测试原因子和剔除控制变量后的因子。
- 两步筛选：先在每个行业保留换手最低的ceil(n/2)只，至少保留计划买入的k只；再按下跌放量选k只。主检验k=4，全部行业辅助检验k=2。同样分别测试原因子和剔除控制后的因子。

控制变量包括流通市值、换手水平、波动、前5/20日涨跌、自身异常换手和频率，以及一般下跌强度。只用当前信号特征做行业去均值和横截面回归，不用未来收益估计组合分数。选股结果在遮蔽所有未来标签后保持完全一致。本轮无新增收益预测机器学习模型。

## 条件相关性

诊断时在每个行业按换手分为低、高两组，低组为floor(n/2)只，再在组内行业去均值及控制变量残差化。它回答“因子在低换手股票内部是否有信息”，不直接回答集中买入少数股票是否盈利。此诊断分组与因买入数量限制而扩展的实际候选池不同。

|行业范围|换手分组|控制后月收益排名IC|HAC t|
|---|---|---:|---:|
{ic}

全部候选行业里，低换手组仍有正向IC，但没有显示强于高换手组；两组IC差的t约−0.84。原五个行业里低换手组t仅约0.44，证据弱。不能据此声称低换手与下跌放量有特别的协同增益，也不能因高组点估计较高就改成追逐高换手。

## 原五个行业的账户结果

|规则|含费用日历年化收益|最大回撤|
|---|---:|---:|
{rows}

下表均相对相同的低换手基准，收益差为算术月均差，并非两个年化收益相减。

|规则|月均收益差（百分点）|HAC t|六个月分块95%区间（百分点）|
|---|---:|---:|---:|
{increments}

四个主要规则的局部BH校正在paired_comparisons.csv；它不覆盖之前多轮探索。行业内低换手候选池全部等权是筛选效果对照，不保证每月20只；四个主要规则与低换手基准均为20只。

## 跨年与候选空间

|规则|月均超额为正的年份|每次剔除一年后的月均超额范围（百分点）|
|---|---:|---:|
{stability}

原五行业里只有{pools['five']:.1%}的行业月在筛低换手后还剩多于四个候选，其余情况下第二次排序无法换股。这限制了两步筛选的作用。全部行业辅助检验该比例为{pools['all']:.1%}，但每行业买两只，组合结构和分散度不同，不能直接与五行业年化比较。

相对原低换手持仓的重合度见holding_overlap.csv；计划换手、市值和波动暴露见planned_exposures.csv。它们是信号时计划暴露，不是实际成交后的风险暴露。

原五行业里，低换手基准的计划持仓换手百分位平均约24.3%；两步筛选后的下跌放量方案约33.1%，控制后方案约32.7%。筛过低换手不等于维持了基准的低换手程度；增加另一个排序条件会同时改变原有暴露。这是组合构成变化，不能单凭它断言收益下降的因果来源。

## 全部候选行业的辅助账户

|规则|含费用日历年化收益|
|---|---:|
{other}

行业各等权、每行业两只，另有行业内全持有及低换手候选池全持有对照。没有通过事后选择某个行业提高结果。此表只验证行业范围改变后的敏感性，不取代主检验。

## 审计与限制

通过未来标签遮蔽、资金权重、旧基准持仓和年化精确复现、日/月净值对账，以及seed42固定同分优先级核验。所有账户均为多头股票加现金，不是市场中性账户。完整费用及同分结果见summary.csv、tie_sensitivity.csv。

这是在已多次研究过的历史上进一步检验，不是新的样本外结果。历史成分与行业映射可能重述；停牌、合并换股、退市清算、最小手数和冲击成本尚未完整解决；期末未卖持仓仍在terminal_audit.csv中披露。绝对年化收益不应理解为相对指数超额或可兑现的现金收益。
'''
    report+='''
另将期末全部未卖持仓价值一次性记为零，生成terminal_writeoff_stress.csv；这是极端损失敏感性情景，不代表真实清算损失，也不修复历史企业行为。在全部行业辅助方案中，不同策略未卖持仓比例不同，更不能把小幅年化差视为已兑现优势。

## 当前处理

保留原低换手基准，不把这四种下跌放量加法升级为策略。下一阶段若继续研究该因子，应把它作为独立的行业内量价信号检验；需要新增验证数据或预先固定的可检验假设，而不是在同一历史段不断调整比例和筛选阈值。本轮全部行业的控制后小幅叠加虽有较高年化点估计，但相对低换手月均差的t仅0.62、区间跨零，尚不足以改变决定。
'''
    (Q/'低换手内部的下跌放量检验.md').write_text(report,encoding='utf8')
    plot()
    print(primary.to_string(index=False));print(annual.to_string(index=False))

def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    if 'Microsoft YaHei' in {f.name for f in font_manager.fontManager.ttflist}:plt.rcParams['font.family']='Microsoft YaHei'
    plt.rcParams['axes.unicode_minus']=False
    a=pd.read_parquet(Q/'daily_ledger.parquet');a=a[a.roundtrip_bps.eq(20)]
    fig,ax=plt.subplots(figsize=(10,5))
    for rule in ['low_turn','blend75_raw','blend75_residual','screen_raw','screen_residual']:
        g=a[a.strategy.eq('five_'+rule)];ax.plot(g.date,g.wealth,label=LABEL[rule],lw=1.3)
    ax.set_title('低换手内部的下跌放量检验｜五个固定行业、每轮20基点费用');ax.set_ylabel('账户净值');ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.text(.08,.015,'已探索历史；包含三个不新增买入月份。企业行为及交易执行仍存在研究限制。',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,1));fig.savefig(Q/'lowturn_pressure.png',dpi=150);plt.close(fig)

if __name__=='__main__':main()
