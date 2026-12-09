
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
from research_weekly_stocks import load,simulate,metrics
from research_corporate_action_audit import nonparticipation,tail
from research_monthly_event_repair import diagnostics
from research_context import hac

ROOT=PROJECT_ROOT
Q=ROOT/'research/results/research_monthly_event_repair_results'
LABEL={'low_turn':'低换手基准','industry_equal':'行业内全部等权','repair_priority':'优先相对修复，再按低换手排序',
       'avoid_weak':'回避确认继续走弱，再按低换手排序','event_only':'独立相对修复事件组合',
       'event_exposure_equal':'相同计划行业/现金权重的等权对照','event_exposure_lowturn':'相同计划行业/现金权重的低换手对照'}

def main():
    z=pd.read_parquet(Q/'scored_panel.parquet');h=pd.read_parquet(Q/'planned_holdings.parquet')
    diagnostics(z)
    s=pd.read_csv(Q/'summary.csv');s=s[s.roundtrip_bps.eq(20)].set_index('strategy')
    comp=pd.read_csv(Q/'paired_comparisons.csv');comp=comp[comp.roundtrip_bps.eq(20)]
    coverage=pd.read_csv(Q/'event_coverage.csv',parse_dates=['signal'])
    status=z.groupby('event_status').size().rename('stock_months');status.to_csv(Q/'status_distribution.csv')
    group=pd.read_csv(Q/'event_group_summary.csv');group=group[group.target.eq('forward_month')]
    diag=pd.read_csv(Q/'conditional_ic_summary.csv');diag=diag[diag.target.eq('forward_month')]
    # Holdings overlap and yearly omission checks are not parameter selection.
    base=h[h.strategy.eq('low_turn')];overlap=[]
    for name in ['repair_priority','avoid_weak']:
        a=h[h.strategy.eq(name)];shared=len(a[['signal','code']].merge(base[['signal','code']],on=['signal','code']))
        overlap.append([name,shared/len(a)])
    pd.DataFrame(overlap,columns=['strategy','overlap_vs_lowturn']).to_csv(Q/'holding_overlap.csv',index=False)
    m=pd.read_csv(Q/'monthly_returns.csv',parse_dates=['month_end']);m=m[m.roundtrip_bps.eq(20)].pivot(index='month_end',columns='strategy',values='return')
    leave=[]
    for name,bench in [('repair_priority','low_turn'),('avoid_weak','low_turn'),('event_only','event_exposure_equal'),('event_only','event_exposure_lowturn')]:
        diff=m[name]-m[bench]
        for year in sorted(diff.index.year.unique()):
            a=diff[diff.index.year!=year];leave.append([name,bench,year,a.mean(),hac(a,lag=3)])
    pd.DataFrame(leave,columns=['strategy','benchmark','omitted_year','mean_active','hac_t']).to_csv(Q/'leave_one_year.csv',index=False)
    # Known merger settlement is only a valuation/execution sensitivity, never a new October signal.
    d,dates,_=load();fixed,rights=nonparticipation(d)
    empty=h.iloc[:0].copy();cash,_=simulate(fixed,dates,empty,0,0,simulation_start='2020-01-02',simulation_end='2020-01-06')
    assert len(cash)==3 and cash.wealth.eq(1).all() and cash.positions.eq(0).all()
    daily=pd.read_parquet(Q/'daily_ledger.parquet');tail_rows=[]
    for name in LABEL:
        ledger=daily[daily.strategy.eq(name)&daily.roundtrip_bps.eq(20)].drop(columns=['strategy','roundtrip_bps'])
        trades=pd.read_parquet(Q/f'trades_{name}.parquet')
        extension,events,conversion=tail(fixed,ledger,trades,.0005,.0015)
        full=pd.concat([ledger,extension],ignore_index=True);full=full[full.date.le('2026-10-30')]
        tail_rows.append([name]+metrics(full))
    tails=pd.DataFrame(tail_rows,columns=['strategy','cagr','annual_vol','max_drawdown','wealth']);tails.to_csv(Q/'known_settlement_tail.csv',index=False)
    terminal=daily.groupby('strategy').tail(1);stress=[]
    for r in terminal.itertuples():
        a=daily[daily.strategy.eq(r.strategy)];years=(a.date.iloc[-1]-a.date.iloc[0]).days/365.25
        cash=r.wealth*r.cash_weight;stress.append([r.strategy,1-r.cash_weight,cash,cash**(1/years)-1])
    pd.DataFrame(stress,columns=['strategy','terminal_unsold_fraction','cash_only_terminal_wealth','cash_only_terminal_cagr']).to_csv(Q/'terminal_writeoff_stress.csv',index=False)
    audit=json.loads((Q/'audit.json').read_text(encoding='utf8'))
    audit['checks']+=['explicit common calendar with empty cash-only account','conditional IC requires n minus industry count >= controls plus12; t withheld under24 months']
    audit['conditional_month_coverage']=diag[['scope','months']].to_dict('records')
    (Q/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
    table='\n'.join(f'|{LABEL[name]}|{s.at[name,"cagr"]:.2%}|{s.at[name,"max_drawdown"]:.2%}|' for name in ['low_turn','industry_equal','repair_priority','avoid_weak'])
    independent='\n'.join(f'|{LABEL[name]}|{s.at[name,"cagr"]:.2%}|{s.at[name,"max_drawdown"]:.2%}|{s.at[name,"mean_cash_weight"]:.1%}|' for name in ['event_only','event_exposure_equal','event_exposure_lowturn'])
    increments='\n'.join(f'|{LABEL[r.strategy]}|{LABEL[r.benchmark]}|{r.mean_active*100:+.3f}|{r.hac_t:.2f}|[{r.ci_low*100:+.3f}, {r.ci_high*100:+.3f}]|' for r in comp.itertuples())
    groups='\n'.join(f'|{"全部候选行业" if r.scope=="all" else "原五行业"}|{r.status}|{r.months}|{r.mean_gross_industry_excess*100:+.3f}|{r.hac_t:.2f}|' for r in group.itertuples())
    corrected=tails.set_index('strategy')
    text=f'''# 异常换手后的相对修复：固定月频检验

本轮没有支持“放量下跌后，优先买入已经相对修复的股票”。优先修复方案落后于低换手基准；回避确认继续走弱的方案只有很小改善，统计证据不足。相对修复事件独立组合也未超过相同计划行业/现金配置的对照。保留低换手基准，不升级规则。

## 规则与数据

沿用同一历史沪深300候选池、21,092个股票月，2020年1月至2026年9月共81个日历月，其中78个有新调仓信号。固定旧五个低波动行业、月末信号，下月首日开盘买入，月末收盘卖出。

事件定义：当日换手率÷此前20日平均换手率≥1.5，取月末最近20个交易日内最后一次事件。若最近事件距月末不足五个交易日，标为unconfirmed，不用更老的事件代替。只用事件后已经发生的五个市场交易日，计算个股相对排除自身同行的累计收益，最低四个有效同行；事件至第五日行业映射须一致、价格信息完整。

事件当天相对同行下跌、随后五日相对累计收益为正，标为down_repair；随后五日非正，标为down_weak。“相对修复”不要求收复事件当天全部跌幅，不等于绝对价格上涨或识别主力行为。none代表没有事件；up_continue、up_fade分别记录上涨事件后的相对延续和回落。

窗口、阈值、方向、排序规则均在运行前固定于fixed_rules.json，没有根据结果寻找更好参数。没有新增收益预测机器学习模型。

## 两个主要组合检验

优先修复：先排down_repair股票，再按低换手排，同一行业不足四只时以其余股票的低换手次序补齐。

回避走弱：先排除down_weak，再按低换手排；不足四只时以被排除股票的低换手次序补齐。两者与基准都是每行业四只、各5%、每行业20%。这不是完全禁止持有走弱股票，补齐规则预先固定。

|方案|每轮20基点费用后的年化收益|最大回撤|
|---|---:|---:|
{table}

年化为日历年绝对收益，不是相对指数超额。费用情景买入5、卖出15基点；另有0、30基点。已保留宁波银行已知配股的不认购修正。相同行业内全持有基准因此与旧复权账户有极小差异，低换手基准财富已精确复现。

回避走弱年化8.25%对比低换手8.17%，改善仅约0.09个百分点/年；月均收益差约+0.010个百分点、t=0.16，区间跨零。最大回撤改善约1.4个百分点也不足以确认新规则有效。优先修复月均相对基准约−0.113个百分点，2021年至2026年的逐年月均增量均为负。

## 独立事件组合及相同计划仓位的对照

每行业只选down_repair股票，按已发生的五日相对修复幅度从高到低取最多四只，每只计划5%；缺少事件的份额留现金。不强制混入低换手股票。

两个对照逐月逐行业使用完全相同的计划股票权重总额，分别配置该行业所有候选股票或原低换手四股，其余现金相同。实际成交失败与未卖持仓可能使实际仓位略有差异。这些账户都只做多，并非市场中性。

|方案|年化收益|最大回撤|日均现金比例|
|---|---:|---:|---:|
{independent}

独立事件组合约74%资金平均在现金中，不能与满仓基准直接比较年化判断选股好坏。它落后于两个相同计划仓位对照，尤其相对低换手对照月均约−0.175个百分点、t=−2.59；结果仍属于多次探索过的历史。

## 配对收益差

|策略|对照|月均收益差（百分点）|HAC t|六个月分块95%区间（百分点）|
|---|---|---:|---:|---:|
{increments}

逐年、逐次剔除一年和费用敏感性已全部保存，不按最好结果选规则。同一段历史经历过多轮研究，这些区间未校正整个研究过程的多重比较，不能当成新样本外证明。

## 全部事件状态诊断

下表是每月事件组的毛收益减相同行业候选平均收益，再跨月份平均；缺少状态的月份不补零，因此各组有效月份不同。这是描述性端点收益，不是实际账户，也没有处理其全部成交成本。

|范围|事件状态|有效月份|月均行业相对毛收益（百分点）|HAC t|
|---|---|---:|---:|---:|
{groups}

上涨事件后继续相对走强的组出现较好点估计，但这是同时查看多个状态后得到的探索线索；没有据此追加选股规则或宣布它有效。不能因本轮下跌修复不佳，就在同一段历史改挑最好看的状态。

连续修复幅度与下月收益的独立关联，控制市值、波动、换手、前5/20日涨跌、事件跌幅、事件年龄和异常强度后，没有形成充分证据。为避免小样本残差相关失真，要求样本数减行业数至少大于控制变量数加12；少于24个有效月份不报告HAC t。全行业有64个有效月，原五行业仅6个，原五行业的局部数值不适合据此推断。

## 已知企业行为与期末持仓

主表统一截至9月底，保留当时尚未退出的信达证券权益。另按上一轮核验的换股与10月收盘规则生成known_settlement_tail.csv：低换手延至10月30日年化约{corrected.at['low_turn','cagr']:.2%}，回避走弱约{corrected.at['avoid_weak','cagr']:.2%}。10月不新选股，仅结算9月遗留持仓，不能当作新验证月，也不能与9月底的年化直接混比。

其他企业行为、历史时点映射、整手和冲击成本仍未全面修复。期末未卖持仓、全部记零的极端敏感性、成交失败日志均已披露。

## 核验与决定

通过过去截断事件重建、较新未确认事件不得被旧事件替代、确认修复的合成检查、未来标签遮蔽、共同日历及全现金空仓月份检查、计划行业/现金权重对齐、基准财富复现和日/月净值对账。所有未来标签缺失候选仍保留，未因其未来不能卖而事后删股。

当前不采用优先相对修复，也不因回避走弱的微小改善替换基准。停止调整本事件窗口和权重；后续若继续，优先用独立历史股票池或冻结后的新增数据验证，避免在同一历史里不断改写成功条件。
'''
    (Q/'异常换手后相对修复检验.md').write_text(text,encoding='utf8')
    plot()
    print('Report complete; coverage',diag[['scope','months']].to_dict('records'))

def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    if 'Microsoft YaHei' in {f.name for f in font_manager.fontManager.ttflist}:plt.rcParams['font.family']='Microsoft YaHei'
    plt.rcParams['axes.unicode_minus']=False
    a=pd.read_parquet(Q/'daily_ledger.parquet');a=a[a.roundtrip_bps.eq(20)]
    fig,axes=plt.subplots(2,1,figsize=(10,8),sharex=True)
    for ax,names,title in [(axes[0],['low_turn','repair_priority','avoid_weak'],'原五行业：两条固定规则对比低换手'),
                          (axes[1],['event_only','event_exposure_equal','event_exposure_lowturn'],'独立修复事件：相同计划行业和现金配置')]:
        for name in names:
            g=a[a.strategy.eq(name)];ax.plot(g.date,g.wealth,label=LABEL[name],lw=1.3)
        ax.set_title(title);ax.set_ylabel('账户净值');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('异常换手后相对修复检验｜每轮20基点费用情景')
    fig.text(.08,.012,'同一已探索历史；截至2026年9月。现金较多的事件组合只与对应配置对照比较。',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.96));fig.savefig(Q/'event_repair.png',dpi=150);plt.close(fig)

if __name__=='__main__':main()
