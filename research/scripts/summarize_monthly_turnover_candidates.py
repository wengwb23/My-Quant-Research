"""Audits, matched incremental comparisons and a human-readable research report."""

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
from research_context import hac
from research_monthly_turnover_candidates import candidates,NEW
from research_weekly_stocks import load,simulate,metrics

ROOT=PROJECT_ROOT
Q=ROOT/'research/results/research_monthly_turnover_candidates_results'
LABELS={'quiet_surge':'低换手背景的偶发放量','cooling':'近期缩量',
        'signed_pressure':'放量相对涨跌强度','price_stall':'放量但价格变化小',
        'downside_pressure':'下跌放量强度','rare_surge':'长期少放量后的首次活跃'}

def bootstrap(diff):
    v=diff.to_numpy();rng=np.random.default_rng(42);n=len(v)
    means=[v[((rng.integers(0,n,int(np.ceil(n/6)))[:,None]+np.arange(6))%n).ravel()[:n]].mean() for _ in range(2000)]
    return np.quantile(means,[.025,.975])

def main():
    d,dates,_=load();f=candidates(d);cut=pd.Timestamp('2021-12-31')
    prefix=candidates({k:v.loc[:cut] for k,v in d.items()})
    for name in f:np.testing.assert_allclose(f[name].loc[cut].sort_index(),prefix[name].loc[cut].sort_index(),equal_nan=True)
    c=pd.read_csv(Q/'monthly_returns.csv',parse_dates=['entry']);rows=[];yearly=[]
    for cost,b in c.groupby('roundtrip_bps'):
        a=b.pivot(index='entry',columns='strategy',values='return')
        pairs=[(name,'selected_low_turn') for name in a.columns if name.startswith('selected_') and name not in ['selected_low_turn','selected_industry_all']]
        pairs += [('selected_base_ridge','selected_previous_ridge'),('selected_full_ridge','selected_base_ridge')]
        for name,benchmark in pairs:
            diff=a[name]-a[benchmark];lo,hi=bootstrap(diff)
            rows.append([name,benchmark,cost,len(diff),diff.mean(),hac(diff,lag=3),lo,hi])
            for year,g in diff.groupby(diff.index.year):yearly.append([name,benchmark,cost,year,len(g),g.mean()])
    comp=pd.DataFrame(rows,columns=['strategy','benchmark','roundtrip_bps','months','mean_monthly_active','hac_t','ci_low','ci_high'])
    comp.to_csv(Q/'incremental_comparisons.csv',index=False)
    pd.DataFrame(yearly,columns=['strategy','benchmark','roundtrip_bps','year','months','mean_monthly_active']).to_csv(Q/'incremental_by_year.csv',index=False)
    z=pd.read_parquet(Q/'scored_panel.parquet');h=pd.read_parquet(Q/'planned_holdings.parquet')
    # Fixed alternative tie priority; never choose whichever result performs better.
    rng=np.random.default_rng(42);codes=sorted(z.code.unique());priority=dict(zip(codes,rng.permutation(len(codes))))
    tie_rows=[]
    for rule in ['low_turn']+['blend_'+name for name in NEW]:
        strategy='selected_'+rule;orig=h[h.strategy.eq(strategy)];plan=[]
        for (entry,ind),g in orig.groupby(['entry','industry']):
            b=z[z.entry.eq(entry)&z.industry.eq(ind)].copy();b['priority']=b.code.map(priority)
            selected=b.sort_values([rule,'priority'],ascending=[False,True]).head(4)
            for r in selected.itertuples():plan.append([r.code,r.entry,r.exit,.05])
        alt=pd.DataFrame(plan,columns=['code','entry','exit','weight'])
        ledger,_=simulate(d,dates,alt,.0005,.0015)
        overlap=len(orig[['entry','code']].merge(alt[['entry','code']],on=['entry','code']))/len(orig)
        tie_rows.append([strategy,overlap]+metrics(ledger))
    ties=pd.DataFrame(tie_rows,columns=['strategy','holding_overlap','cagr','annual_vol','max_drawdown','wealth']);ties.to_csv(Q/'tie_sensitivity.csv',index=False)
    audit=json.loads((Q/'audit.json').read_text(encoding='utf8'))
    audit['checks']=['candidate prefix invariance at2021-12-31','first-year future-label redaction','annual completed-label training cutoff',
         'fixed previous industry choices','100% allocation, each selected industry20%','daily/monthly wealth reconciliation','fixed-seed alternative tie ordering']
    (Q/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
    s=pd.read_csv(Q/'summary.csv');s=s[s.roundtrip_bps.eq(20)].set_index('strategy')
    fs=pd.read_csv(Q/'factor_summary.csv');fs=fs[fs.period.eq('all')].set_index('factor')
    names={'selected_industry_all':'相同行业内全部等权','selected_low_turn':'低换手对照',
           'selected_previous_ridge':'上一轮完整模型（同候选池）','selected_base_ridge':'上一轮模型＋流通市值',
           'selected_anomaly_ridge':'再加偶发放量、缩量','selected_full_ridge':'再加全部六类新因子'}
    for f in NEW:names['selected_blend_'+f]='低换手＋'+LABELS[f]
    table='\n'.join(f'|{label}|{s.at[key,"cagr"]:.2%}|{s.at[key,"max_drawdown"]:.2%}|' for key,label in names.items())
    ictable='\n'.join(f'|{LABELS[f]}|{fs.at[f,"mean_ic"]:.3f}|{fs.at[f,"partial_ic"]:.3f}|{fs.at[f,"partial_hac_t"]:.2f}|{fs.at[f,"bh_q"]:.3f}|' for f in NEW)
    cc=comp[comp.roundtrip_bps.eq(20)]
    comparison='\n'.join(f'|{names.get(r.strategy,r.strategy)}|{names.get(r.benchmark,r.benchmark)}|{r.mean_monthly_active*100:+.3f}|{r.hac_t:.2f}|[{r.ci_low*100:+.3f}, {r.ci_high*100:+.3f}]|' for r in cc.itertuples())
    maxdiff=max(abs(ties.set_index('strategy').cagr-s.loc[ties.strategy,'cagr']))
    report=f'''# 月频个股：异常换手候选因子与市值控制

## 研究范围

固定检验六类候选因子，没有根据这轮结果搜索窗口、阈值和组合权重。样本为{audit['start']}至{audit['end']}，{audit['months']}个月、{audit['stock_months']:,}个候选股票月。历史沪深300成分样本，历史行业分类和旧有每月五个低波动行业配置沿用。每行业四只、各5%；月末信号，下月首日开盘买入，月底收盘卖出。

本轮从Tushare补充了134个信号日的流通市值与总市值，原始缓存独立保存于data/monthly_stock_size。流通市值为circ_mv，单位万元；数据及更新时间定义见[Tushare每日指标文档](https://tushare.pro/document/2?doc_id=32)。使用月末已经结束的交易日数据，实际数据发布延迟仍须在执行时核验。历史数据可能重述，未还原每次历史发布版本。

所有对照在相同有效候选池重算，不能直接与旧报告不同候选池数字混比。缺失未来收益不用于筛选，保留{audit['missing_future_labels_retained']}条未来标签缺失候选。费用情景买入5、卖出15基点，另存0和30基点敏感性。涨停买不进留现金、受限卖出延期占用资金，沿用原账户引擎。

## 六类候选定义

异常换手a=当日换手÷此前20日换手均值；放量强度L=max(log(a),0)。相对收益为个股当日收益减排除自己的同行平均收益，要求至少四个有效同行。标准化相对涨跌u=相对收益÷此前20日相对收益标准差。

1. 低换手背景偶发放量：背景换手取最近20日前的60日均值，避免背景被事件本身抬高；在行业内，(1−背景换手百分位)×最近20日最大L的百分位。
2. 近期缩量：log(此前20日平均换手÷最近5日平均换手)，两个窗口不重叠。
3. 放量相对涨跌强度：最近20日平均L×u。简单组合预先假设高值代表过热，取负方向；机器学习自行估计方向。
4. 放量但价格变化小：最近20日平均L÷(1+|u|)，是量价不匹配代理，不能证明吸筹或洗盘。
5. 下跌放量强度：最近20日平均L×max(−u,0)。仅为可验证的反转假设，不能从定义断言有效。
6. 长期少放量后的首次活跃：最近5日最大L÷(1+此前20日a≥1.5的次数)，两个窗口不重叠。

简单组合固定为低换手百分位得分与候选因子百分位得分各占一半。表中“低换手＋因子”据此选股，未优化权重。离散排名同分用代码，另做固定seed42优先级核验，年化收益最大变动约{maxdiff*100:.2f}个百分点，详见tie_sensitivity.csv。

## 账户结果

|方法|含费用年化收益|最大回撤|
|---|---:|---:|
{table}

年化是日历年账户绝对收益，不是相对指数的年化超额。旧模型、加市值模型以及新模型均为固定alpha100的岭回归，每年仅用该年首个信号之前已经结束的月份训练，至少36个月。预测目标为下月收益减本行业平均收益。该目标作为学习标签，不等于真正市场中性账户。

## 因子的独立信息

每月先在行业内对因子、未来收益及控制变量做百分位并去同行均值，再以流通市值、换手水平、波动、前5/20日收益、自身异常换手及原有异常频率进行残差化。下表是所有候选行业的诊断；账户只使用原先五个行业，二者不能混同。

|因子|普通行业内IC|控制后IC|控制后HAC t|六类检验BH q|
|---|---:|---:|---:|---:|
{ictable}

IC为因子与未来收益排名的相关性，不是收益率。BH仅校正本轮六类单因子检验，不涵盖之前多轮搜索。2020—2022与2023—2026分别结果在factor_summary.csv；它们是时间稳定性检查，均非全新留出数据。控制变量不能消除全部混杂。

## 相对低换手与模型基准的增量

|策略|对照|月均收益差（百分点）|HAC t|六个月分块95%区间（百分点）|
|---|---|---:|---:|---:|
{comparison}

模型或组合改进是否有价值，应结合此表、跨年表现、费用和同分敏感性判断，不能只挑年化收益最高一项。相关比较未做整个历史搜索的多重检验校正，不能据此宣称已找到稳定超额。

## 审计与边界

已通过过去数据截断重算、首年未来标签遮蔽、年度训练截止日期、行业权重及日/月账户净值对账。逐年增量在incremental_by_year.csv，期末持仓在terminal_position_audit.csv，停牌报价压力情景在stale_zero_after20.csv。

历史成分月快照和行业映射不保证精确公告时点；当前历史沪深300样本也不能代表全部A股。合并换股、退市清算、停牌、最小手数和冲击成本仍不完整，期末未卖持仓不能视为已兑现现金。因此这是因子研究，不是可直接执行的收益承诺。
'''
    (Q/'月频异常换手候选因子研究.md').write_text(report,encoding='utf8')
    plot(s)
    print(fs.to_string());print(cc.to_string(index=False));print(ties.to_string(index=False))

def plot(s):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    if 'Microsoft YaHei' in {f.name for f in font_manager.fontManager.ttflist}:plt.rcParams['font.family']='Microsoft YaHei'
    plt.rcParams['axes.unicode_minus']=False
    a=pd.read_parquet(Q/'daily_ledger.parquet');a=a[a.roundtrip_bps.eq(20)]
    fig,ax=plt.subplots(figsize=(10,5))
    for key,label in [('selected_industry_all','相同行业内全持有'),('selected_low_turn','低换手对照'),('selected_base_ridge','原模型＋市值'),('selected_full_ridge','加入六类新因子')]:
        g=a[a.strategy.eq(key)];ax.plot(g.date,g.wealth,label=label,lw=1.3)
    ax.set_title('月抛个股：候选因子增量｜每轮20基点费用情景');ax.set_ylabel('账户净值');ax.legend();ax.grid(alpha=.2)
    fig.text(.08,.015,'历史已多次探索；同候选池、同样行业配置。企业行为及交易成本仍有研究限制。',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,1));fig.savefig(Q/'candidate_comparison.png',dpi=150);plt.close(fig)

if __name__=='__main__':main()
