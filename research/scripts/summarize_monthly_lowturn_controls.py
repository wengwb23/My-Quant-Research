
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
import statsmodels.api as sm
from research_monthly_lowturn_controls import hac_regression
from research_context import hac

ROOT=PROJECT_ROOT
Q=ROOT/'research/results/research_monthly_lowturn_controls_results'
LABEL={'industry_equal':'相同行业内全部等权','low_turn':'低换手基准','large_size':'行业内选大市值',
       'low_vol':'行业内选低波动','matched_controls':'市值/波动/beta近邻对照',
       'residual_size_vol':'剔除市值与波动后的低换手','residual_full':'再剔除beta与前期涨跌的低换手'}

def main():
    z=pd.read_parquet(Q/'scored_panel.parquet');h=pd.read_parquet(Q/'planned_holdings.parquet')
    cols=['rank_turn20','rank_log_size','rank_vol20','rank_beta120','beta120']
    a=h.merge(z[['signal','code']+cols],on=['signal','code'],how='left',validate='many_to_one')
    exposures=[]
    for name,g in a.groupby('strategy'):
        exposures.append([name]+[(g[c]*g.weight).sum()/g.signal.nunique() for c in cols]+[g.groupby('entry').size().mean(),g.weight.max()])
    e=pd.DataFrame(exposures,columns=['strategy']+cols+['average_stocks','maximum_stock_weight']);e.to_csv(Q/'planned_exposures.csv',index=False)
    p=pd.read_csv(Q/'matched_pairs.csv',parse_dates=['signal']);p['quarter_rank_caliper']=p[['size_rank_gap','vol_rank_gap','beta_rank_gap']].abs().le(.25).all(axis=1)
    stats=[]
    for name,g in [('all',p),('quarter_rank_caliper',p[p.quarter_rank_caliper])]:
        monthly=g.groupby('signal').gross_forward_difference.mean()
        stats.append([name,len(g),len(g)/len(p),g.signal.nunique(),g.rms_rank_distance.mean(),g.size_rank_gap.mean(),g.vol_rank_gap.mean(),g.beta_rank_gap.mean(),monthly.mean(),hac(monthly,lag=3),g.gross_forward_difference.isna().sum()])
    quality=pd.DataFrame(stats,columns=['sample','pairs','coverage','months','rms_rank_distance','size_rank_gap','vol_rank_gap','beta_rank_gap','mean_gross_paired_difference','hac_t','missing_pair_labels'])
    quality.to_csv(Q/'matching_quality.csv',index=False)
    # Independent verification of custom OLS/HAC implementation against statsmodels.
    inputs=pd.read_csv(Q/'attribution_inputs.csv')
    for cols in [['factor_market'],['factor_market','factor_industry'],['factor_market','factor_industry','factor_large_style','factor_lowvol_style']]:
        x=inputs[cols].to_numpy();y=inputs.low_turn.to_numpy()
        coef,se=hac_regression(y,x)
        check=sm.OLS(y,sm.add_constant(x)).fit(cov_type='HAC',cov_kwds={'maxlags':3,'use_correction':True})
        np.testing.assert_allclose(coef,check.params,rtol=1e-8,atol=1e-10)
        np.testing.assert_allclose(se,check.bse,rtol=1e-8,atol=1e-10)
    s=pd.read_csv(Q/'summary.csv');s=s[s.roundtrip_bps.eq(20)].set_index('strategy')
    previous=pd.read_csv(ROOT/'research/results/research_monthly_lowturn_pressure_results/summary.csv')
    assert np.isclose(s.at['low_turn','cagr'],previous[previous.strategy.eq('five_low_turn')&previous.roundtrip_bps.eq(20)].cagr.iloc[0])
    ledger=pd.read_parquet(Q/'daily_ledger.parquet');stress=[]
    for name,g in ledger[ledger.roundtrip_bps.eq(20)].groupby('strategy'):
        last=g.iloc[-1];yrs=(g.date.iloc[-1]-g.date.iloc[0]).days/365.25;cash=last.wealth*last.cash_weight
        stress.append([name,1-last.cash_weight,cash,cash**(1/yrs)-1])
    pd.DataFrame(stress,columns=['strategy','terminal_unsold_fraction','cash_only_terminal_wealth','cash_only_terminal_cagr']).to_csv(Q/'terminal_writeoff_stress.csv',index=False)
    factor=pd.read_csv(Q/'factor_summary.csv');factor=factor[factor.period.eq('all')]
    comp=pd.read_csv(Q/'paired_comparisons.csv');comp=comp[comp.roundtrip_bps.eq(20)]
    at=pd.read_csv(Q/'attribution.csv');alpha=at[at.strategy.eq('low_turn')&at.term.eq('intercept')]
    years=pd.read_csv(Q/'yearly_comparisons.csv');years=years[years.roundtrip_bps.eq(20)]
    table='\n'.join(f'|{label}|{s.at[name,"cagr"]:.2%}|{s.at[name,"max_drawdown"]:.2%}|' for name,label in LABEL.items())
    factors='\n'.join(f'|{"全部候选行业" if r.scope=="all" else "原五个行业"}|{r.controls}|{r.mean_ic:+.4f}|{r.hac_t:.2f}|' for r in factor.itertuples())
    comparisons='\n'.join(f'|{LABEL[r.strategy]}|{LABEL[r.benchmark]}|{r.mean_active*100:+.3f}|{r.hac_t:.2f}|[{r.ci_low*100:+.3f}, {r.ci_high*100:+.3f}]|' for r in comp.itertuples())
    alphas='\n'.join(f'|{r.model}|{r.coefficient*100:+.3f}|{r.hac_t:.2f}|' for r in alpha.itertuples())
    audit=json.loads((Q/'audit.json').read_text(encoding='utf8'));audit['checks']+=['OLS coefficients and HAC standard errors independently reproduced with statsmodels']
    audit['matching_quarter_rank_caliper_coverage']=float(p.quarter_rank_caliper.mean())
    (Q/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
    text=f'''# 低换手优势来源：市值、波动与市场暴露

当前更合适的判断是：低换手是值得保留的组合基准，其表现与大市值、低波动、较低市场暴露有重叠；控制这些因素后，独立收益信息减弱，尚不足以认定稳定alpha。简单大市值或低波动选股也未完整复现低换手的表现，因此不能将其完全归结为某一个风格。

## 同一候选池与交易安排

2020年1月至2026年9月，81个日历持仓月，其中78个有调仓信号、21,092个候选股票月。固定旧五个低波动行业，每行业20%；通常各选四股。2020年3月、2021年9月、2022年8月不新增买入，可用资金留现金，未卖持仓仍保留。月末形成信号，下月首日开盘买入、月底收盘卖出。

费用基准买入5、卖出15基点，另做0和30基点情景。涨停买不进留现金，受限卖出延期并占用资金。低换手基准的计划持仓与年化收益已精确复现上一轮，未通过改动样本提高结果。

## 对照与账户结果

|规则|含费用日历年化收益|最大回撤|
|---|---:|---:|
{table}

大市值对照按流通市值选行业内最高四只，低波动对照按过去20日日收益标准差选最低四只。低换手按过去20日平均换手率选最低四只。剔除控制后的规则是把行业内低换手百分位对同日控制变量回归，以剩余信号选股，并未训练未来收益预测模型。信号回归的正交性不保证选出前四只后的组合仍完全风格中性。

beta用截至信号日的120个市场交易日计算，至少60个股票与指数同时有效的日收益，协方差与方差使用同一批有效日期。市值与波动控制后，再增加beta和前20日涨跌控制。缺失beta以同月同业中位数、再以同月中位数填补并增加缺失标记，本轮缺失{audit['missing_beta_imputed']}条，未因此删掉候选。

## 低换手的独立信息有多强

同月行业内对低换手、未来月收益及控制变量取百分位后去行业均值，再做控制变量残差相关。size_vol控制流通市值和波动，full再控制beta及前期涨跌。

|范围|控制条件|月均收益排名IC|HAC t|
|---|---|---:|---:|
{factors}

全候选行业中，IC从约+0.041降至+0.016；原五个行业中，从约+0.051降至+0.025。控制后正相关仍在，但统计证据较弱。2020—2022、2023—2026分段均已保存；控制后的证据没有形成强而一致的跨期结果。

账户层面的相对比较如下，收益差为算术月均差，不是年化差。

|策略|对照|月均收益差（百分点）|HAC t|六个月分块95%区间（百分点）|
|---|---|---:|---:|---:|
{comparisons}

低换手相对相同行业全持有约+0.200个百分点/月、t=1.39，相对大市值约+0.187、t=1.03。现阶段仍不足以确认独立优势。剔除市值波动后策略弱于原低换手，也可能意味着去掉了有用的风格组合；不能将回归残差化自然理解为策略优化。

## 相近股票配对：看似积极，但共同覆盖不足

每只低换手入选股票只在同月同业未入选股票中寻找对照，按市值、波动和beta的行业内百分位距离匹配。至少四个对照时使用不重复的最小总距离匹配；不足四个时允许重复，同一对照权重合并。配对不使用未来收益。

配对账户年化较弱，使低换手相对配对账户看上去改善约0.570个百分点/月、t=2.37。但这组对照并不真正足够接近：1,560对中344对来自候选稀少行业，需要重复匹配；原股票相对对照仍平均更大市值、更低波动和更低beta。匹配没有解决原有风格差异，且对照持股数量/集中度可能不同。

作为匹配质量审计，要求三项排名距离均不超过0.25，仅{p.quarter_rank_caliper.mean():.1%}的配对满足。这个四分位距离限制是看到匹配结果后追加的诊断，不是新策略或严格预注册验证；符合条件的收益差只在matching_quality.csv作为毛收益端点诊断保存，未伪装成可交易账户收益。

因此，不能用配对的t=2.37宣称已剥离市值、波动和市场风险。

## 市场与行业归因

以账户全部81个月的收益回归本地沪深300月度收盘收益，低换手的单市场模型beta约0.50。该数值是样本期估计，会随区间和代理变化；多头加现金没有因此变成市场中性。

|解释模型|月度截距（百分点）|截距HAC t|
|---|---:|---:|
{alphas}

market_industry加相同行业内全持有账户收益；styles再加大市值选股账户减行业全持有、低波动选股账户减行业全持有的收益。加入行业配置后，原先较大的单市场截距明显缩小；进一步加风格后截距t约1.97，结果对模型设定敏感。不能把单一边缘t值当成稳定收益证明。

这些是事后解释性归因。行业与风格代理来自本研究账户，存在重叠持仓和相关暴露，并非完整独立的风险因子体系；市场序列也未替换为独立核验的全收益指数。截距不是可实现的中性账户利润，不应年化成收益承诺。OLS与HAC标准误已独立对照statsmodels复现。

## 当前决定与下一步

保留“低波行业＋低换手”为研究基准，承认其中包含风格配置收益，暂不把它命名为已验证的独立alpha，也不因为残差规则更复杂就替换基准。

下一阶段优先解决两件事：一是修复停牌、合并换股和期末未卖持仓，尤其小幅差异可能受企业行为影响；二是在更宽且具有历史时点信息的股票池上，用固定市值/波动分层验证低换手，改善当前配对的共同覆盖。扩大股票池是新的实验，不能同时优化规则再宣称外部验证。新增月份应按冻结规则跟踪，不在同一段历史继续寻优。

## 审计与边界

通过beta过去截断一致性、信号回归正交性、未来标签遮蔽、原基准持仓与年化精确复现、资金权重和账户日/月净值对账。计划风险暴露在planned_exposures.csv，逐年比较在yearly_comparisons.csv，匹配质量在matching_quality.csv。

所有历史此前已探索，多轮比较未统一校正。历史行业/成分快照可能重述；合并换股、退市清算、停牌、整手、最低佣金、冲击成本仍未完整修复。期末未卖持仓在terminal_audit.csv，全部期末未卖持仓记零的极端敏感性在terminal_writeoff_stress.csv；这不等于实际损失估计。以上年化均为含费用情景的账户绝对收益，不是相对指数年化超额。
'''
    (Q/'低换手优势来源验证.md').write_text(text,encoding='utf8')
    plot()
    print(e.to_string(index=False));print(quality.to_string(index=False))

def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    if 'Microsoft YaHei' in {f.name for f in font_manager.fontManager.ttflist}:plt.rcParams['font.family']='Microsoft YaHei'
    plt.rcParams['axes.unicode_minus']=False
    a=pd.read_parquet(Q/'daily_ledger.parquet');a=a[a.roundtrip_bps.eq(20)]
    fig,ax=plt.subplots(figsize=(10,5))
    for name in ['low_turn','industry_equal','large_size','low_vol','residual_full']:
        g=a[a.strategy.eq(name)];ax.plot(g.date,g.wealth,label=LABEL[name],lw=1.3)
    ax.set_title('低换手优势来源｜相同行业与候选池、每轮20基点费用');ax.set_ylabel('账户净值');ax.legend(fontsize=9);ax.grid(alpha=.2)
    fig.text(.08,.015,'已探索历史；匹配支持有限、企业行为未完整复原。此图不代表独立alpha或实盘收益。',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,1));fig.savefig(Q/'lowturn_controls.png',dpi=150);plt.close(fig)

if __name__=='__main__':main()
