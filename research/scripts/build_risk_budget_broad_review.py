"""Broad-history report: distinguish total returns, risk control and exposure timing evidence."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_risk_budget_broad_validation import ROOT,OUT,EXT,BASE,JOINT,SEP,ROBUST,AVG,MODELS

def table(d):
    x=d.copy()
    for c in ['net_return','cagr','volatility','alpha','max_drawdown','net_increment','return_percentile','drawdown_percentile','mean_exposure',*MODELS]:
        if c in x:x[c]=x[c].map(lambda v:'—' if pd.isna(v) else f'{v:.2%}')
    for c in x.select_dtypes('float'):x[c]=x[c].map(lambda v:'—' if pd.isna(v) else f'{v:.3f}')
    return x.rename(columns={'pool':'样本池','rule':'方案','account':'独立账户','fee_case':'费用情景','net_return':'净收益','cagr':'年化','volatility':'年化波动','sharpe':'夏普','alpha':'年化Alpha','beta':'Beta','max_drawdown':'最大回撤','turnover':'单边换手倍数','rebalance_days':'实际调仓日','fees':'佣金元','return_percentile':'毛收益条件排序分位','drawdown_percentile':'月度回撤条件排序分位','mean_exposure':'平均名义仓位','net_increment':'净收益增量'}).to_markdown(index=False)

def main():
    m=pd.read_csv(OUT/'account_metrics.csv');n=pd.read_parquet(OUT/'nav.parquet');tr=pd.read_parquet(OUT/'trades.parquet');pnl=pd.read_parquet(OUT/'pnl.parquet');monthly=pd.read_csv(OUT/'monthly_coverage.csv');risk=pd.read_csv(OUT/'risk_estimates.csv');random=pd.read_csv(OUT/'exposure_preserving_randomization.csv');checks=json.loads((OUT/'checks.json').read_text(encoding='utf-8'))
    keys=['pool','rule','account','fee_case'];assert not m.duplicated(keys).any();last=n.sort_values('date').groupby(keys).tail(1).merge(m[keys+['final']],on=keys,validate='one_to_one');assert np.allclose(last.value,last.final,atol=1e-6)
    # Return accounting and exact costs per account, including first transaction fees.
    profit=pnl.groupby(keys).pnl.sum().reset_index().merge(m[keys+['final']],on=keys,validate='one_to_one');assert np.allclose(profit.pnl,profit.final-10000,atol=1e-6)
    reps=pd.read_parquet(EXT/'industry_representatives.parquet');reps=reps[reps.scope.eq('全目录分类纠正版')&reps.entry.ge('2018-06-01')];cohorts=pd.read_csv(OUT/'cohort_definitions.csv');coverage=[]
    for pool,g in monthly.groupby('pool'):
        r=reps[reps.entry.between(g.entry.min(),g.entry.max())]
        if not pool.startswith('动态'):r=r[r.category.isin(cohorts.loc[cohorts.pool.eq(pool),'category'])]
        a=tr[tr.pool.eq(pool)&tr.rule.eq(BASE)&tr.account.eq('可得起点连续')&tr.fee_case.eq('标准费用')]
        coverage.append(dict(pool=pool,signal_ETFs=r.code.nunique(),index_keys=r.canonical_index.nunique(),categories=r.category.nunique(),ETF_months=len(r),months=len(g),first=g.entry.min(),last=g.entry.max(),min_industries=g.industries.min(),max_industries=g.industries.max(),actual_traded_ETFs=a.code.nunique()))
    coverage=pd.DataFrame(coverage);coverage.to_csv(OUT/'coverage_summary.csv',index=False)
    std=m[m.coverage.eq('complete')&m.fee_case.eq('标准费用')];old=std[std.account.eq('历史截至2025')];common=std[std.account.eq('共同2022至2025')];year=std[std.account.eq('2026年内')];cols=['pool','rule','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','turnover','rebalance_days','fees']
    annual=std[std.account.str.match(r'20\d\d独立$')].pivot(index=['pool','account'],columns='rule',values='net_return').reindex(columns=MODELS);annual.to_csv(OUT/'annual_independent_returns.csv')
    compare=[]
    for label in ['历史截至2025','历史截至2024','共同2022至2025','2026年内']:
        q=std[std.account.eq(label)].pivot(index='pool',columns='rule',values='net_return')
        for pool,row in q.iterrows():
            for model in [JOINT,SEP,ROBUST]:compare.append(dict(pool=pool,account=label,rule=model,net_increment=row[model]-row[AVG]))
    compare=pd.DataFrame(compare);compare.to_csv(OUT/'dynamic_vs_prior_average.csv',index=False)
    risk_summary=risk[risk.asset.ne('现金')].groupby(['pool','rule','asset']).agg(months=('entry','count'),mean_exposure=('exposure','mean'),minimum_exposure=('exposure','min')).reset_index();risk_summary.to_csv(OUT/'exposure_summary.csv',index=False)
    # Actual asset gross-profit and fee bridge versus each pool's unscaled baseline.
    catalog=pd.read_parquet(ROOT/'data/etf_full_history_2010/catalog.parquet');gold=set(catalog.loc[catalog.name.str.contains('黄金ETF|上海金ETF',na=False),'ts_code']);bridge=[]
    base_pnl={(pool,label,fee):g for (pool,label,fee),g in pnl[pnl.rule.eq(BASE)].groupby(['pool','account','fee_case'])}
    trade_groups={k:g for k,g in tr.groupby(keys)}
    for (pool,rule,label,fee),z in pnl.groupby(keys):
        if rule==BASE or label not in ['历史截至2025','共同2022至2025','2026年内']:continue
        b=base_pnl[pool,label,fee];ta=trade_groups.get((pool,rule,label,fee),tr.iloc[:0]);tb=trade_groups.get((pool,BASE,label,fee),tr.iloc[:0]);gross={}
        for asset,flag in [('gold',True),('industry',False)]:
            aa=z[z.code.isin(gold).eq(flag)];bb=b[b.code.isin(gold).eq(flag)];fa=ta.loc[ta.code.isin(gold).eq(flag),'fee'].sum();fb=tb.loc[tb.code.isin(gold).eq(flag),'fee'].sum();gross[asset+'_gross_increment']=aa.pnl.sum()+fa-bb.pnl.sum()-fb
        delta=z.pnl.sum()-b.pnl.sum();feeDelta=ta.fee.sum()-tb.fee.sum();assert np.isclose(sum(gross.values())-feeDelta,delta,atol=1e-6);bridge.append(dict(pool=pool,rule=rule,account=label,fee_case=fee,net_profit_increment=delta,additional_fee=feeDelta,**gross))
    bridge=pd.DataFrame(bridge);bridge.to_csv(OUT/'asset_profit_cost_bridge.csv',index=False)
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,2,figsize=(16,10));pools=monthly.pool.unique()
    for ax,pool in zip(axes.flat,pools):
        for model in MODELS:
            g=n[n.pool.eq(pool)&n.rule.eq(model)&n.account.eq('可得起点连续')&n.fee_case.eq('标准费用')].sort_values('date');ax.plot(pd.to_datetime(g.date),g.value/10000,label=model)
        ax.set_title(pool+'（自身可得起点，1万元）');ax.legend(fontsize=8);ax.grid(alpha=.25);ax.tick_params(axis='x',rotation=20)
    fig.suptitle('更早历史与不同创建年份的行业池\n截至2026-11-13；各池起点不同，横向比较另用共同2022—2025');fig.tight_layout();fig.savefig(OUT/'broad_risk_nav.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(16,10))
    for ax,pool in zip(axes.flat,pools):
        for model in MODELS:
            g=n[n.pool.eq(pool)&n.rule.eq(model)&n.account.eq('2026年内')&n.fee_case.eq('标准费用')].sort_values('date');ax.plot(pd.to_datetime(g.date),g.value/10000,label=model)
        ax.set_title(pool+' 2026年内独立账户');ax.legend(fontsize=8);ax.grid(alpha=.25);ax.tick_params(axis='x',rotation=20)
    fig.tight_layout();fig.savefig(OUT/'broad_risk_2026.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(13,4))
    for pool,g in monthly.groupby('pool'):ax.plot(pd.to_datetime(g.entry),g.industries,label=pool)
    ax.set_ylabel('当时有效行业代表数');ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(OUT/'pool_coverage.png',dpi=150);plt.close(fig)
    checks.update(saved_curve_endpoints_checked=len(last),profit_accounts_checked=len(profit),all_labels_unique=True,asset_bridge_reconciled=True)
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    dyn='动态扩展2018六月';selected=std[std.pool.eq(dyn)&std.rule.isin([BASE,JOINT,SEP,ROBUST,AVG])&std.account.eq('历史截至2025')]
    q=selected.set_index('rule');exec_summary='；'.join(f'{r}：{q.at[r,"net_return"]:.2%}、夏普{q.at[r,"sharpe"]:.3f}' for r in MODELS)
    oldwins=compare[compare.account.eq('共同2022至2025')].groupby('rule').net_increment.apply(lambda v:int(v.gt(0).sum()))
    math_block='令第L窗组合Ledoit–Wolf协方差为 \\(\\widehat\\Sigma_{p,L,t}\\)，原权重为w，定义\n\n$$v_{p,L,t}=w_t^\\top\\widehat\\Sigma_{p,L,t}w_t,\\qquad L\\in\\{252,60\\}.$$\n\n独立市场方差用完整该市场窗口的MLE样本方差（分母n）并取两窗均值：\n\n$$\\bar v_{m,t}=\\tfrac12\\{\\operatorname{Var}_{252}(m)+\\operatorname{Var}_{60}(m)\\}.$$\n\n独立版与较高风险版的仓位分别为\n\n$$c_t^{sep}=\\min\\left(1,\\sqrt{\\bar v_{m,t}\\big/\\tfrac12(v_{p,252,t}+v_{p,60,t})}\\right),$$\n\n$$c_t^{robust}=\\min\\left(1,\\sqrt{\\bar v_{m,t}/\\max(v_{p,252,t},v_{p,60,t})}\\right).$$'
    text=rf'''# 风险预算更广泛回测：早期行情、固定行业池与仓位机制

研究日期2026-11-27；价格继续冻结2026-11-13，与前序规则保持公平比较，未声称截至今天。新增{checks['unique_new_ledgers']}个不同日期/费用账本，区间标签可能复用同一账本；旧行情重算、固定池之间重叠，不是独立样本外。实盘S001与每日看板未改。

## 本轮先看结果

动态池2018六月起至2025：{exec_summary}。这些是不同风险与平均仓位的取舍，不能只按收益大小挑规则。

同一2022—2025日期上，动态风险版本净收益超过“此前同类平均仓位”对照的池数：{'；'.join(f'{name} {int(v)}/4池' for name,v in oldwins.items())}。四池并非四个独立市场。收益、风险和资产损益全部在下方保留，2026不用于挽救旧历史失败。

研究建议：暂保留原联合风险预算为备选，不因今年更好就换成较高风险限仓。独立估计让市场风险参考不再随ETF集合改变，解释更清楚，但尚未证明带来稳定净收益增量；较高风险限仓降低回撤，却明显少参与旧上涨行情。三种版本仍是风险取舍，均未增强A本身的信息。当前没有证据称存在一个收益全面提高的升级。

## 1. 样本真正扩大到哪里

目录1870只、1848有行情、673纠正分类行业候选仍作为信号来源；不是新下载更多ETF，而是在已审查目录上扩大可用历史及固定行业池结构。此前连续真实账户从2019起，本轮前推至2018-06-01，新增七个月。此前有2014/2015零散有效月，但2016无完整行业月，2018年一/四/五月也不足五行业；不能跳过缺月，把持仓悄悄延续成2010以来的完整策略。

{table(coverage)}

本轮动态只在当月可观察行业中选代表，早期仅五类，后来28类；数量变化本身会影响A截面与广度。固定2020/2021/2022池分别冻结当时已有的11/14/19类，之后允许同类代表按历史流动性更换代码，只向后测试，不把2022池倒灌到2018。所有池共享完整动态池的广度，借此控制只改变选择池，pool_breadth另作诊断，不据其重新切换。固定池之间有大量重叠。

指数身份和行业分类部分为静态代理，退市更名覆盖有限，不能称完全无幸存偏差。实际代码/指数/行业与逐月有效数见coverage_summary.csv及monthly_coverage.csv；目录与排除原因沿用源目录catalog_audit.csv、monthly_exclusions.csv。两个旧池在共同日期的原风险目标逐行复现。新增持仓期复权跳变均可由已知拆分/分红解释；持仓报价缺口见held_quote_gaps.csv，若有则沿用前价估值，不假装有订单。

## 2. 五个版本只改总仓位

月末行业广度B≥70%仍原A双窗资格五行业、30/25/20/15/10%；否则黄金20/60双正才配置、否则现金。以下都不改A、不加月内交易、不加杠杆。

- 黄金现金基线：原名义投入100%。
- 原联合风险预算：资产与沪深300一起估计收缩协方差，市场方差取该联合矩阵的市场元素。
- 独立市场风险预算：市场方差只用沪深300自身收益估计；组合收缩协方差单独估计，避免市场风险参考随ETF集合改变。
- 长短窗较高风险限仓：沿用独立市场估计，对252与60日两个组合风险同时满足预算。
- 历史平均仓位对照：每个池、每类资产，只使用此前月份原联合版本投入比例的算术平均；首个同类观测用100%。这是一条可按当时信息执行的对照，不是用未来平均仓位回填，也不与动态规则严格等风险或等平均仓位。

{math_block}

后一式来自同时约束两个候选协方差情景，不是挑了一个历史收益最好的止损点；但选这两个窗口、等权市场参考、沪深300预算仍是建模假设，不保证未来风险或最大收益最优。最少共同样本200/50，市场自身估计不再受ETF缺失日期改变；现金实际收益为0。最终ETF权重为c乘原权重，剩余现金，实际份额受100份和费用限制。

## 3. 历史主证据与共同日期

各自可得起点至2025；不同池起点不同，不直接把累计收益视作横向胜负：

{table(old[cols])}

共同2022—2025，全部独立1万元：

{table(common[cols])}

## 4. 2026及六月特殊阶段

{table(year[cols])}

2026六月起五版本均按原信号留现金，不能解决该段寻找新机会的问题。新账户0不代表继承五月旧仓无损，前序连续账户基线六月后−4.39%的区分仍适用；此轮未把新账户0宣传成提前规避六月首日损失。

近五/三/一年动态池：

{table(std[std.pool.eq(dyn)&std.account.isin(['近5年','近3年','近1年'])][['account',*cols[1:]]])}

固定2022池在近五年起点尚未成立，相关请求明确记历史不足，不倒填。2010请求也保留为真实同定义行业ETF不足。各年独立账户全指标在account_metrics.csv，年度净收益表如下，2018仅六月起、2026截至11月13日：

{table(annual.loc[dyn].reset_index())}

## 5. 动态仓位究竟比少投钱多了什么

旧共同2022—2025对照增量：

{table(compare[compare.account.eq('共同2022至2025')])}

还做每池、每风险版本1999次同类资产仓位置换及循环移位。保持行业月份的仓位集合、黄金月份的仓位集合各自不变，现金月份不变，再看原时序在分布中的位置。循环移位较少破坏类内仓位顺序，但资产类别月份不连续，仍非严格保持所有时间依赖的检验。旧全历史随机置换结果：

{table(random[(random['sample']=='历史截至2025')&(random.diagnostic=='同资产类随机置换')][['pool','rule','months','return_percentile','drawdown_percentile']])}

分位高只说明在该条件随机化对照中位置较好，不是收益预测有效的概率或未筛选的显著性p值；规则已在同一历史被多次探索。此处是复权价格月度分数仓位毛收益诊断，没有最低佣金、整手、红利到账和日内路径，不能当作可执行策略回测或日度最大回撤。现金账户绩效以主表为准。共同2022及循环移位失败结果完整保存在exposure_preserving_randomization.csv。

## 6. 执行、成本及来源

全部真实账户1万元、100份、双边万五/每笔最低5元、ETF零印花税、现金不计息、期末不强制平仓；起点不在计划日则等下一月初，不继承持仓。双倍费用是万十/最低10元，真实现金重算。Sharpe/Alpha使用当时已知中国1年国债，基准510300，Alpha为混合资产对股票的统计截距，非纯A能力。账户完整报告收益、年化、波动、夏普、Alpha/Beta、回撤峰谷修复、换手和调仓日。

{table(m[m.coverage.eq('complete')&m.fee_case.eq('双倍费用')][['pool','rule','account','net_return','sharpe','max_drawdown','fees']])}

实际资产与费用归因见asset_profit_cost_bridge.csv：净利润差=行业毛差＋黄金毛差−额外佣金，逐账户对平。路径复利和整手会改变后续投资金额，不能把差额全部称为独立择时Alpha。当前新估计版本只做双倍费用，未重跑延迟一天与15bp组合，不能套用上一版压力结论。

![可得历史净值](broad_risk_nav.png)

![2026独立账户](broad_risk_2026.png)

![池规模变化](pool_coverage.png)

这些结果用于保留或淘汰研究假设，不自动改变实盘。扩大旧历史和更多高度相关的ETF不等于更多独立市场周期，后续真正新行情仍需继续积累。
'''
    (OUT/'更广泛风险预算回测与机制拆解.md').write_text(text,encoding='utf-8');print('BROAD_RISK_REVIEW_READY',flush=True)

if __name__=='__main__':main()
