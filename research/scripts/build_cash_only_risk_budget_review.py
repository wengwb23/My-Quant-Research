"""Evaluate a four-way factorial redesign against the established defensive baseline, not a recent winner."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_cash_only_risk_budget import RULES

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_cash_only_risk_budget_results';EXT=ROOT/'research/results/research_extended_price_history_results';DEF='黄金趋势20_60';OLD='周频价格扩散双向';ORDER=['原低波',DEF,OLD,*RULES]
def table(d,pct=()):
    z=d.copy()
    for c in pct:
        if c in z:z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.2%}')
    for c in z.select_dtypes('float'):z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.3f}')
    return z.to_markdown(index=False)

def main():
    m=pd.read_csv(OUT/'account_metrics.csv');n=pd.read_parquet(OUT/'named_period_nav.parquet');tr=pd.read_parquet(OUT/'new_named_period_trades.parquet');t=pd.read_parquet(OUT/'targets.parquet');weights=pd.read_csv(OUT/'exante_risk_budget_weights.csv',parse_dates=['monthly_entry']);events=pd.read_csv(OUT/'allocation_event_audit.csv',parse_dates=['entry','monthly_entry']);protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    assert not m.duplicated(['pool','rule','account','fee_case']).any();assert t.signal.lt(t.entry).all()
    for fee,g in tr.groupby('fee_case'):
        minimum,rate=(5,.0005) if fee=='标准费用' else (10,.001);assert np.allclose(g.fee,np.maximum(minimum,g.amount*rate))
    for row in m[m.coverage.eq('complete')&~m.kind.str.startswith('季度')].itertuples():
        z=n[n.pool.eq(row.pool)&n.rule.eq(row.rule)&n.account.eq(row.account)&n.fee_case.eq(row.fee_case)].sort_values('date');assert np.isclose(z.value.iloc[-1],row.final,atol=1e-6)
    good=m[m.coverage.eq('complete')];std=good[good.fee_case.eq('标准费用')];rolling=std[std.kind.str.startswith('季度')].pivot(index=['pool','kind','requested_start','requested_end'],columns='rule',values='net_return');summary=[]
    for (pool,kind),z in rolling.groupby(level=[0,1]):
        for rule in RULES:
            for base in [DEF,OLD]:
                d=z[rule]-z[base];summary.append(dict(pool=pool,horizon=kind,rule=rule,benchmark=base,windows=len(d),wins=int(d.gt(0).sum()),ties=int(np.isclose(d,0).sum()),median_difference=d.median(),mean_difference=d.mean(),q10=d.quantile(.1),q90=d.quantile(.9)))
    summary=pd.DataFrame(summary);summary.to_csv(OUT/'pre2026_rolling_comparison.csv',index=False)
    screen=[]
    for rule in RULES:
        z=summary[summary.rule.eq(rule)&summary.benchmark.eq(DEF)];screen.append(dict(rule=rule,nonnegative_median_cells=int(z.median_difference.ge(0).sum()),required_cells=len(z),passes_all_old_pool_horizon_cells=bool(z.median_difference.ge(0).all())))
    screen=pd.DataFrame(screen);screen.to_csv(OUT/'historical_robustness_screen.csv',index=False)
    # Same-start exact bookkeeping differences, not a zero-fee causal counterfactual.
    bridge=[]
    for (pool,account,fee),z in good[~good.kind.str.startswith('季度')].groupby(['pool','account','fee_case']):
        base=z[z.rule.eq(DEF)]
        if len(base)!=1:continue
        b=base.iloc[0]
        for row in z[z.rule.isin(RULES)].itertuples():bridge.append(dict(pool=pool,rule=row.rule,account=account,fee_case=fee,net_difference=row.final-b.final,fee_difference=row.fees-b.fees,gross_cash_difference=row.final+row.fees-b.final-b.fees,volatility_difference=row.volatility-b.volatility,max_drawdown_difference=row.max_drawdown-b.max_drawdown))
    bridge=pd.DataFrame(bridge);bridge.to_csv(OUT/'cash_profit_cost_bridge.csv',index=False);assert np.allclose(bridge.net_difference,bridge.gross_cash_difference-bridge.fee_difference)
    phase=[]
    for (pool,rule),g in n[n.account.eq('2026全年截至冻结日')&n.fee_case.eq('标准费用')].groupby(['pool','rule']):
        z=g.set_index('date').value.sort_index();v=z.loc[:'2026-05-31'].iloc[-1];cold=std[std.pool.eq(pool)&std.rule.eq(rule)&std.account.eq('2026六月后')].iloc[0];phase.append(dict(pool=pool,rule=rule,continuous_June_return=z.iloc[-1]/v-1,cold_June_return=cold.net_return,June1_inherited_PnL=z.at[pd.Timestamp('2026-06-01')]-v))
    phase=pd.DataFrame(phase);phase.to_csv(OUT/'2026_June_cold_vs_continuous.csv',index=False)
    reps=pd.read_parquet(EXT/'industry_representatives.parquet');reps=reps[reps.scope.eq('全目录分类纠正版')][['entry','code','category']].rename(columns={'entry':'monthly_entry'});w=weights.merge(reps,on=['monthly_entry','code'],validate='many_to_one');w['financial']=w.category.isin(['bank','securities','insurance_finance']);grouped=w[w.financial].groupby(['pool','monthly_entry']).agg(financial_weight=('weight','sum'),financial_risk_share=('risk_share','sum'),financial_ETF=('code','size')).reset_index();grouped.to_csv(OUT/'financial_cluster_risk_audit.csv',index=False)
    riskstats=weights.drop_duplicates(['pool','monthly_entry']).groupby('pool').agg(months=('monthly_entry','size'),mean_equal_vol=('estimated_vol_equal','mean'),mean_risk_vol=('estimated_vol_risk','mean'),lower_estimated_vol_months=('estimated_vol_risk',lambda x:0)).reset_index()
    for pool in riskstats.pool:
        z=weights[weights.pool.eq(pool)].drop_duplicates('monthly_entry');riskstats.loc[riskstats.pool.eq(pool),'lower_estimated_vol_months']=int(z.estimated_vol_risk.lt(z.estimated_vol_equal).sum())
    riskstats.to_csv(OUT/'exante_risk_model_summary.csv',index=False)
    annual=std[std.kind.eq('逐年独立')].pivot(index=['pool','account'],columns='rule',values='net_return').reindex(columns=ORDER);annual.to_csv(OUT/'pre2026_annual_independent_accounts.csv');short=std[std.pool.eq('动态全行业')&std.account.isin(['历史2020至2025','历史2020至2022','历史2023至2025','2026前五月','2026六月后','2026全年截至冻结日'])].pivot(index='rule',columns='account',values='net_return').reindex(ORDER)
    stress=good[good.fee_case.eq('双倍费用')];stress.to_csv(OUT/'double_fee_comparison.csv',index=False)
    risk=std[std.pool.eq('动态全行业')&std.account.eq('历史2020至2025')][['rule','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','turnover','rebalance_days','fees']].set_index('rule').reindex(ORDER).reset_index()
    # Plan-level exposures. These include uninvested budgets, not pretending that integer lots hit exact weights.
    plan=[]
    for (pool,rule),g in t.groupby(['pool','rule']):
        ee=sorted(g.entry.unique());stock_sum=gold_sum=cash_sum=total=0.;history_days=pd.DatetimeIndex(n[n.pool.eq(pool)&n.rule.eq(rule)&n.account.eq('历史2020至2025')&n.fee_case.eq('标准费用')].date.unique())
        for j,entry in enumerate(ee):
            stop=pd.Timestamp(ee[j+1]) if j+1<len(ee) else pd.Timestamp('2026-11-13');z=g[g.entry.eq(entry)];d=float(((history_days>=entry)&(history_days<stop)).sum())
            if not d:continue
            rec=bool(z.stock_recovery.iloc[0]);month=z.monthly_entry.iloc[0];event=events[events.pool.eq(pool)&events.rule.eq(rule)&events.entry.eq(entry)].iloc[0];stock_budget=float(event.stock_budget);gold_budget=float(z.weight.sum())-stock_budget;stock_sum+=d*stock_budget;gold_sum+=d*gold_budget;cash_sum+=d*(1-z.weight.sum());total+=d
        plan.append(dict(pool=pool,rule=rule,days=total,stock_target=stock_sum/total,gold_target=gold_sum/total,cash_target=cash_sum/total))
    pd.DataFrame(plan).to_csv(OUT/'historical_target_exposure.csv',index=False)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False});fig,axes=plt.subplots(2,2,figsize=(16,11),layout='constrained');colors={DEF:'#b88931',OLD:'#999999','闲置现金全仓等权':'#356c9a','闲置现金半仓等权':'#83a7ba','闲置现金全仓风险预算':'#8057a0','闲置现金半仓风险预算':'#ba91c8'}
    for ax,label in zip(axes[0],['历史2020至2025','2026六月后']):
        for rule,color in colors.items():
            z=n[n.pool.eq('动态全行业')&n.rule.eq(rule)&n.account.eq(label)&n.fee_case.eq('标准费用')].sort_values('date');ax.plot(z.date,z.value,label=rule,color=color,lw=1.25)
        ax.set(title='独立1万元：'+label,ylabel='扣费净值（元）');ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.15)
    a=summary[summary.pool.eq('动态全行业')&summary.benchmark.eq(DEF)].pivot(index='rule',columns='horizon',values='median_difference').reindex(RULES);xx=np.arange(len(a));axes[1,0].bar(xx-.18,a['季度起点1年']*100,.36,label='滚动1年',color='#859db6');axes[1,0].bar(xx+.18,a['季度起点2年']*100,.36,label='滚动2年',color='#8057a0');axes[1,0].set(xticks=xx,xticklabels=['全仓等权','半仓等权','全仓风险预算','半仓风险预算'],title='截至2025滚动中位增量；窗口重叠',ylabel='相对黄金/现金的净收益差（百分点）');axes[1,0].axhline(0,color='black',lw=.6);axes[1,0].legend(fontsize=8)
    z=risk.set_index('rule').reindex([DEF,OLD,*RULES]);axes[1,1].bar(np.arange(len(z)),z.fees,color=['#b88931','#999999','#356c9a','#83a7ba','#8057a0','#ba91c8']);axes[1,1].set(xticks=np.arange(len(z)),xticklabels=['黄金/现金','旧恢复','现金全仓等权','现金半仓等权','现金全仓风险预算','现金半仓风险预算'],title='真实手续费：历史2020—2025',ylabel='人民币元');axes[1,1].tick_params(axis='x',labelrotation=15,labelsize=8)
    fig.suptitle('策略改良：保留黄金，仅用闲置现金恢复；检验风险预算而非追调门槛\n2019起真实ETF历史与旧行情滚动，2026六月单列；未改实盘，非新增样本外',fontsize=14);fig.savefig(OUT/'cash_only_risk_budget.png',dpi=150);plt.close(fig)
    text=r'''# 保留黄金、只回补现金：风险预算与换手的四方案优化

研究日期2026-11-26。价格冻结至2026-11-13。本轮按上一轮旧行情失败机制改良，未改变A、广度门槛、恢复信号和ETF候选目录，也未改实盘/看板。新增{RUNS}个资金账本；历史至2025为主要评价，2026前五月、六月后及全年分开。

## 1. 为什么这次改资金用途和权重

旧恢复层会卖黄金追股票。2020—2025相对黄金/现金毛盈亏只多177.60元，新增手续费1522.56元，净反而少1344.96元。简单提高频率或缩短趋势窗口没有稳定证据；本轮改为：有合格黄金就保持，不因股票恢复卖黄金；只有原本该留现金的月份才考虑买股票。

恢复的股票仍是月初原五只低波ETF，不挑近期赢家；先比较等权和估计等风险贡献，再比较动用全部闲置资金或仅一半。半仓是事先设定的风险预算对照，不是从收益推导的最优比例。没有搜索更合适的仓位档位。

## 2. 四个候选与不变项

| 候选 | 黄金规则 | 闲置现金回补预算 | 五只股票权重 |
|---|---|---:|---|
| 闲置现金全仓等权 | 有黄金不卖 | 100% | 各20% |
| 闲置现金半仓等权 | 有黄金不卖 | 50% | 各10%，另50%现金 |
| 闲置现金全仓风险预算 | 有黄金不卖 | 100% | 由事前协方差求等风险贡献 |
| 闲置现金半仓风险预算 | 有黄金不卖 | 50% | 风险预算权重×50%，另50%现金 |

高广度B≥0.7仍为原A五档；低广度黄金R20与R60均正才持黄金，否则现金。股票恢复条件仍为两个宽基R20均正、行业上涨比例相对5日前扩大，周末观察、下一交易收盘执行；持股票后宽基共同正趋势失效才退出。黄金状态与五股票篮子整月固定。状态和目标权重未改变时不添加周度被动再平衡，月初仍按计划复核。

新候选只处理闲置现金，不代表现金月份一定适合股票，也不意味着黄金无风险。月末重置可能遇到隔夜缺口，周度检查也有反应延迟。

## 3. 风险预算公式：权重有依据，但不是收益最优

在月初信号日，收集五只ETF过去252/60日成对完整的简单收益，最少200/50日。分别用Ledoit–Wolf收缩协方差并取均值：

$$\widehat\Sigma=\tfrac12(\widehat\Sigma_{252}^{LW}+\widehat\Sigma_{60}^{LW}).$$

收缩系数由当时样本估计协方差噪声，不用回测收益调参。窗口及两窗平均沿用已有观察尺度，不能声称理论上最佳。求正向量x：

$$\min_{x_i>0}\;\frac12x^\top\widehat\Sigma x-\sum_{i=1}^{5}b_i\log x_i,\qquad b_i=\frac15,\qquad w_i=\frac{x_i}{\sum_jx_j}.$$

一阶条件为\(x_i(\widehat\Sigma x)_i=b_i\)，因此归一化后：

$$\frac{w_i(\widehat\Sigma w)_i}{w^\top\widehat\Sigma w}=b_i=20\%.$$

它均衡的是模型估计的方差贡献，不是资金等权，不保证未来风险、收益或回撤更好；五ETF各20%风险也不代表五个独立行业簇均衡。银行、证券、非银金融可能形成共同金融风险。本轮不为提高回测另加权重上限；最大单只权重约37.04%，也可能比原等权更集中。

{RISKMODEL}

以上估计覆盖所有低广度月的原五ETF篮子，包含并未实际触发回补的月份，不等于整个交易账户的实现波动。

金融风险簇明细见financial_cluster_risk_audit.csv，月度权重、收缩系数、有效样本数和估计风险贡献见exante_risk_budget_weights.csv。真实100份取整与闲置现金会偏离理想权重，不能将模型风险份额当真实持仓的精确风险份额。

## 4. 样本、费用与评价范围

完整目录1870ETF、1848有行情、673行业候选，沿用动态71ETF/65历史指数键/28类、95月2033行业时点，以及固定2020初11类24ETF对照；黄金16只历史资格/流动性代表，非黄金矿企。2019早期池小、历史成分及分类不完备、同指数相关及幸存者偏差限制不因模型复杂而消失。2010无法同定义真实ETF运行，保留不足记录与上一轮2010行业指数反例，不伪造本轮早期ETF收益。

每个账户1万元、100份、双边万五/最低5元、ETF零印花税、现金实际不计息、不强制期末清仓。标准与双倍费用均重算现金；独立窗口先等下一月初，不继承之前恢复状态。旧行情滚动12/24个月全部2025年末前结束，窗口重叠，不是独立样本外。

## 5. 真实旧行情与2026分开

动态池净收益：

{SHORT}

2020—2025风险与成本：

{RISK}

各年独立1万元结果，不能只挑2025或2026：

{ANNUAL}

历史费用与毛盈亏差额桥：

{BRIDGE}

这只是相同初始本金账本的精确差额：净差=毛差−费用差。费用改变后续可买份额、资金复利和持仓路径，不等于拿掉费用重跑的因果结论。

## 6. 滚动检查和明确的筛选条件

{ROLL}

保守筛选要求：相对黄金/现金，在两池、两个滚动期限的中位增量均不为负；这只是避免挑某个最佳窗口的必要筛选，不是统计显著性或采用保证。再看回撤、费用压力与2026特殊阶段，不能按最高累计收益选冠军。

{SCREEN}

## 7. 双倍费用

{STRESS}

频繁进出5只ETF的最低佣金仍存在；半仓不意味着费用自动减半。同一次数的小额买卖可能仍各收5元。即使按风险预算得到较低估计波动，若新增毛收益无法覆盖交易成本，就不应因为公式复杂而采用。

## 8. 六月独立与持续持仓

{PHASE}

独立六月账户空仓开始，连续账户继承5月底仓位，必须承受跨月风险。该区别不因本轮优化而消失，不能把空仓新建结果当作年初持续实盘收益。

## 9. 如何决策

只有跨池、旧行情滚动、费用与风险都支持的候选才值得继续，不能因为六月收益更好或某年排名第一就替换。若新恢复层仍不能稳健超越黄金/现金，应先保留更简单防守基线，将恢复模块降级为研究，而不是继续叠加更多门槛掩盖失败。

完整account_metrics.csv含收益、年化、波动、夏普、Alpha/Beta、最大回撤与修复、换手及调仓频率。评价使用历史当时可得的中国1年期国债利率，基准510300日超额收益；现金实际不计息。新增与旧历史都已反复探索，不是新样本外；实盘和看板未变。

![现金回补与风险预算](cash_only_risk_budget.png)
'''
    cols=['pool','rule','account','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','turnover','rebalance_days','fees'];pct=['net_return','cagr','volatility','alpha','max_drawdown'];b=bridge[bridge.account.isin(['历史2020至2025','2026六月后'])&bridge.fee_case.eq('标准费用')];s=stress[stress.account.isin(['历史2020至2025','2026六月后'])]
    text=text.replace('{RUNS}',str(protocol['unique_new_cash_runs'])).replace('{RISKMODEL}',table(riskstats,['mean_equal_vol','mean_risk_vol'])).replace('{SHORT}',table(short.reset_index(),list(short.columns))).replace('{RISK}',table(risk,pct)).replace('{ANNUAL}',table(annual.reset_index(),ORDER)).replace('{BRIDGE}',table(b)).replace('{ROLL}',table(summary,['median_difference','mean_difference','q10','q90'])).replace('{SCREEN}',table(screen)).replace('{STRESS}',table(s[cols],pct)).replace('{PHASE}',table(phase,['continuous_June_return','cold_June_return']))
    (OUT/'保留黄金与现金回补风险预算优化.md').write_text(text,encoding='utf-8');assert '{SHORT}' not in text
    (OUT/'checks.json').write_text(json.dumps(dict(no_duplicate_accounts=True,all_named_final_values_verified=True,fee_schedules_verified=True,profit_cost_bridge_reconciled=True,risk_shares_max_error=float((weights.risk_share-.2).abs().max()),new_cash_accounts=protocol['unique_new_cash_runs'],no_live_change=True,no_new_OOS=True),indent=2),encoding='utf-8');print('CASH_ONLY_RISK_REVIEW_READY',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
