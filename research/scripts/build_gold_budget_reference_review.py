"""Report gold-reference refinements, older module and concentration in one changed decision."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_gold_budget_reference import ROOT,STORE,EXT,OUT,BASE,JOINT,SEP,ROBUST,SELF,MODELS,PURE

def table(d):
    x=d.copy()
    for c in ['net_return','cagr','volatility','alpha','max_drawdown',*MODELS,'gold_budget','mean_budget','net_increment']:
        if c in x:x[c]=x[c].map(lambda v:'—' if pd.isna(v) else f'{v:.2%}')
    for c in x.select_dtypes('float'):x[c]=x[c].map(lambda v:'—' if pd.isna(v) else f'{v:.3f}')
    return x.rename(columns={'pool':'样本池','rule':'规则','account':'独立账户','fee_case':'费用情景','net_return':'净收益','cagr':'年化','volatility':'年化波动','sharpe':'夏普','alpha':'年化Alpha','beta':'Beta','max_drawdown':'最大回撤','turnover':'单边换手倍数','rebalance_days':'实际调仓日','fees':'佣金元','net_increment':'净收益增量'}).to_markdown(index=False)

def main():
    m=pd.read_csv(OUT/'account_metrics.csv');n=pd.read_parquet(OUT/'nav.parquet');tr=pd.read_parquet(OUT/'trades.parquet');pn=pd.read_parquet(OUT/'pnl.parquet');risk=pd.read_csv(OUT/'gold_risk_estimates.csv');event=pd.read_csv(OUT/'single_gold_decision_ablation.csv');check=json.loads((OUT/'checks.json').read_text(encoding='utf-8'));keys=['pool','rule','account','fee_case']
    assert not m.duplicated(keys).any();last=n.sort_values('date').groupby(keys).tail(1).merge(m[keys+['final']],on=keys,validate='one_to_one');assert np.allclose(last.value,last.final,atol=1e-6);profit=pn.groupby(keys).pnl.sum().reset_index().merge(m[keys+['final']],on=keys,validate='one_to_one');assert np.allclose(profit.pnl,profit.final-10000,atol=1e-6)
    prev=pd.read_csv(ROOT/'research/results/compare_live_rule_gold_defense_results/account_metrics.csv');parity=[]
    for pool in ['实盘归档池','全目录动态池']:
        a=m[m.pool.eq(pool)&m.rule.eq(JOINT)&m.account.eq('2020至2025')&m.fee_case.eq('标准费用')].iloc[0];b=prev[prev.pool.eq(pool)&prev.rule.eq('仅黄金风险限仓')&prev.account.eq('2020至2025')&prev.fee_case.eq('标准费用')].iloc[0];assert np.isclose(a.final,b.final,atol=1e-6);parity.append(dict(pool=pool,account=a.account,final_difference=a.final-b.final))
    pd.DataFrame(parity).to_csv(OUT/'previous_account_parity.csv',index=False)
    baseline_actions=pd.read_csv(ROOT/'research/results/compare_live_rule_gold_defense_results/corporate_action_audit.csv');assert baseline_actions.known.all()
    targets=pd.read_parquet(OUT/'targets.parquet');module=targets[targets.pool.eq(PURE)&targets.rule.eq(BASE)];actions=[];dates=sorted(module.entry.unique());stops=dict(zip(dates,dates[1:]+[pd.Timestamp('2026-11-13')]))
    dividends=pd.read_parquet(STORE/'dividends.parquet')
    for r in module[module.weight.gt(0)].itertuples():
        d=pd.read_parquet(STORE/f'daily/{r.code}.parquet').set_index('date').sort_index();changes=d.index[d.adj_factor.diff().abs().gt(1e-9)&(d.index>r.entry)&(d.index<=stops[r.entry])]
        for date in changes:
            known=bool((dividends.ts_code.eq(r.code)&pd.to_datetime(dividends.ex_date).eq(date)).any());actions.append(dict(code=r.code,date=date,known_dividend=known));assert known
    pd.DataFrame(actions,columns=['code','date','known_dividend']).to_csv(OUT/'older_gold_action_audit.csv',index=False)
    ablation=pd.read_parquet(OUT/'decision_ablation_nav.parquet');original=n[n.pool.eq('实盘归档池')&n.rule.eq(JOINT)&n.account.eq('可得起点连续')&n.fee_case.eq('标准费用')].sort_values('date');no_path_change=[]
    for decision,g in ablation[ablation.account.eq('2020起连续')].groupby('reverted_entry'):
        g=g.sort_values('date')
        if np.allclose(g.value,original.value,atol=1e-8,rtol=0):no_path_change.append(str(pd.Timestamp(decision).date()))
    cat=pd.read_parquet(STORE/'catalog.parquet');gold=set(cat.loc[cat.name.str.contains('黄金ETF|上海金ETF',na=False),'ts_code']);pnl_groups={k:g for k,g in pn.groupby(keys)};trade_groups={k:g for k,g in tr.groupby(keys)};bridge=[]
    for (pool,rule,label,fee),z in pnl_groups.items():
        if rule==BASE or label not in ['历史截至2025','共同2022至2025','2026年内','早期2014至2018']:continue
        b=pnl_groups[pool,BASE,label,fee];ta=trade_groups.get((pool,rule,label,fee),tr.iloc[:0]);tb=trade_groups.get((pool,BASE,label,fee),tr.iloc[:0]);parts={}
        for asset,flag in [('gold',True),('industry',False)]:
            aa=z[z.code.isin(gold).eq(flag)];bb=b[b.code.isin(gold).eq(flag)];fa=ta.loc[ta.code.isin(gold).eq(flag),'fee'].sum();fb=tb.loc[tb.code.isin(gold).eq(flag),'fee'].sum();parts[asset+'_gross_increment']=aa.pnl.sum()+fa-bb.pnl.sum()-fb
        net=z.pnl.sum()-b.pnl.sum();feeDelta=ta.fee.sum()-tb.fee.sum();assert np.isclose(sum(parts.values())-feeDelta,net,atol=1e-6);bridge.append(dict(pool=pool,rule=rule,account=label,fee_case=fee,net_profit_increment=net,additional_fee=feeDelta,**parts))
    bridge=pd.DataFrame(bridge);bridge.to_csv(OUT/'profit_cost_bridge.csv',index=False)
    active=risk[risk.asset.eq('黄金')].groupby(['pool','rule']).agg(gold_months=('entry','size'),reduced_months=('gold_budget',lambda v:int(v.lt(1-1e-10).sum())),mean_budget=('gold_budget','mean'),minimum_budget=('gold_budget','min')).reset_index();active.to_csv(OUT/'effective_decision_counts.csv',index=False)
    std=m[m.coverage.eq('complete')&m.fee_case.eq('标准费用')];old=std[std.pool.ne(PURE)&std.account.eq('历史截至2025')];common=std[std.pool.ne(PURE)&std.account.eq('共同2022至2025')];year=std[std.pool.ne(PURE)&std.account.eq('2026年内')];pure=std[std.pool.eq(PURE)&std.account.isin(['早期2014至2018','黄金2019至2025','历史截至2025','2026年内'])]
    comparisons=[]
    for label in ['历史截至2025','历史截至2024','共同2022至2025','2026年内']:
        q=std[std.pool.ne(PURE)&std.account.eq(label)].pivot(index='pool',columns='rule',values='net_return')
        for pool,row in q.iterrows():
            for model in [SEP,ROBUST,SELF]:comparisons.append(dict(pool=pool,account=label,rule=model,net_increment=row[model]-row[JOINT]))
    comparisons=pd.DataFrame(comparisons);comparisons.to_csv(OUT/'increment_vs_current_gold_cap.csv',index=False)
    annual=std[std.account.str.match(r'20\d\d独立')].pivot(index=['pool','account'],columns='rule',values='net_return').reindex(columns=MODELS);annual.to_csv(OUT/'annual_returns.csv')
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,2,figsize=(16,10))
    for ax,(pool,label) in zip(axes.flat,[('实盘归档池','可得起点连续'),('实盘归档池','2026年内'),(PURE,'早期2014至2018'),(PURE,'可得起点连续')]):
        for model in MODELS:
            g=n[n.pool.eq(pool)&n.rule.eq(model)&n.account.eq(label)&n.fee_case.eq('标准费用')].sort_values('date');ax.plot(pd.to_datetime(g.date),g.value/10000,label=model)
        ax.set_title(pool+' '+label+'（独立1万元）');ax.legend(fontsize=8);ax.grid(alpha=.25);ax.tick_params(axis='x',rotation=20)
    fig.suptitle('黄金限仓的参考是否稳健：五个行业池＋更早独立黄金模块\n截至2026-11-13；旧历史研究，不是新增样本外');fig.tight_layout();fig.savefig(OUT/'gold_reference_review.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(14,7))
    q=risk[risk.pool.eq('实盘归档池')&risk.asset.eq('黄金')]
    for model in MODELS:
        z=q[q.rule.eq(model)].sort_values('entry');axes[0].plot(pd.to_datetime(z.entry),z.gold_budget,marker='.',label=model)
    axes[0].set_ylabel('黄金信号为正时的名义仓位');axes[0].legend(fontsize=8);axes[0].grid(alpha=.25)
    z=event[event.account.eq('2020起连续')].sort_values('reverted_entry');axes[1].bar(z.reverted_entry,z.single_decision_path_difference);axes[1].set_ylabel('撤销单次限仓后的期末差额，元');axes[1].tick_params(axis='x',rotation=20);axes[1].grid(alpha=.25);fig.tight_layout();fig.savefig(OUT/'gold_decision_concentration.png',dpi=150);plt.close(fig)
    check.update(curve_final_accounts_verified=len(last),profit_accounts_verified=len(profit),prior_goldcap_account_parity_verified=True,asset_profit_bridge_verified=True,inherited_industry_actions_checked=True,older_gold_actions_checked=True,nominal_reductions_with_no_continuous_account_path_change=no_path_change)
    (OUT/'checks.json').write_text(json.dumps(check,indent=2),encoding='utf-8')
    cols=['pool','rule','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','turnover','rebalance_days','fees']
    math=r'''令黄金、沪深300日简单收益为g、m，两个窗口L为252与60个交易日，最少共同观测200/50条。原联合版本沿用两资产Ledoit–Wolf矩阵的两窗平均C：

$$c^{joint}_{g,t}=\min\left(1,\sqrt{C_{m,m}/C_{g,g}}\right).$$

独立版本直接用黄金共同有效样本MLE方差、市场自身完整窗口MLE方差（分母n），定义

$$\bar v_g=\tfrac12(v_{g,252}+v_{g,60}),\qquad
\bar v_m=\tfrac12(v_{m,252}+v_{m,60}),$$

$$c^{sep}_{g,t}=\min\left(1,\sqrt{\bar v_m/\bar v_g}\right),\qquad
c^{robust}_{g,t}=\min\left(1,\sqrt{\bar v_m/\max(v_{g,252},v_{g,60})}\right).$$

黄金自身参考版本定义

$$c^{self}_{g,t}=\min\left(1,\sqrt{v_{g,252}/v_{g,60}}\right).$$

它在近期黄金波动高于长期时减仓，不依赖股票风险作为预算；长期波动也会升高，故它不是固定风险上限。其余两式同样只约束事前估计，不保证未来回撤有上限。252/60与预算选择是模型假设，不是最优收益推导。所有版本都将原黄金权重乘c，剩余现金，行业目标完全不动。'''
    oldcompare=comparisons[comparisons.account.eq('共同2022至2025')].groupby('rule').net_increment.apply(lambda s:int(s.gt(0).sum()))
    text=rf'''# 继续优化黄金限仓：先检验有效决策，再更换风险参考

研究日期2026-11-27，行情冻结2026-11-13以保持共同样本，非最新持仓建议。新增{check['new_unique_cash_ledgers']}个不同日期/费用账本；同日期年度/连续别名复用，不视作独立观察。此前研究和本轮都是反复旧历史探索，未修改实盘S001、脚本或看板。

## 1. 关键问题：上一版实际只有五次限仓

在实盘归档池2020—2026，黄金联合预算只在2024-06、2024-08、2025-11、2025-12、2026-03五个月把黄金仓位降到100%以下，2026仅三月改变。不能把83个月、七年账户或多个行业池当83次独立验证。

{table(active)}

逐个撤销一次历史限仓，重算真实现金账户：

{table(event)}

2026撤销三月决定后，整个当年目标序列与未限仓黄金现金完全相同，已经逐行核对。这说明今年净改善完全依赖这一项决定；并不能从一个有利事件推断普遍有效。单次撤销对长期期末差额含复利和整手影响，各项不要求相加等于总改良，不当作独立因果贡献。

在这笔2020起连续1万元账户中，撤销{'、'.join(no_path_change)}两次名义限仓，整条每日净值都没有变化；100份取整使名义权重微调没有实际路径差异。其他本金与起点未必如此，所以既不能把五次名义变化都当实际交易，也不能把本账户三次实际路径变化推广为所有资金规模。

## 2. 本轮只修改黄金风险参考

{math}

不改行业A、广度70%、黄金20/60正收益入场、历史流动性代表及月频执行；不增加月内止损或重新买入。黄金未合格时仍现金，高广度行业仍原A五档，不能用黄金风险模型解决行业暴跌或现金期间找机会。

## 3. 五个完整策略池与更早黄金模块

行业池沿用全目录1870/1848行情/673行业候选及归档池；完整动态历史2018六月起，73只行业代表/67指数键/28类/102月，实盘归档池2020起68只信号ETF/62原标识/28类/83月；固定2020/2021/2022初11/14/19类只向后运行。固定池共享全动态广度，数据分类和指数身份部分为静态代理，退市更名覆盖仍有限。实际成交代码及每账户产品数在trades.parquet和account_metrics.csv。不同池重叠且黄金多为同一底层资产轨迹，不是独立市场。

黄金独立模块从{check['pure_gold_first_entry']}起，先按当时20日流动性选择黄金代表，再要求全部候选共同具备200/50风险观测。暖机不足月份明确排除于共同模块起点，详见older_gold_coverage.csv；16个黄金产品不是16个独立黄金市场。该模块没有行业A与广度，不能说完整ETF策略从2014就可交易，2010请求仍记不足。

## 4. 旧历史主要证据

各池可得起点至2025；起点不同，不拿累计收益直接排名：

{table(old[cols])}

共同2022—2025：

{table(common[cols])}

三种新参考相对旧联合预算，在共同旧日期净收益提高的池数：{'；'.join(f'{k} {int(v)}/5池' for k,v in oldcompare.items())}。仅是收益方向计数，不是显著性或独立样本。

## 5. 2026特殊阶段单列

{table(year[cols])}

当前实盘归档池：黄金现金、旧联合、独立市场、较高风险、黄金自身参考的2026收益依次为9.85%、17.37%、18.83%、20.22%、15.86%；回撤21.00%、10.50%、9.07%、8.97%、12.60%。但2020—2025收益依次238.35%、237.06%、232.56%、230.58%、227.35%。近五/三/一年包含同一次2026三月事件，不能据其同时改善就当三次独立确认。

近五/三/一年、2026前五月、六月及逐年完整指标在account_metrics.csv。各期独立本金、不继承仓位；新六月账户可能因原黄金趋势不合格持续现金，不能当作对已有五月仓位零损失的保证。2018/2014首年只是部分年份，2026截至11月13日，年化数值受短样本影响。

## 6. 更早独立黄金模块：不要把资产行情当模型能力

{table(pure[['account',*cols[1:]]])}

这不是股票策略全历史；黄金收益仍主要依赖黄金价格趋势。所有版本同用20/60方向过滤，未在本轮证明方向过滤优于常持黄金。前序2013起黄金常持与趋势比较保留，不因新的风险形式而抹去其反例。

## 7. 成本、资产来源与执行边界

全部资金账本1万元、100份、双边万五最低5元、ETF零印花税、现金实际利息0、期末不强制清仓。起点不在月初则等待计划成交，首交易日边界按真实交易日判定；Sharpe与Alpha用历史当时可见中国1年国债，股票基准510300，黄金模块Alpha只是对股票的统计截距，不是纯黄金择时Alpha。回撤峰/谷/修复与时长、换手、实际调仓日全保留。

双倍费用万十/最低10元实际重算资金与整手：

{table(m[m.coverage.eq('complete')&m.fee_case.eq('双倍费用')&m.account.isin(['历史截至2025','2026年内'])][['pool','rule','account','net_return','sharpe','max_drawdown','fees']])}

净利润差=黄金毛差＋行业毛差−额外费用，完整对平表见profit_cost_bridge.csv。行业目标未变，但前期黄金损益会改变以后投入本金，故行业毛差并不表示A改善。只有旧联合版本在上一轮完成延迟一天及15bp组合压力；本轮新形式仅做双倍费用，不能把旧压力成绩套过来。

价格读取缓存与未改参考账本已在实盘池2020—2025的净值、交易、每日盈亏、持仓逐表完全核对；这只是加速，不是改变成交假设。实际订单均要求当日真实报价/正成交量，报价缺口单列held_quote_gaps.csv。历史分类、估计噪声及黄金单事件依赖仍是重要限制。

## 8. 如何使用本轮结果

优先看截至2025、早期黄金和失败年份；不能因为2026收益或回撤更漂亮就升级。更换参考若明显少赚旧行情，应保留为不同风险取舍，不称收益全面优化。原联合预算也只属研究候选，五次决策不足以确认稳定优势。继续冻结基本形式、保留所有失败结果，积累后续未见行情；不把频繁换参数当持续进步。

![黄金风险参考与早期账户](gold_reference_review.png)

![决策数量与撤销实验](gold_decision_concentration.png)
'''
    (OUT/'黄金风险参考优化与单事件依赖检验.md').write_text(text,encoding='utf-8');print('GOLD_REFERENCE_REVIEW_READY',flush=True)

if __name__=='__main__':main()
