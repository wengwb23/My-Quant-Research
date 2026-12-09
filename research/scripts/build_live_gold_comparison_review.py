"""Report controlled defense replacement and a gold-only risk-budget ablation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from compare_live_rule_gold_defense import ROOT,EXT,OUT,LIVE,FULL,ORIGINAL,GOLD,CAP

def table(d):
    x=d.copy()
    for c in ['net_return','cagr','volatility','alpha','max_drawdown',ORIGINAL,GOLD,CAP,'continuous_June_return','cold_June_return']:
        if c in x:x[c]=x[c].map(lambda v:'—' if pd.isna(v) else f'{v:.2%}')
    for c in x.select_dtypes('float'):x[c]=x[c].map(lambda v:'—' if pd.isna(v) else f'{v:.3f}')
    return x.rename(columns={'pool':'样本池','rule':'规则','account':'独立账户','fee_case':'费用情景','net_return':'净收益','cagr':'年化','volatility':'年化波动','sharpe':'夏普','alpha':'年化Alpha','beta':'Beta','max_drawdown':'最大回撤','turnover':'单边换手倍数','rebalance_days':'实际调仓日','fees':'佣金元','continuous_June_return':'年初账户六月后收益','cold_June_return':'六月新账户收益'}).to_markdown(index=False)

def main():
    m=pd.read_csv(OUT/'account_metrics.csv');n=pd.read_parquet(OUT/'nav.parquet');tr=pd.read_parquet(OUT/'trades.parquet');pnl=pd.read_parquet(OUT/'pnl.parquet');checks=json.loads((OUT/'checks.json').read_text(encoding='utf-8'))
    key=['pool','rule','account','fee_case'];assert not m.duplicated(key).any();last=n.sort_values('date').groupby(key).tail(1).merge(m[key+['final']],on=key,validate='one_to_one');assert np.allclose(last.value,last.final)
    profit=pnl.groupby(key).pnl.sum().reset_index().merge(m[key+['final']],on=key,validate='one_to_one');assert np.allclose(profit.pnl,profit.final-10000,atol=1e-6)
    t=pd.read_parquet(OUT/'targets.parquet');cat=pd.read_parquet(ROOT/'data/etf_full_history_2010/catalog.parquet');gold=set(cat.loc[cat.name.str.contains('黄金ETF|上海金ETF',na=False),'ts_code'])
    goldmonth=set(map(tuple,t[t.rule.eq(GOLD)&t.code.isin(gold)&t.weight.gt(0)][['pool','entry']].to_numpy()))
    a=t[t.rule.eq(CAP)&~pd.Series(list(zip(t.pool,t.entry)),index=t.index).isin(goldmonth)][['pool','entry','code','weight']].sort_values(['pool','entry','code']).reset_index(drop=True);b=t[t.rule.eq(GOLD)&~pd.Series(list(zip(t.pool,t.entry)),index=t.index).isin(goldmonth)][['pool','entry','code','weight']].sort_values(['pool','entry','code']).reset_index(drop=True);pd.testing.assert_frame_equal(a,b)
    std=m[m.coverage.eq('complete')&m.fee_case.eq('标准费用')];primary=std[std.pool.isin([LIVE,FULL])];annual=primary[primary.account.str.match(r'20\d\d独立')].pivot(index=['pool','account'],columns='rule',values='net_return');annual.to_csv(OUT/'annual_returns.csv')
    phases=[]
    for (pool,rule,fee),g in n[n.account.eq('2026年内')].groupby(['pool','rule','fee_case']):
        z=g.set_index('date').value.sort_index();before=z.loc[:'2026-05-31'].iloc[-1];cold=std[std.pool.eq(pool)&std.rule.eq(rule)&std.account.eq('2026六月起')]
        if fee!='标准费用' or not len(cold):continue
        phases.append(dict(pool=pool,rule=rule,continuous_June_return=z.iloc[-1]/before-1,cold_June_return=cold.iloc[0].net_return,inherited_June1_PnL=z.at[pd.Timestamp('2026-06-01')]-before))
    phase=pd.DataFrame(phases);phase.to_csv(OUT/'june_cold_vs_continuous.csv',index=False)
    pnl_groups={k:g for k,g in pnl.groupby(key)};trade_groups={k:g for k,g in tr.groupby(key)};bridge=[]
    for (pool,rule,label,fee),z in pnl_groups.items():
        if rule==ORIGINAL or label not in ['2020至2025','共同2022至2025','2026年内']:continue
        baseline=GOLD if rule==CAP else ORIGINAL
        if (pool,baseline,label,fee) not in pnl_groups:continue
        b=pnl_groups[pool,baseline,label,fee];ta=trade_groups.get((pool,rule,label,fee),tr.iloc[:0]);tb=trade_groups.get((pool,baseline,label,fee),tr.iloc[:0]);parts={}
        for asset,flag in [('gold',True),('industry',False)]:
            aa=z[z.code.isin(gold).eq(flag)];bb=b[b.code.isin(gold).eq(flag)];fa=ta.loc[ta.code.isin(gold).eq(flag),'fee'].sum();fb=tb.loc[tb.code.isin(gold).eq(flag),'fee'].sum();parts[asset+'_gross_increment']=aa.pnl.sum()+fa-bb.pnl.sum()-fb
        feeDelta=ta.fee.sum()-tb.fee.sum();delta=z.pnl.sum()-b.pnl.sum();assert np.isclose(sum(parts.values())-feeDelta,delta,atol=1e-6);bridge.append(dict(pool=pool,rule=rule,baseline=baseline,account=label,fee_case=fee,net_profit_increment=delta,additional_fee=feeDelta,**parts))
    bridge=pd.DataFrame(bridge);bridge.to_csv(OUT/'profit_cost_bridge.csv',index=False)
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,2,figsize=(16,10))
    for ax,(pool,label) in zip(axes.flat,[(LIVE,'2020至2025'),(LIVE,'2026年内'),(FULL,'2020至2025'),(FULL,'2026年内')]):
        for rule in [ORIGINAL,GOLD,CAP]:
            q=n[n.pool.eq(pool)&n.rule.eq(rule)&n.account.eq(label)&n.fee_case.eq('标准费用')].sort_values('date');ax.plot(pd.to_datetime(q.date),q.value/10000,label=rule)
        ax.set_title(pool+' '+label+'（各自1万元）');ax.legend(fontsize=9);ax.grid(alpha=.25);ax.tick_params(axis='x',rotation=20)
    fig.suptitle('只更换弱市防守，再单独控制黄金风险\n价格冻结2026-11-13；实盘规则回放，不是券商实际收益');fig.tight_layout();fig.savefig(OUT/'live_gold_comparison.png',dpi=150);plt.close(fig)
    live=primary[primary.pool.eq(LIVE)&primary.account.eq('2020至2025')].set_index('rule');live2026=primary[primary.pool.eq(LIVE)&primary.account.eq('2026年内')].set_index('rule')
    targetcheck=pd.read_csv(EXT/'legacy_parity.csv');counts=targetcheck.targets_match.sum()
    representatives=pd.read_parquet(EXT/'industry_representatives.parquet');coverage=[];period_coverage=[]
    for pool,scope,index_key in [(LIVE,'原720重建遗留版','benchmark_key'),(FULL,'全目录分类纠正版','canonical_index')]:
        z=representatives[representatives.scope.eq(scope)&representatives.entry.ge('2020-01-01')]
        per=z.groupby('entry').agg(ETFs=('code','nunique'),industries=('category','nunique'),index_ids=(index_key,'nunique'))
        period_coverage.extend(per.reset_index().assign(pool=pool).to_dict('records'))
        coverage.append(dict(pool=pool,months=len(per),signal_ETFs=z.code.nunique(),index_ids=z[index_key].nunique(),categories=z.category.nunique(),min_monthly_industries=per.industries.min(),max_monthly_industries=per.industries.max(),ETF_months=len(z),actual_traded_ETFs=tr.loc[tr.pool.eq(pool),'code'].nunique()))
    coverage=pd.DataFrame(coverage);coverage.to_csv(OUT/'coverage_summary.csv',index=False);pd.DataFrame(period_coverage).to_csv(OUT/'monthly_coverage.csv',index=False)
    adverse=pd.read_csv(OUT/'adverse_execution_metrics.csv') if (OUT/'adverse_execution_metrics.csv').exists() else pd.DataFrame()
    checks.update(saved_curve_final_accounts_checked=len(last),profit_accounts_checked=len(profit),industry_and_cash_targets_unchanged_by_gold_cap=True,profit_cost_bridge_reconciled=True)
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    cols=['pool','rule','account','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','turnover','rebalance_days','fees']
    math_block='黄金与沪深300日收益分别为g、m，在信号日含当日252及60日共同完整样本，用Ledoit–Wolf联合收缩协方差，最少200/50条。取两窗平均矩阵C：\n\n$$C_t=\\tfrac12(C_{252,t}+C_{60,t}),\\qquad\nc_{g,t}=\\min\\left(1,\\sqrt{(C_t)_{m,m}/(C_t)_{g,g}}\\right).$$\n\n黄金信号为正时，目标为\\(c_{g,t}\\)黄金及\\(1-c_{g,t}\\)现金；信号不合格仍现金，行业目标不改变。这个公式沿用已研究风险层以隔离只改黄金的效果，联合收缩的市场方差仍会受黄金集合影响；它不是纯市场风险估计，也不是最佳收益的理论答案。只约束事前估计方差，不保证实际回撤上限。\n\n'
    text=rf'''# 黄金现金与现行广度择势：规则对照与黄金风险改良

研究日期2026-11-27，行情继续冻结2026-11-13以保持共同样本，不是今天最新。新增{checks['unique_new_ledgers']}个不同日期/费用账本，年度及连续相同起止复用。旧历史反复检验，不是新增样本外；实盘脚本、S001及看板未改。

## 核心结论与准确比较对象

现行S001低广度选五只低波行业ETF各20%；高广度原A双窗选择、五档30/25/20/15/10%。黄金现金版本只把低广度改成黄金20/60日收益均正才持有，否则现金，高广度行业规则不动，按月成交。

在实盘归档池中，2020—2025原策略净收益{live.at[ORIGINAL,'net_return']:.2%}、黄金现金{live.at[GOLD,'net_return']:.2%}；2026年内则分别{live2026.at[ORIGINAL,'net_return']:.2%}和{live2026.at[GOLD,'net_return']:.2%}。因此不能称黄金现金在所有阶段优于原策略。

只限制黄金、保留行业原仓位的改良候选，在同一实盘池2020—2025净{live.at[CAP,'net_return']:.2%}，旧收益代价较小；2026年内{live2026.at[CAP,'net_return']:.2%}，最大回撤{live2026.at[CAP,'max_drawdown']:.2%}，改善黄金现金的商品波动损失，但今年仍落后原行业策略。它值得优先保留研究，尚非全面占优的实盘升级。

此前182.00%是全目录分类纠正研究池的2020—2025黄金现金收益，不是这里实盘归档池的238.35%。两个池的辅助数据资格、分类、指数去重和广度都会改变选择，不能混用成绩。

“实盘归档池”指当前程序所保留的原720只元数据历史选择池，2020—2026共83个月当时归档持仓，已由重建比对（全历史{int(counts)}个目标一致）支持。这里是按现行规则回放的模拟账户，不是用户券商真实成交收益。扩大后的ETF池按程序只对扩容之后的新信号生效，不能事后倒灌旧月。“全目录动态池”另作更广市场研究，保留分类纠正、取消辅助因子缺失门槛等差异，不能把其旧收益直接当作实盘成绩。

## 同池、同日期、同费用比较

{table(primary[primary.account.isin(['2020至2025','近5年','近3年','近1年','2026年内','2026六月起'])][cols])}

行业配置选择相同不代表最终投入金额相同：防守盈亏会改变下次A投入的本金。黄金现金相对原版的收益变化来自跨资产暴露、空仓和交易费用，不能说A变准。高广度A与低广度信号均不使用未来价格。

## 逐年独立1万元：哪里有效，哪里少赚

{table(annual.reset_index())}

对2022、2023、2024和2026必须分别看，不能仅用多年累计掩盖反弹机会成本。黄金能有自身上涨周期，也可能出现大跌；现金能避免继续承担风险，但没有收益且会错过反弹。

## 新改良：只限制黄金，不削弱行业进攻

此前“行业和黄金都限仓”在2026降低回撤，但行业减仓也少赚。本轮做单一模块拆解：行业仍原A和原五档，只有黄金投入比例被历史风险约束缩小，剩余现金。月内不交易、不换行业、不加止损点。

{math_block}

该改动是在看到上一轮资产损益后提出的探索，不是预先完全固定的样本外检验。若旧历史收益减少，不能因2026较好就升级实盘；若多个池改善，也要承认池之间重叠及黄金周期依赖。

新增固定行业池对照，同一2022—2025及2026：

{table(std[~std.pool.isin([LIVE,FULL])&std.account.isin(['共同2022至2025','2026年内'])][cols])}

## 成本与真实资产盈亏

全部独立本金1万元、100份、双边万五/每笔最低5元、ETF零印花税、现金不计息、期末不强制清仓；起点不是调仓日就等下一个计划日。双倍费用万十/最低10元另测。Sharpe/Alpha用当时可知中国1年期国债；Alpha/Beta以510300为参考，不是纯选行业能力。最大回撤与修复、换手及调仓完整指标均见account_metrics.csv。

{table(m[m.coverage.eq('complete')&m.fee_case.eq('双倍费用')][cols])}

{table(bridge[(bridge.pool==LIVE)&(bridge.fee_case=='标准费用')])}

上述净增量=行业毛变化＋黄金毛变化−额外佣金，逐账户核对，但含后续本金与取整路径变化，不是独立因果Alpha。黄金现金相对原版比较；仅黄金限仓则相对黄金现金比较，以分离新增改动。

本轮另对两池三规则各重算2020—2025和2026，额外12个账本，双边万十/最低10元、推迟一个交易日、买入提高15bp/卖出降低15bp，持仓仍按真实收盘估值、成交差额入损益；信号和风险权重冻结在原信号日，不使用延迟日信息重新拟合：

{table(adverse[cols]) if len(adverse) else '组合执行压力尚未完成，不声称通过。'}

该组合同时改变费用、成交时刻和价差，不能把其收益差全部称手续费影响。未模拟涨跌停排队、盘口深度和实际成交能力。

## 六月新开户与已有持仓

{table(phase)}

新现金账户六月0不能当作提前躲过已持仓者六月首日卖出前的损失；真实实盘账户还须提供实际持仓和成交才能评价。

## 数据覆盖与不足

研究基线为全目录1870、1848有报价、673分类纠正行业候选；扩展动态历史含73代表ETF/67历史指数键/28类/102月，黄金16产品。实盘归档池与全目录池不是同一个池，归档辅助因子非缺失门槛、指数身份与分类口径不同。归档行业月规模可由源industry_representatives.parquet的原720重建遗留版查得；各目标及实际成交代码全量保存在targets.parquet、trades.parquet，每账户实际ETF数在指标表。

本轮直接比较的2020起信号池如下，逐期规模见monthly_coverage.csv。实盘归档池按原benchmark文字标识去重，全目录按纠正的canonical标识去重，指数标识数不能跨口径视为精确指数数量：

{table(coverage)}

2010同定义行业ETF不足保留，不补造历史。元数据分类与部分指数身份仍是静态代理，退市更名覆盖有局限；更多产品不是更多独立周期。持仓期复权变化均查已知行动，原始报价缺口见held_price_gaps.csv，若有则沿用前价估值，所有实际模拟订单均须有当日报价与正成交量。

## 如何继续改良

1. 先保留原A进攻，只研究黄金仓位这一项；当前黄金单模块限仓比同时削减行业仓位更符合保留上涨收益的目标。它降低风险暴露，不是增强A的预测力。
2. 新候选的主要有利时期是2026特殊黄金波动，2022—2025多池对照收益略降，不能把同一黄金价格轨迹的多池重复当独立证据。下一步冻结20/60、70%及风险公式，按后续未见行情继续检验，不再针对今年挑阈值。
3. 高广度行业突然下跌仍会损失，黄金限仓不覆盖该分支；黄金有强上涨时也可能少赚。先接受并量化这两种代价，再决定是否改变实盘，不承诺穿越所有行情。

![同池比较](live_gold_comparison.png)
'''
    (OUT/'黄金现金与现行广度择势的比较及改良.md').write_text(text,encoding='utf-8');print('LIVE_GOLD_REVIEW_READY',flush=True)

if __name__=='__main__':main()
