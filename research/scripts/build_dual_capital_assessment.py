"""Evaluate capital-robust defense, insurance and execution claims separately."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_dual_capital_strategy_audit import ROOT,OUT,PREV,EXEC,ORIG,GOLD,CAP,LIVE,FULL,CAPITALS

def table(d):
    x=d.copy()
    pct=['net_return','cagr','volatility','alpha','max_drawdown','net_increment','median_increment','fee_initial_capital_ratio','drawdown_change','continuous_June_return','cold_June_return','max_abs_target_weight_error']
    for c in pct:
        if c in x:x[c]=x[c].map(lambda v:'—' if pd.isna(v) else f'{v:.2%}')
    for c in x.select_dtypes('float'):x[c]=x[c].map(lambda v:'—' if pd.isna(v) else f'{v:.3f}')
    return x.rename(columns={'pool':'样本池','rule':'规则','execution':'执行','capital':'本金元','account':'独立账户','fee_case':'费用情景','net_return':'净收益','cagr':'年化','volatility':'年化波动','sharpe':'夏普','alpha':'年化Alpha','beta':'Beta','max_drawdown':'最大回撤','turnover':'单边换手倍数','rebalance_days':'实际调仓日','fees':'实际佣金元','net_increment':'净收益增量','median_increment':'增量中位数','fee_initial_capital_ratio':'累计佣金/初始本金','drawdown_change':'回撤变化','continuous_June_return':'年初账户六月后收益','cold_June_return':'六月新账户收益'}).to_markdown(index=False)

def main():
    m=pd.read_csv(OUT/'account_metrics.csv');n=pd.read_parquet(OUT/'nav.parquet');tr=pd.read_parquet(OUT/'trades.parquet');pnl=pd.read_parquet(OUT/'detail_pnl.parquet');roll=pd.read_csv(OUT/'quarterly_accounts.csv');drift=pd.read_csv(OUT/'allocation_drift.csv');checks=json.loads((OUT/'checks.json').read_text(encoding='utf-8'));keys=['pool','rule','execution','capital','account','fee_case']
    assert not m.duplicated(keys).any();valid=m[m.coverage.eq('complete')];assert set(valid.capital)==set(CAPITALS)
    paired=valid.groupby(['pool','rule','execution','account','fee_case']).capital.nunique();assert paired.eq(2).all()
    assert np.allclose(valid.final/valid.capital-1,valid.net_return)
    last=n.sort_values('date').groupby(keys).tail(1).merge(valid[keys+['final']],on=keys,validate='one_to_one');assert np.allclose(last.value,last.final)
    profit=pnl.groupby(keys).pnl.sum().reset_index().merge(valid[keys+['final']],on=keys,validate='one_to_one');assert np.allclose(profit.pnl,profit.final-profit.capital,atol=1e-6)
    # Check that the expanded evaluation reproduces both previously published 10000 variants.
    ref=pd.read_csv(PREV/'account_metrics.csv');oldexec=pd.read_csv(EXEC/'account_metrics.csv');oldexec.rule=oldexec.rule.replace({'仅黄金联合风险预算':CAP});parity=[]
    for r in valid[valid.capital.eq(10000)&valid.pool.isin([LIVE,FULL])&valid.account.isin(['2020至2025','2026年内','近3年'])&valid.fee_case.eq('标准费用')].itertuples():
        source=ref if r.execution=='严格调仓' else oldexec
        z=source[source.pool.eq(r.pool)&source.rule.eq(r.rule)&source.account.eq(r.account)&source.fee_case.eq(r.fee_case)]
        if r.execution!='严格调仓':z=z[z.execution.eq(r.execution)]
        assert len(z)==1 and np.isclose(r.final,z.iloc[0].final,atol=1e-6);parity.append(dict(pool=r.pool,rule=r.rule,execution=r.execution,account=r.account,final_difference=r.final-z.iloc[0].final))
    pd.DataFrame(parity).to_csv(OUT/'previous_10000_parity.csv',index=False)
    std=valid[valid.fee_case.eq('标准费用')];primary=std[std.pool.isin([LIVE,FULL])];old=primary[primary.account.eq('2020至2025')];year=primary[primary.account.eq('2026年内')]
    assess=[]
    for pool in [LIVE,FULL]:
        for capital in CAPITALS:
            for label in ['2020至2025','2026年内','近5年','近3年','近1年']:
                z=std[std.pool.eq(pool)&std.capital.eq(capital)&std.account.eq(label)&std.execution.eq('严格调仓')].set_index('rule')
                for improved,base in [(GOLD,ORIG),(CAP,GOLD)]:
                    a,b=z.loc[improved],z.loc[base];assess.append(dict(pool=pool,capital=capital,account=label,improved=improved,baseline=base,net_increment=a.net_return-b.net_return,sharpe_change=a.sharpe-b.sharpe,drawdown_change=a.max_drawdown-b.max_drawdown,fees_saved_CNY=b.fees-a.fees,fee_initial_capital_ratio=a.fees/capital,beta_change=a.beta-b.beta))
    assess=pd.DataFrame(assess);assess.to_csv(OUT/'layer_improvement_pairs.csv',index=False)
    # Execution and the non-fee path must be expressed in each account's actual capital.
    kk=['pool','rule','capital','account','fee_case'];q=valid[valid.rule.ne(ORIG)].pivot(index=kk,columns='execution',values=['net_return','fees','orders','max_drawdown'])
    ex=pd.DataFrame(index=q.index);ex['net_increment']=q.net_return['过滤被动500']-q.net_return['严格调仓'];ex=ex.reset_index();ex['net_increment_CNY']=ex.net_increment*ex.capital;ex['fee_saving_CNY']=(q.fees['严格调仓']-q.fees['过滤被动500']).to_numpy();ex['gross_path_CNY']=ex.net_increment_CNY-ex.fee_saving_CNY;ex['orders_saved']=(q.orders['严格调仓']-q.orders['过滤被动500']).to_numpy();ex.to_csv(OUT/'execution_cost_path_pairs.csv',index=False)
    rq=roll.pivot(index=['pool','rule','capital','years','requested_start','requested_end'],columns='execution',values=['net_return','max_drawdown','fees']);rp=pd.DataFrame(index=rq.index);rp['net_increment']=rq.net_return['过滤被动500']-rq.net_return['严格调仓'];rp['drawdown_change']=rq.max_drawdown['过滤被动500']-rq.max_drawdown['严格调仓'];rp['fee_saving_CNY']=rq.fees['严格调仓']-rq.fees['过滤被动500'];rp=rp.reset_index();rp.to_csv(OUT/'quarterly_pairs.csv',index=False)
    rs=rp.groupby(['pool','rule','capital','years']).agg(windows=('net_increment','size'),wins=('net_increment',lambda v:int(v.gt(1e-9).sum())),losses=('net_increment',lambda v:int(v.lt(-1e-9).sum())),ties=('net_increment',lambda v:int(v.abs().le(1e-9).sum())),median_increment=('net_increment','median'),worst_increment=('net_increment','min'),worse_drawdown=('drawdown_change',lambda v:int(v.lt(-1e-9).sum()))).reset_index();rs.to_csv(OUT/'quarterly_summary.csv',index=False)
    annual=std[std.pool.isin([LIVE,FULL])&std.account.str.match(r'20\d\d独立$')];annual.to_csv(OUT/'annual_accounts.csv',index=False)
    phase=[]
    for (pool,rule,execution,capital),g in n[n.account.eq('2026年内')&n.fee_case.eq('标准费用')].groupby(['pool','rule','execution','capital']):
        z=g.set_index('date').value.sort_index();start=z.loc[:'2026-05-31'].iloc[-1];cold=std[std.pool.eq(pool)&std.rule.eq(rule)&std.execution.eq(execution)&std.capital.eq(capital)&std.account.eq('2026六月起')].iloc[0]
        phase.append(dict(pool=pool,rule=rule,execution=execution,capital=capital,continuous_June_return=z.iloc[-1]/start-1,cold_June_return=cold.net_return,June1_inherited_PnL=z.at[pd.Timestamp('2026-06-01')]-start))
    phase=pd.DataFrame(phase);phase.to_csv(OUT/'june_cold_vs_continuous.csv',index=False)
    ds=drift[drift.account.isin(['2020至2025','2026年内'])&drift.fee_case.eq('标准费用')].groupby(['pool','rule','execution','capital','account']).max_abs_target_weight_error.max().reset_index();ds.to_csv(OUT/'allocation_precision_summary.csv',index=False)
    # An old-history layered gross/fee bridge: prices, dividends and known fees only.
    cat=pd.read_parquet(ROOT/'data/etf_full_history_2010/catalog.parquet');goldcodes=set(cat.loc[cat.name.str.contains('黄金ETF|上海金ETF',na=False),'ts_code']);pg={k:g for k,g in pnl.groupby(keys)};tg={k:g for k,g in tr.groupby(keys)};bridge=[]
    for k,z in pg.items():
        pool,rule,execution,capital,label,fee=k
        if execution!='严格调仓' or rule==ORIG:continue
        base=ORIG if rule==GOLD else GOLD;bk=(pool,base,'严格调仓',capital,label,fee);b=pg[bk];ta=tg.get(k,tr.iloc[:0]);tb=tg.get(bk,tr.iloc[:0]);gross={}
        for asset,flag in [('gold',True),('industry',False)]:
            a=z[z.code.isin(goldcodes).eq(flag)];bb=b[b.code.isin(goldcodes).eq(flag)];fa=ta.loc[ta.code.isin(goldcodes).eq(flag),'fee'].sum();fb=tb.loc[tb.code.isin(goldcodes).eq(flag),'fee'].sum();gross[asset+'_gross_increment']=a.pnl.sum()+fa-bb.pnl.sum()-fb
        fees=ta.fee.sum()-tb.fee.sum();net=z.pnl.sum()-b.pnl.sum();assert np.isclose(sum(gross.values())-fees,net,atol=1e-6);bridge.append(dict(pool=pool,capital=capital,rule=rule,baseline=base,account=label,fee_case=fee,net_increment_CNY=net,extra_fees_CNY=fees,**gross))
    pd.DataFrame(bridge).to_csv(OUT/'asset_profit_cost_bridge.csv',index=False)
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,2,figsize=(16,10))
    for ax,(capital,label) in zip(axes.flat,[(10000,'共同2020起连续'),(100000,'共同2020起连续'),(10000,'2026年内'),(100000,'2026年内')]):
        for rule,execution in [(ORIG,'严格调仓'),(GOLD,'严格调仓'),(CAP,'严格调仓'),(CAP,'过滤被动500')]:
            g=n[n.pool.eq(LIVE)&n.rule.eq(rule)&n.execution.eq(execution)&n.capital.eq(capital)&n.account.eq(label)&n.fee_case.eq('标准费用')].sort_values('date');ax.plot(pd.to_datetime(g.date),g.value/capital,label=rule+('＋500过滤' if execution!='严格调仓' else ''))
        ax.set_title(f'实盘归档池 {capital/10000:g}万元 {label}');ax.grid(alpha=.25);ax.legend(fontsize=8);ax.tick_params(axis='x',rotation=20)
    fig.suptitle('双本金独立账本：比较策略机制与整手/佣金效应\n归一化净值只用于画图，份额和费用各自重算；截至2026-11-13');fig.tight_layout();fig.savefig(OUT/'dual_capital_nav.png',dpi=150);plt.close(fig)
    checks.update(paired_capital_groups_verified=len(paired),curve_final_accounts_checked=len(last),detail_profit_accounts_checked=len(profit),previous10000_accounts_matched=len(parity),all_account_labels_unique=True,quarter_accounts=len(roll),capital_return_denominators_verified=True)
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    cols=['capital','rule','execution','account','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','turnover','rebalance_days','fees']
    body=rf'''# 双本金复核：策略改善是否足够好

研究日期2026-11-27。按新约定，所有区间、年度和压力配置均分别以1万元、10万元实际重算；固定500元门槛、最低5元佣金与100份单位不随本金暗改。不是把1万元曲线乘十。行情冻结至2026-11-13，保持共同日期，非今天最新。S001、实盘与看板未改。

## 本轮结论：有实质防守改善，未到全面收益升级

- 黄金现金的长期优势跨本金保留：实盘池2020—2025，1万元原策略149.53%、黄金现金238.35%；10万元分别187.49%、260.53%。原策略回撤约23.5%，黄金现金约14.85%—14.88%。更大本金下收益优势仍保留，说明不完全依赖1万元最低佣金和整手；但优势从88.82缩到73.04个百分点，费用和实际持仓会放大部分小本金差异。
- 黄金限仓主要是一层保险：1万元2026收益9.85%→17.37%、回撤21.00%→10.50%；10万元10.99%→17.55%、回撤21.63%→12.48%。两档方向一致，但仍是同一个三月事件，不增加独立市场证据。旧2020—2025限仓略少赚，不能称额外稳定Alpha。
- 不能把“防守改善”当“所有行情更优”：2026原策略分别23.57%/27.37%，均高于黄金限仓；近三年原策略也在两档下赚得更多。保留原策略作为进攻基准，黄金现金/限仓作为防守候选，尚不足以全面替换实盘。
- 500过滤只是小额执行偏好：限仓版旧1万元多25.90元、10万元多27.94元；近三年1万元增量6.107个百分点、10万元仅0.030个百分点。10万元旧季度一年17窗口零胜1负16平、两年1胜1负15平，中位数均0，不能把个别取整路径当模型能力。

新增主账本{checks['main_unique_cash_runs']}个、10万元滚动账本{checks['new_quarter_cash_runs']}个，复用此前272个1万元滚动账户；重复时间、池和资本场景不当新增样本外。旧数据上“足够好”的结论只能限定为值得保留的防守方案，尚不支持跨行情最大超额收益保证。

## 判断标准

分别评价三个目标，避免混淆：黄金现金是否改善弱市资产配置；黄金限仓是否以可接受的旧收益代价减少商品风险；500过滤是否只省小钱或产生不稳定的份额路径。不能要求所有行情都胜出，也不能仅用今年三月挑版本。两种本金是执行稳健性检验，不是两个独立市场样本。

## 1. 主比较：同实盘归档池、同日期

2020—2025及2026年内，各区间独立起步：

{table(primary[primary.pool.eq(LIVE)&primary.account.isin(['2020至2025','2026年内'])][cols])}

此前较大本金会减轻最低佣金与整手现金误差，但也可能改变名次间的实际暴露；不能把1万元收益差直接推广到10万元。更大本金同样不能消除市场周期、黄金单事件和分类偏差。

## 2. 第一层：黄金现金替代低波股票

按同本金与日期比较净收益、夏普、回撤、费用和Beta变化：

{table(assess[assess.improved.eq(GOLD)&assess.account.isin(['2020至2025','2026年内'])])}

黄金现金相对原版改变的是弱市资产敞口与成本，不是A预测力增强。看旧历史与不同年份，再看今年是否付出反弹机会成本。混合资产相对510300的Alpha是统计回归截距，不是纯选行业能力。

## 3. 第二层：仅黄金限仓

{table(assess[assess.improved.eq(CAP)&assess.account.isin(['2020至2025','2026年内'])])}

上一轮确认实盘池只有五次名义限仓，2026收益改善来自三月一次变化；多个池、近一年/三年/五年都会重复包含该事件。跨本金保留效果可排除“完全由1万元整手造成”的解释，但不能证明跨市场周期稳健。行业进攻未变，高广度暴跌仍无额外保护。

## 4. 第三层：500元被动过滤

{table(ex[ex.pool.eq(LIVE)&ex.fee_case.eq('标准费用')&ex.account.isin(['2020至2025','近3年','2026年内'])])}

净利润增量=省佣金＋其他毛路径。后者包括持仓漂移、复利、后续本金和100份取整，不能称新增稳定Alpha。过滤不拦截新增、完整退出、排名/风险配权变化；当前500元来自固定费用偏好，非收益最优解。

错开起点，全部结束于2025的272个1万元账户复用此前已验证结果，另真实重算272个10万元账户，共544配置：

{table(rs)}

窗口重叠，胜负和无变化分开，不当独立观察。低活跃执行规则中位增量为零不等于完全无用，但少数路径大收益也不能外推。

## 5. 其他区间、年度与六月

近五/三/一年，同实盘池：

{table(primary[primary.pool.eq(LIVE)&primary.account.isin(['近5年','近3年','近1年'])][cols])}

年度全部指标见annual_accounts.csv，含两本金、两主要池、严格/过滤，不能把各独立年度相乘当连续净值。2026仅截至11月13日。所有账户完整最大回撤峰/谷/修复日及所需交易日、换手和调仓频率均在account_metrics.csv。

六月独立与继承五月仓位：

{table(phase[phase.pool.eq(LIVE)&phase.execution.eq('严格调仓')])}

新账户现金0不代表已有持仓免受六月首日损失，二者需分开。黄金现金策略的空仓期仍不能创造收益。

## 6. 执行和费用压力也分双本金

同两主要池、三层规则及过滤配置，2020—2025与2026单列；双倍费万十/最低10，组合压力再额外延迟一天、买入价提高15bp、卖出价降低15bp，股数、现金、费用实际重算。信号与预算仍冻结原信号日，不能使用延迟日新信息：

{table(valid[valid.pool.eq(LIVE)&valid.fee_case.ne('标准费用')][cols])}

此处不同因素同时变化，不能把全部差额叫手续费。每笔成交仍有当日报价/正成交量，成交差额入损益；未模拟涨跌停排队、盘口容量或真实可成交收盘价。

## 7. 配权精度、数据与范围

{table(ds[ds.pool.eq(LIVE)&ds.execution.eq('严格调仓')])}

严格规则原本存在整手和费用偏离，不能全部归因于过滤。十万元更接近理论比例，也不代表真实策略“无误差”或建议增加资金。资金规模变化检验的是执行机制，不是更多独立行情。

源目录1870/1848报价/673行业候选；动态可得历史2018六月起73行业代表/67指数键/28类/102月，归档池2020起68信号ETF/62原去重标识/28类/83月；固定2020/2021/2022初11/14/19类前向运行。两种池的分类和去重并不相同；原规则全目录可得起点与黄金版本可能不同，主比较统一2020，不能拿“自身起点”累计收益直接排策略。

2010同定义真实ETF策略不足保留，固定池未定义时不倒填近五年。行业分类和部分指数身份为静态代理、退市更名覆盖有限。黄金代表有16个产品但非16个独立黄金市场。没有新增市场数据，重复旧回测不是新增样本外。

各区间初始本金独立，月频、100份、双边万五最低5、ETF印花税0、现金利息0、期末不强制清仓；RF使用当时可知中国1年国债。10万元统计只在最终计算收益时等比例归一化，原始资金与佣金均为真实人民币数，已核对分母。归档回放不是用户券商实际业绩。

![双本金净值比较](dual_capital_nav.png)
'''
    (OUT/'双本金复核与策略改良充分性评估.md').write_text(body,encoding='utf-8');print('DUAL_CAPITAL_ASSESSMENT_READY',flush=True)

if __name__=='__main__':main()
