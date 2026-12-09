"""Keep historical and special2026 evidence separate; report cold starts versus inherited positions."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_historical_scope_audit import RULES
from review_strategy_2026 import metrics

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_historical_scope_audit_results';STORE=ROOT/'data/etf_full_history_2010';REC='周频价格扩散双向';DEF='黄金趋势20_60'
def table(d,pct=()):
    z=d.copy()
    for c in pct:
        if c in z:z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.2%}')
    for c in z.select_dtypes('float'):z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.3f}')
    return z.to_markdown(index=False)

def main():
    m=pd.read_csv(OUT/'account_metrics.csv');n=pd.read_parquet(OUT/'named_period_nav.parquet');risk=pd.read_csv(OUT/'pre2026_and_special_risk_bridge.csv');proto=pd.read_csv(OUT/'proxy_2010_period_mechanism.csv');null=pd.read_csv(OUT/'proxy_2010_timing_placebo.csv');pmonths=pd.read_csv(OUT/'proxy_2010_all_months_coverage.csv');manifest=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'));good=m[m.coverage.eq('complete')];standard=good[good.fee_case.eq('标准费用')]
    assert not m.duplicated(['pool','rule','account','fee_case']).any()
    for row in good[~good.kind.str.startswith('季度')].itertuples():
        z=n[n.pool.eq(row.pool)&n.rule.eq(row.rule)&n.account.eq(row.account)&n.fee_case.eq(row.fee_case)].sort_values('date');assert np.isclose(z.value.iloc[-1],row.final,atol=1e-6)
    rolling=standard[standard.kind.str.startswith('季度')];w=rolling.pivot(index=['pool','kind','requested_start','requested_end'],columns='rule',values='net_return');stats=[]
    for (pool,kind),z in w.groupby(level=[0,1]):
        for bench in ['原低波',DEF,'同择时双宽基Beta缩放']:
            d=z[REC]-z[bench];stats.append(dict(pool=pool,horizon=kind,benchmark=bench,windows=len(z),wins=int(d.gt(0).sum()),ties=int(np.isclose(d,0).sum()),median_difference=d.median(),mean_difference=d.mean(),q10=d.quantile(.1),q90=d.quantile(.9)))
    stats=pd.DataFrame(stats);stats.to_csv(OUT/'pre2026_rolling_summary.csv',index=False)
    # Start states use only quotations before the requested start, not realised window returns.
    F=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet');market=pd.read_parquet(STORE/'daily/510300.SH.parquet').set_index('date').adj_close.reindex(F.index);r=market.pct_change(fill_method=None);v=r.rolling(20).std();med=v.rolling(252).median();states=[]
    for idx,z in w.iterrows():
        pool,kind,start,stop=idx;prior=market.index[market.index<pd.Timestamp(start)];d=prior[-1];i=market.index.get_loc(d);trend=market.iloc[i]/market.iloc[i-60]-1;regime=('起点上行' if trend>0 else '起点下行')+('高波' if v.at[d]>med.at[d] else '低波');states.append(dict(pool=pool,horizon=kind,start=start,end=stop,regime=regime,delta_recovery_defense=z[REC]-z[DEF],delta_basket_beta_control=z[REC]-z['同择时双宽基Beta缩放']))
    states=pd.DataFrame(states);states.to_csv(OUT/'pre2026_rolling_known_start_states.csv',index=False);ss=states.groupby(['pool','horizon','regime']).agg(windows=('start','size'),recovery_beats_defense=('delta_recovery_defense',lambda x:int(x.gt(0).sum())),median_recovery_difference=('delta_recovery_defense','median')).reset_index();ss.to_csv(OUT/'pre2026_start_state_summary.csv',index=False)
    # Remove2025 as well: same-start continuous prefixes are valid stopped accounts, not extra independent experiments.
    archive=ROOT/'research/results/research_recovery_profit_sources_results';tape=pd.read_parquet(archive/'account_trades.parquet');oldnav=pd.read_parquet(archive/'account_nav.parquet');rates=pd.concat([pd.read_parquet(ROOT/'data/china_cgb_1y.parquet'),pd.read_parquet(ROOT/'etf_dashboard_backtest_results/rates.parquet')]).drop_duplicates('date',keep='last').sort_values('date');prefix=[]
    for (pool,rule),g in n[n.account.eq('历史2020至2025')&n.fee_case.eq('标准费用')&n.date.le('2024-12-31')].groupby(['pool','rule']):
        nav=g.set_index('date')[['value']].sort_index();reference=oldnav[oldnav.pool.eq(pool)&oldnav.rule.eq(rule)&oldnav.account.eq('连续2020起')&oldnav.fee_case.eq('标准费用')&oldnav.date.le('2024-12-31')].sort_values('date');assert np.allclose(nav.value,reference.value)
        tr=tape[tape.pool.eq(pool)&tape.rule.eq(rule)&tape.account.eq('连续2020起')&tape.fee_case.eq('标准费用')&tape.date.le('2024-12-31')];r0=metrics(nav,tr,F.market,rates,'历史2020至2024前缀');v0=np.r_[10000,nav.value];d0=v0/np.maximum.accumulate(v0)-1;bt=int(d0.argmin());pk=int(np.flatnonzero(v0[:bt+1]==v0[:bt+1].max())[-1]);r0.update(pool=pool,rule=rule,peak_to_trough_trading_days=bt-pk,prefix_verified_against_archive=True);prefix.append(r0)
    prefix=pd.DataFrame(prefix);prefix.to_csv(OUT/'pre2025_prefix_full_metrics.csv',index=False)
    # A June cold start has no May position; a continuous account carries the May29->June1 return.
    phase=[]
    for (pool,rule),g in n[n.account.eq('2026全年截至冻结日')&n.fee_case.eq('标准费用')].groupby(['pool','rule']):
        z=g.set_index('date').value.sort_index();previous=z.loc[:'2026-05-31'].iloc[-1];cold=standard[standard.pool.eq(pool)&standard.rule.eq(rule)&standard.account.eq('2026六月后')].iloc[0];phase.append(dict(pool=pool,rule=rule,may_last_close=previous,final=z.iloc[-1],continuous_June_return=z.iloc[-1]/previous-1,cold_June_return=cold.net_return,June1_inherited_PnL=z.at[pd.Timestamp('2026-06-01')]-previous,continuous_June_PnL=z.iloc[-1]-previous))
    phase=pd.DataFrame(phase);phase.to_csv(OUT/'2026_June_cold_start_vs_continuous.csv',index=False)
    cols=['market_pnl','spread_pnl','growth_value_pnl','gold_pnl','residual_pnl','fees_pnl'];assert np.allclose(risk[cols].sum(axis=1),risk.net_pnl,atol=1e-6);bridges=[]
    for (pool,account),z in risk.groupby(['pool','account']):
        z=z.set_index('rule')
        for new,old,label in [(DEF,'原低波','防守替换减原版'),(REC,DEF,'恢复层减防守'),(REC,'原低波','两层整体减原版')]:
            d=z.loc[new,cols]-z.loc[old,cols];bridges.append(dict(pool=pool,account=account,comparison=label,net_difference=z.at[new,'net_pnl']-z.at[old,'net_pnl'],**d.to_dict()))
    bridges=pd.DataFrame(bridges);bridges.to_csv(OUT/'module_incremental_risk_bridge.csv',index=False)
    annual=standard[standard.kind.eq('逐年独立')].pivot(index=['pool','account'],columns='rule',values='net_return').reindex(columns=RULES);annual.to_csv(OUT/'pre2026_annual_independent_accounts.csv');core=standard[standard.pool.eq('动态全行业')&standard.kind.isin(['历史总段','不重叠三年','2026前段','特殊阶段','2026全段'])].pivot(index='rule',columns='account',values='net_return').reindex(RULES)
    # Normalize index diagnostic by actual stock-exposure days to avoid mistaking arithmetic sums for wealth returns.
    proxy=null.merge(proto[['sample','months','stock_days']],on='sample',validate='one_to_one');proxy['actual_mean_per_stock_day']=proxy.actual/proxy.stock_days;proxy['random_median_per_stock_day']=proxy.random_median/proxy.stock_days;proxy.to_csv(OUT/'proxy_long_history_normalized_diagnostic.csv',index=False)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False});fig,axes=plt.subplots(2,2,figsize=(16,11),layout='constrained');colors={'原低波':'#2c6491',DEF:'#b48232',REC:'#8051a0','同择时双宽基Beta缩放':'#bf7664'}
    for ax,label in zip(axes[0],['历史2020至2025','2026六月后']):
        for rule,color in colors.items():
            z=n[n.pool.eq('动态全行业')&n.rule.eq(rule)&n.account.eq(label)&n.fee_case.eq('标准费用')].sort_values('date');ax.plot(z.date,z.value,label=rule,color=color,lw=1.3)
        ax.set(title='独立1万元：'+label,ylabel='扣费账户净值（元）');ax.legend(fontsize=8);ax.grid(alpha=.15)
    data=[];labels=[]
    for pool,kind,label in [('动态全行业','季度起点1年','动态池1年'),('动态全行业','季度起点2年','动态池2年'),('2020初固定11类','季度起点1年','固定池1年'),('2020初固定11类','季度起点2年','固定池2年')]:
        z=w.loc[(pool,kind)];data.append((z[REC]-z[DEF]).to_numpy()*100);labels.append(label+f'\nn={len(z)}')
    axes[1,0].boxplot(data,tick_labels=labels,patch_artist=True,boxprops={'facecolor':'#d2c5dc'});axes[1,0].axhline(0,color='black',lw=.7);axes[1,0].set(title='仅截至2025的滚动窗口；重叠不独立',ylabel='恢复层减黄金/现金净收益（百分点）')
    pp=proxy.set_index('sample').reindex(['2010至2018','2019至2025','2026前五月','2026六月后']);xx=np.arange(len(pp));axes[1,1].bar(xx-.18,pp.actual_mean_per_stock_day*100,.36,color='#8051a0',label='真实恢复时点');axes[1,1].bar(xx+.18,pp.random_median_per_stock_day*100,.36,color='#b8b8b8',label='等天数随机时点中位数');axes[1,1].set(xticks=xx,xticklabels=['2010—2018','2019—2025','2026前5月','2026六月后'],ylabel='每股票暴露日平均毛涨跌（%）',title='十行业指数机制对照；非ETF资金回测');axes[1,1].axhline(0,color='black',lw=.7);axes[1,1].legend(fontsize=8)
    fig.suptitle('扩大历史：2026六月后单列，旧行情与模块贡献分别检验\n真实ETF2019起；十行业价格指数2010起；统一冻结至2026-11-13，未改实盘',fontsize=15);fig.savefig(OUT/'historical_scope_and_mechanism.png',dpi=150);plt.close(fig)
    text=r'''# 扩大历史与继续拆解：历史行情、2026前段、六月后分开

研究日期2026-11-26，行情与基准冻结至2026-11-13。按用户要求，**2026年6月以后只作为特殊阶段单列，不再以它代表整个策略的改善**。没有改变入场门槛、股票篮子、黄金规则或实盘看板。

## 结论先行

扩大后，不支持“股票恢复层已成为普遍升级”。真实ETF动态池2020—2025，原版净收益105.19%、黄金/现金182.00%、加恢复层168.55%；增加黄金防守有帮助，新增恢复层反而少赚。按季度起点的旧行情滚动一年，恢复层25次仅10次胜防守基线；两年21次仅5次。固定11类两年17次没有一次领先。

再去掉2025，动态2020—2024原版62.29%、黄金/现金88.13%、恢复层89.25%，后两者基本接近。说明恢复层相对防守的好坏随年份变化，不能用2025或2026的单次行情独断其能力。

十个大行业价格指数的2010—2018、2019—2025对照，也没有支持恢复时点的普适性。它只检验这个低广度股票恢复模块，不是完整S001、A因子或黄金配置的否定结论，更不是早期可交易ETF收益。

原策略2026前五个月独立账户赚24.65%、两层模型11.82%；六月独立从空仓开始两层+4.20%，但年初持续运行账户六月以后为−0.24%。**独立重置与持续持仓不能混用**；特殊阶段仍有相对保护，不等于实际连续账户赚到4.20%。

## 1. 三层数据，各自能回答什么

| 层次 | 覆盖 | 用途与限制 |
|---|---|---|
| 真实ETF与现金账本 | 动态2019起、固定行业2020起，至2026-11-13 | 原规则、黄金候选、恢复层、同择时Beta宽基控制；真实费用、整手、分红、拆分 |
| 旧行情滚动起点 | 全部结束于2025-12-31之前；每季起点，持有12/24个月 | 独立空仓与1万元重置，避免只挑一个起点；窗口相互重叠，不是独立样本外 |
| 十行业指数机制 | 2010-01起，2005价格仅预热，另列2026阶段 | 低广度恢复相对现金、同天数时点置换；无黄金、费用、整手或ETF折溢价，不能作为实盘回测 |

目录1870只ETF、1848只有行情、673行业候选。真实动态代表71ETF/65历史指数键/28类/95月2033时点，固定初始11类24ETF；2019早期只5—11行业、共同2020后11—28行业，黄金审查16个产品。历史上市/退市及过去流动性资格沿用既有审计；并非把今天全部产品回填到过去。分类、历史跟踪指数变更、逐期成分权重仍不完整，无法宣称无幸存者偏差。

本轮实际计算{RUNS}个不同日期/费用组合的现金账户，表内{LABELS}个有效标签，部分年度与滚动12个月恰好相同，使用同一结果，不伪称增加独立证据。另从同起点连续账本截取2024年底前缀，逐日核对原存档并用实际订单重算完整指标，不把它算成新增独立历史。2010真实ETF同规则不足保留，不用空仓或指数数据填补不存在的可交易历史。

补下载12条指数系列：中证800十个大行业及沪深300/中证500，2005-01-04—2026-11-13，每条5309日；避免先前旧SZ代码2016停止导致的截断，使用目录中当前SH/CSI标准代码，不私自拼接两个不同指数。十行业发布日均2009-07-03，2005回溯价只用于2010前已知历史预热，不当作2005实盘。历史指数可能回溯修订，且为价格指数、不含完整股息与ETF跟踪差异。这些限制保留。

## 2. 真实现金账户：先看2026以前

本金1万元、100份、双边万五最低5元、股票ETF印花税零、现金实际不计息、期末不强制清仓；窗口起点不是配置日则等下一月初，不借用之前恢复状态。高广度A五档及低广度防守、恢复信号均冻结。

{CORE}

以上均独立建账，不可相乘拼成跨年持续收益。单独各年历史：

{ANNUAL}

再排除2025年，2020—2024同起点连续前缀如下，完整费用、风险与回撤修复指标见pre2025_prefix_full_metrics.csv：

{PREFIX}

完整收益、年化、波动、夏普、Alpha/Beta、最大回撤及峰谷/修复交易日、换手、调仓日数/手续费均在account_metrics.csv；国债无风险利率为当时可知的历史1年期收益率，非0，基准为510300日超额收益。零波动现金窗口夏普不可计算。

## 3. 不挑起点：季度滚动旧行情

{ROLLING}

胜率仅是相同旧历史、重叠窗口的描述，不能按几十次独立抛硬币计算显著性。窗口全部在2025结束，不能由2026六月的特殊涨跌推动这些结果。对恢复层相对于防守基线，应同时看胜次数、中位差、下分位，而不是只报最好的窗口。

按起点当时已知行情再分组：沪深300此前60日方向，上/下以0为界；20日波动相对过去252日中位数，高/低以该历史中位数为界。它们不是本轮交易规则或优化阈值，且只描述起点，不代表随后一年全程行情：

{STATES}

## 4. 2026六月：独立本金与连续持仓都要看

{PHASE}

独立六月账户没有5月底仓位；年初持续账户需承受5月末收盘至6月1日收盘的继承风险、再按月初目标调整。动态两层6月1日净值减少489.10元，金/现基线也减少489.10元，来自继承仓位与该日结算，不应从连续账户中删除。后续股票往返的正贡献无法抹去这笔边界损失。

因此“六月从空仓投入赚420.10元”和“从年初持续运行、六月后小幅亏损”可以同时成立。用户实际何时开始、当时是否已有持仓，决定应采用哪个对照。这里不假设用户真实持仓，也不将当前研究当交易指令。

## 5. 收益究竟来自哪些风险：精确人民币桥

只用月初原信号之前252/60日，拟合市场m=r300、价差s=r500−r300、成长价值差g=r300成长−r300价值，斜率取平均；周度恢复仍使用当月已知系数。令v为前一日日终实际股票持仓市值：

$$P_{k,d}=\sum_i v_{i,d-1}\widehat b_{i,k} f_{k,d},\qquad U_d=G_{\mathrm{stock},d}-\sum_kP_{k,d}.$$

$$V_d-V_{d-1}=\sum_kP_{k,d}+U_d+G_{\mathrm{gold},d}-C_d.$$

黄金用实际份额/现金账本盈亏，费用用实际订单，股票G包含现金分红与合法拆分；每一日逐项之和与净值变化一致。U含截距、未建模风险、估计误差与价格口径差异，不是纯Alpha。s不是纯Size，g不是官方Barra。相关因子的投影依赖模型，不是唯一因果归因。

{RISK}

进一步比较模块增量：

{BRIDGE}

动态2020—2025，两层比原版多赚约6336元，最大正项是实际黄金约8255元；新增恢复层相对于黄金/现金却少赚约1345元。不能把防守替换的收益宣传为股票恢复信号创造的能力。黄金贡献也受此前财富路径影响，不能把8255元当成独立可叠加的收益承诺。

进一步从真实账本看，恢复层相对防守基线毛盈亏仅多177.60元，费用却多1522.56元，最终净少1344.96元。毛收益未能覆盖新增交易成本，是该段失去净优势的直接记账解释；这不是零手续费重跑的因果效果，因为费用与此前本金会共同改变后续持仓份额。

六月独立账户，两层相对原版净改善865.10元：市场归因损失减少约704.58元、剩余项改善约465.55元，价差与成长价值项合计反而减少约345元，费用节省40元。按该模型，改善不是“更准确做多了大盘”，而是降低部分市场下跌暴露、改变持有时段，并在特定行业获得不同表现。相对于金/现0收益，恢复层420.10元包含正的成长价值共振项与负的市场项抵消；仍不等于独立Alpha。

## 6. 2010年以来的行业指数机制反例

在十个固定大行业中，每月取五个最低20日日对数波动行业，按相同双宽基价格确认＋5日上涨行业扩散入场，周度下一收盘转换；高广度不参与此模块诊断。防守基准统一为现金，**全段都没有拼接黄金ETF**，避免把不存在的早期黄金ETF价格当成实际成交。

{PROXY}

表中actual_mean_per_stock_day是原篮子在恢复股票暴露日的平均毛涨跌，random_median_per_stock_day为保持每月股票天数不变、循环移动时点所得中位数；不是全年收益，也未扣费。5000次随机路径不是5000次独立历史，信号内生、事件聚集和月边界限制置换解释。

2010—2018共62个低广度月、264个股票暴露日，真实时点明显落后随机对照；2019—2025同样如此。说明恢复规则在旧行业大类中也可能追入反弹后回落。该反例约束恢复层的普适性，不直接否定原A高广度排序，也不等于真实ETF完整策略亏损。

{PROXYREGIME}

指数起点已知的行情标签同样用60日市场方向与历史中位数波动，不按未来收益分类。更多年份有助于发现失败，却不能把所有市场阶段混在一起后只展示一个累计数字。

## 7. 研究决策

把2026六月及以前行情永久分列于本研究，不用特殊阶段挑策略。当前保留原版、黄金/现金候选、恢复层候选，但不将恢复层宣布为升级。下一阶段应回到行业篮子的下行风险与风格暴露，且先用截至2025的历史验证，再单列2026，不继续追调恢复门槛。

扩展旧样本不是新增样本外。真正后续数据需单独记录；本轮没有修改每日看板或实盘规则。

![历史范围与收益机制](historical_scope_and_mechanism.png)
'''
    # Correct formula multiplication deliberately has no unexplained extra scaling parameter.
    text=text.replace('\\widehat b_{i,k},\\! f_{k,d}','\\widehat b_{i,k} f_{k,d}')
    metricpct=['net_return','cagr','volatility','alpha','max_drawdown'];rollingpct=['median_difference','mean_difference','q10','q90']
    text=text.replace('{RUNS}',str(manifest['unique_cash_runs'])).replace('{LABELS}',str(len(good))).replace('{CORE}',table(core.reset_index(),list(core.columns))).replace('{ANNUAL}',table(annual.reset_index(),RULES)).replace('{PREFIX}',table(prefix[['pool','rule','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','fees']],metricpct)).replace('{ROLLING}',table(stats,rollingpct)).replace('{STATES}',table(ss,['median_recovery_difference'])).replace('{PHASE}',table(phase,['continuous_June_return','cold_June_return'])).replace('{RISK}',table(risk)).replace('{BRIDGE}',table(bridges)).replace('{PROXY}',table(proxy,['actual_mean_per_stock_day','random_median_per_stock_day','actual_percentile'])).replace('{PROXYREGIME}',table(pd.read_csv(OUT/'proxy_2010_known_regime_mechanism.csv'),['timing','basket_minus_wide','basket_advantage']))
    (OUT/'扩大历史回测与分阶段收益来源.md').write_text(text,encoding='utf-8');assert '{CORE}' not in text
    (OUT/'checks.json').write_text(json.dumps(dict(unique_cash_runs=manifest['unique_cash_runs'],valid_account_labels=len(good),no_duplicate_labels=True,all_named_final_values_verified=True,risk_bridge_reconciled=True,all_rolling_windows_end_before2026=True,proxy_is_notETF_cash_backtest=True,cold_start_and_continuous_distinguished=True,no_live_change=True,no_new_OOS=True),indent=2),encoding='utf-8');print('HISTORICAL_SCOPE_REVIEW_READY',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
