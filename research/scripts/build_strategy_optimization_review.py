"""Consolidate two exploratory stages; recommend only improvements surviving historical cross-pool checks."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_cash_only_risk_budget import RULES as CASH
from research_gold_exit_optimization import CORE
from research_simple_gold_allocation_controls import MODELS as SIMPLE

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_gold_exit_optimization_results';FIRST=ROOT/'research/results/research_cash_only_risk_budget_results';DEF='黄金趋势20_60';OLD='周频价格扩散双向';CANDIDATES=[*CASH,*CORE,*SIMPLE];ORDER=['原低波',DEF,OLD,*CANDIDATES]
def table(d,pct=()):
    z=d.copy()
    for c in pct:
        if c in z:z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.2%}')
    for c in z.select_dtypes('float'):z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.3f}')
    return z.to_markdown(index=False)

def main():
    m=pd.read_csv(OUT/'account_metrics.csv');n=pd.read_parquet(OUT/'named_period_nav.parquet');tr=pd.read_parquet(OUT/'new_named_period_trades.parquet');protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    m=pd.concat([m[~m.rule.isin(SIMPLE)],pd.read_csv(OUT/'simple_gold_control_metrics.csv')],ignore_index=True)
    n=pd.concat([n[~n.rule.isin(SIMPLE)],pd.read_parquet(OUT/'simple_gold_control_nav.parquet')],ignore_index=True)
    # Earlier script label is normalized: this control has monthly full-gold review, not guaranteed fixed units.
    for frame in [m,n,tr]:frame['rule']=frame.rule.replace({'黄金买入持有':'黄金常持对照'})
    assert not m.duplicated(['pool','rule','account','fee_case']).any()
    for fee,g in tr.groupby('fee_case'):
        minimum,rate=(5,.0005) if fee=='标准费用' else (10,.001);assert np.allclose(g.fee,np.maximum(minimum,g.amount*rate))
    m.to_csv(OUT/'account_metrics.csv',index=False);n.to_parquet(OUT/'named_period_nav.parquet',index=False);tr.to_parquet(OUT/'new_named_period_trades.parquet',index=False)
    good=m[m.coverage.eq('complete')];std=good[good.fee_case.eq('标准费用')];mainstd=std[std.pool.ne('黄金模块独立')];w=mainstd[mainstd.kind.str.startswith('季度')].pivot(index=['pool','kind','requested_start','requested_end'],columns='rule',values='net_return');rows=[]
    for (pool,kind),g in w.groupby(level=[0,1]):
        for rule in CANDIDATES:
            d=g[rule]-g[DEF];rows.append(dict(pool=pool,horizon=kind,rule=rule,windows=len(d),wins=int(d.gt(0).sum()),median_difference=d.median(),q10=d.quantile(.1),q90=d.quantile(.9)))
    rows=pd.DataFrame(rows);rows.to_csv(OUT/'all_candidates_old_history_rolling.csv',index=False)
    screen=[]
    for rule in CANDIDATES:
        a=rows[rows.rule.eq(rule)];screen.append(dict(rule=rule,nonnegative_median_cells=int(a.median_difference.ge(0).sum()),required_cells=len(a),passes_rolling_screen=bool(a.median_difference.ge(0).all())))
    screen=pd.DataFrame(screen);screen['type']=np.where(screen.rule.isin(SIMPLE),'资产暴露基准','风险/择时改动');screen.to_csv(OUT/'all_candidates_robustness_screen.csv',index=False)
    short=mainstd[mainstd.pool.eq('动态全行业')&mainstd.account.isin(['历史2020至2025','历史2020至2022','历史2023至2025','2026前五月','2026六月后','2026全年截至冻结日'])].pivot(index='rule',columns='account',values='net_return').reindex(ORDER)
    annual=mainstd[mainstd.kind.eq('逐年独立')].pivot(index=['pool','account'],columns='rule',values='net_return').reindex(columns=ORDER);annual.to_csv(OUT/'core_annual_independent_accounts.csv')
    risk=mainstd[mainstd.pool.eq('动态全行业')&mainstd.account.eq('历史2020至2025')][['rule','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','peak','trough','turnover','rebalance_days','fees']].set_index('rule').reindex(ORDER).reset_index()
    phase=[]
    for (pool,rule),g in n[n.account.eq('2026全年截至冻结日')&n.fee_case.eq('标准费用')].groupby(['pool','rule']):
        z=g.set_index('date').value.sort_index();start=z.loc[:'2026-05-31'].iloc[-1];cold=std[std.pool.eq(pool)&std.rule.eq(rule)&std.account.eq('2026六月后')].iloc[0];phase.append(dict(pool=pool,rule=rule,continuous_June_return=z.iloc[-1]/start-1,cold_June_return=cold.net_return,June1_inherited_PnL=z.at[pd.Timestamp('2026-06-01')]-start))
    phase=pd.DataFrame(phase);phase.to_csv(OUT/'June_cold_vs_continuous.csv',index=False)
    pure=std[std.pool.eq('黄金模块独立')];puretable=pure[pure.account.str.startswith('黄金')|pure.account.isin(['2026前五月','2026六月后','2026全年截至冻结日'])][['rule','account','start','end','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','turnover','rebalance_days','fees']];puretable.to_csv(OUT/'standalone_gold_module_full_metrics.csv',index=False)
    pureannual=pure[pure.account.str.endswith('独立')].pivot(index='account',columns='rule',values='net_return');pureannual.to_csv(OUT/'standalone_gold_annual_accounts.csv')
    cost=[]
    for (pool,account,fee),g in good[good.pool.ne('黄金模块独立')&good.account.isin(['历史2020至2025','2026六月后'])].groupby(['pool','account','fee_case']):
        b=g[g.rule.eq(DEF)]
        if len(b)!=1:continue
        b=b.iloc[0]
        for r in g[g.rule.isin(CANDIDATES)].itertuples():cost.append(dict(pool=pool,rule=r.rule,account=account,fee_case=fee,net_difference=r.final-b.final,fee_difference=r.fees-b.fees,gross_cash_difference=r.final+r.fees-b.final-b.fees))
    cost=pd.DataFrame(cost);cost.to_csv(OUT/'all_candidates_profit_cost_bridge.csv',index=False);assert np.allclose(cost.net_difference,cost.gross_cash_difference-cost.fee_difference)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False});fig,axes=plt.subplots(2,2,figsize=(16,11),layout='constrained');colors={DEF:'#b78930',OLD:'#aaaaaa','闲置现金全仓等权':'#5a8fb4','闲置现金全仓风险预算':'#7b59a1',CORE[0]:'#b5625e',CORE[1]:'#4a9783','低广度黄金常持':'#323b70','低广度半仓黄金':'#95a47d'}
    for ax,label in zip(axes[0],['历史2020至2025','2026全年截至冻结日']):
        for rule,color in colors.items():
            z=n[n.pool.eq('动态全行业')&n.rule.eq(rule)&n.account.eq(label)&n.fee_case.eq('标准费用')].sort_values('date');ax.plot(z.date,z.value,label=rule,color=color,lw=1.25)
        ax.set(title='独立1万元：'+label,ylabel='扣费净值（元）');ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.15)
    p=n[n.pool.eq('黄金模块独立')&n.account.eq('黄金2013起至2025')&n.fee_case.eq('标准费用')]
    for rule in ['黄金常持对照','月频黄金趋势',*CORE]:
        z=p[p.rule.eq(rule)].sort_values('date');axes[1,0].plot(z.date,z.value,label=rule,lw=1.2)
    axes[1,0].set(title='黄金模块独立检验：2013起真实ETF',ylabel='扣费净值（元），不含A/广度切换');axes[1,0].legend(fontsize=8);axes[1,0].grid(alpha=.15)
    z=rows[rows.pool.eq('动态全行业')].pivot(index='rule',columns='horizon',values='median_difference').reindex(CANDIDATES);xx=np.arange(len(z));axes[1,1].bar(xx-.18,z['季度起点1年']*100,.36,label='滚动1年',color='#8fa4b7');axes[1,1].bar(xx+.18,z['季度起点2年']*100,.36,label='滚动2年',color='#8057a0');axes[1,1].set(xticks=xx,xticklabels=['现金全等权','现金半等权','现金全风险','现金半风险','黄金月买周退','黄金周度双向','黄金常持','黄金半仓'],title='截至2025滚动中位增量；非独立窗口',ylabel='相对月频黄金/现金（百分点）');axes[1,1].tick_params(axis='x',labelrotation=15,labelsize=8);axes[1,1].axhline(0,color='black',lw=.6);axes[1,1].legend(fontsize=8)
    fig.suptitle('依据机制改良：现金回补＋风险预算，再单独检验黄金退出频率\n2026六月后单列；历史为主要证据；未修改实盘，非新增样本外',fontsize=15);fig.savefig(OUT/'strategy_optimization_review.png',dpi=150);plt.close(fig)
    passing=screen[screen.passes_rolling_screen].rule.to_list();text=r'''# 基于收益机制的策略优化：先减少无效恢复，再检验黄金退出

研究日期2026-11-26，价格统一冻结至2026-11-13。用户要求在扩大旧行情后继续优化。本轮分两阶段，第二阶段是在看到现金回补候选失败后提出的探索，不能冒称整个流程事先预注册或新增样本外。实盘与看板未改。

## 本轮优化结论

推荐先收敛到**高广度原A＋低广度月频黄金/现金**这个简化研究基线，不再叠加股票恢复、协方差权重或周度黄金交易。六种额外择时/风险分配改动没有通过两池×两个旧滚动期限的必要筛选，不能因2026较好就采用。明确规则已写入[简化版候选说明](../../../个人量化库/策略库/候选_广度择势黄金现金简化版.md)，未替换S001。

动态池2020—2025，基线182.00%；只回补现金全仓等权162.50%、风险预算162.72%，半仓两版166.79%/167.09%。估计风险均衡只带来很小变化，未建立收益优势。黄金月买周退今年2026全年赚15.27%，却在2020—2025仅116.98%；只看今年会选出不稳健的改动。黄金周度双向历史146.39%、2026全年−9.00%，也不应采用。

另一方面，**常持黄金的高旧收益是资产暴露，不是择时能力。** 低广度常持黄金2020—2025为229.81%，超过月频趋势182.00%，也在全部四个旧滚动单元中位数领先；但2026全年−11.16%、六月独立−13.95%，显著弱于趋势基线6.53%/0%。黄金半仓2020—2025为156.11%，2026六月仍−7.00%。因此月频趋势基线不是已证明收益最高，而是保留一定下跌保护的折中，不能把黄金本身过去上涨算成模型Alpha。

黄金独立模块自2013-11-01至2025，常持对照254.51%、月频趋势111.22%、月买周退54.74%、周度双向73.71%；该对照进一步约束“黄金趋势能预测收益”的说法。它不含高广度A，不能直接拿来与2019起完整策略比较。

本轮真正减少的是缺乏稳定增量的复杂度，而不是制造一个万能因子。原版最大回撤在2022，月频黄金防守减轻后，历史最大回撤转到共同高广度分支的2020-01-14—02-03，说明下一步风险优化应检查强势持仓的突变风险，而非继续只改弱市。

## 1. 优化目标与实际改动

旧恢复层的问题是：同择时宽基表现不佳、行业篮子依赖明显、毛增量不够覆盖5只ETF的来回费用。第一阶段冻结恢复信号，只改变资金用途和权重：不卖合格黄金，股票只动用原本闲置现金；等权/等风险贡献×全仓/半仓四组合。四组均未通过两池、两种旧滚动期限中位增量不为负的必要筛选。

因此第二阶段不再给恢复信号加门槛，而将股票恢复降为研究。保留高广度原A五档，低广度仍黄金20/60正趋势、否则现金；单独测试黄金退出频率。

| 黄金版本 | 月初配置 | 月内处理 |
|---|---|---|
| 月频黄金/现金基线 | 月末R20与R60均正则黄金，否则现金 | 等下一月末 |
| 黄金月买周退 | 同基线 | 每周检查，双正条件失效则下一交易收盘退出，月内不买回 |
| 黄金周度双向 | 同基线 | 每周检查，双正则下一交易收盘黄金，否则现金，可买回 |

整月黄金代表仍由月初历史流动性确定，不每周挑新产品；高广度不启动黄金周度交易，A与股票选择都不变。黄金交易只涉及一只基金，成本结构不同于五只股票回补。信号20/60、门槛0、广度70%未调参；频率规则仍是假设，非数学推导的最优收益规则。

## 2. 数据和费用

股票背景仍为1870只目录、1848有行情、673行业候选；动态71ETF/65历史指数键/28行业/95月2033时点，固定初始11类24历史ETF。黄金完整审查16个实物/上海金ETF，按历史上市、退市及流动性选代表，不把黄金矿企当现货黄金。分类与成分历史不完备、2019早期池小、同指数重复等限制保留。

真实账户本金1万元、100份、双边万五/每笔最低5元，ETF零印花税、现金不计息、期末不强制清仓；费用压力千一/最低10元实际重算现金与整手。起点非月初先等下一配置，不继承之前状态。历史主体结束于2025，2026前五月与六月后分开。

第一阶段新增420个不同日期/费用账本，第二阶段新增{RUNS}个，年度与滚动一年同日期标签复用，不当独立证据。滚动窗口重叠、全部历史被反复探索，不是新增样本外。2010真实同定义ETF不足仍保留，上一轮十行业指数反例不能被本轮候选掩盖。

另补两个不择黄金方向的资产配置基准：低广度100%常持黄金，以及50%黄金/50%现金，高广度仍原A。这些基准用于防止把黄金资产上涨误当预测能力，不能因旧历史收益更高就认定未来更好；半仓也不宣称最优。独立运行数见simple_gold_control_protocol.json。

## 3. 第一阶段为什么没有采用

风险权重使用事前252/60日Ledoit–Wolf收缩协方差均值，并解：

$$\min_{x_i>0}\frac12x^\top\widehat\Sigma x-\sum_i\frac15\log x_i,\qquad w_i=x_i/\sum_jx_j.$$

这使各ETF的估计方差贡献相同，不是独立行业簇风险相同，也不保证未来最小波动或最高收益。模型平均预估波动只小幅降低，最大单只权重约37.04%；真实整手会偏离它。现金半仓仍可能支付同样5笔最低佣金，不能假设风险与费用同比减半。

现金回补和风险预算的完整失败结果保留在上一阶段[四组合报告](../research_cash_only_risk_budget_results/保留黄金与现金回补风险预算优化.md)，本报告继续同时展示，不能只留下后提的新想法。

## 4. 六个改动与两个资产配置基准

动态行业研究池净收益：

{SHORT}

历史2020—2025的完整风险与成本：

{RISK}

所有旧年度独立1万元：

{ANNUAL}

不能用六月的局部利润覆盖前五月或过去年份的失效。风险模型没有改变高广度股票模块，部分候选的最大回撤仍共同发生在2020-01-14—02-03，说明低广度优化不能自动消除高广度月内突变风险。

## 5. 旧行情滚动与明确的筛选

{ROLL}

必要筛选：相对月频黄金/现金，两池×一年/两年的四个滚动中位增量都不为负。不是统计显著性，也不是最佳参数选择；还需看回撤、费用、前向行情。

{SCREEN}

本次通过上述必要筛选的候选：{PASS}。未通过者不因某年收益高就采用。

## 6. 黄金模块独立扩展到2013

为避免黄金改良仅依赖2019后股票行情，另用16只历史黄金ETF目录构建纯黄金模块。最早完整60日预热后实际起点为{START}。黄金代表按当时已上市且61个连续交易日有报价、20日正成交额均值最高者选择。没有用黄金现货价格填补ETF不存在的早期。

“黄金常持对照”固定最初可选代表{BH}，不做趋势择时，但每月满仓复核可能使用残余现金补足整手；不是承诺固定份额永不复核。其余三种使用同样月初可选代表；纯模块不含广度或A，不是完整ETF策略。收益差还包含代表切换、费用与资金路径。

{PURE}

黄金独立模块逐年结果：

{PUREANNUAL}

Alpha/Beta统一以510300作股票敏感度参考，不表示黄金相对于同类黄金基准的纯Alpha。黄金常持对照另列以检验是否只是黄金资产本身上涨。2013起点并非完整自然年，不能冒称该年全年收益。

## 7. 双倍费用与收益来源

{COST}

净差=毛盈亏差−费用差是精确记账关系，不是零费用重跑的因果效果；费用改变后续份额，利润路径也随之改变。周度信号仅在状态改变时发单，不每周机械再平衡。数据未知时不虚构成交或把缺价格当零；已持黄金保留旧状态直到有可判断数据。

## 8. 六月新账户与年初连续账户

{PHASE}

六月独立空仓起步与继承5月底持仓不同；周度退出也可能躲不过隔夜跳空，不得用同日收盘信号立即按同一收盘成交。这个边界与账户本金状态必须在实施中明确。

## 9. 研究建议与实施边界

若没有候选同时经得住旧行情、跨池、费用和风险检查，最合理优化就是删除未证实有效的恢复层、保留较简单防守基线，而不是无限增加模型复杂度。若有通过者，也只是优先前向检验候选，旧历史探索不能变成样本外证明。

现阶段方案均已程序化，目标与每笔交易可复核；本轮不自动替换S001或每日看板。完整指标包括收益、年化、波动、夏普、Alpha/Beta、最大回撤和峰谷/修复、换手与调仓日数，见account_metrics.csv。评价使用当时可得的1年期中国国债收益率，现金真实不计息；零波动现金窗口夏普不可计算。

![两阶段优化验证](strategy_optimization_review.png)
'''
    metriccols=['pool','rule','account','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','fees'];pct=['net_return','cagr','volatility','alpha','max_drawdown'];riskpct=[*pct];rcols=[c for c in risk.columns if c!='pool'];cp=cost[cost.pool.eq('动态全行业')];rkeep=['rule','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','peak','trough','turnover','rebalance_days','fees']
    text=text.replace('{RUNS}',str(protocol['new_unique_cash_runs'])).replace('{SHORT}',table(short.reset_index(),list(short.columns))).replace('{RISK}',table(risk[rkeep],riskpct)).replace('{ANNUAL}',table(annual.reset_index(),ORDER)).replace('{ROLL}',table(rows,['median_difference','q10','q90'])).replace('{SCREEN}',table(screen)).replace('{PASS}','、'.join(passing) if passing else '无').replace('{START}',protocol['pure_start']).replace('{BH}',protocol['initial_buyhold_gold']).replace('{PURE}',table(puretable,pct)).replace('{PUREANNUAL}',table(pureannual.reset_index(),list(pureannual.columns))).replace('{COST}',table(cp)).replace('{PHASE}',table(phase,['continuous_June_return','cold_June_return']))
    text=text.replace('2026全年截至冻结日','2026年内截至11月13日').replace('今年2026全年','2026年内截至11月13日').replace('2026全年','2026年内截至11月13日')
    text=text.replace('独立运行数见simple_gold_control_protocol.json。','另新增210个不同日期/费用账本，本轮共916个新账本；它们复用旧历史，并非916个独立市场样本。独立运行数见simple_gold_control_protocol.json。')
    (OUT/'策略优化_现金风险预算与黄金退出验证.md').write_text(text,encoding='utf-8');assert '{SHORT}' not in text
    (OUT/'checks.json').write_text(json.dumps(dict(no_duplicate_labels=True,fee_schedules_verified=True,profit_cost_bridge_reconciled=True,first_stage_models=4,second_stage_core_models=2,asset_allocation_controls=2,standalone_gold_models=4,no_live_change=True,no_new_OOS=True),indent=2),encoding='utf-8');print('STRATEGY_OPTIMIZATION_REVIEW_READY',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
