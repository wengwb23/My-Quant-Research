"""Produce the fixed-account attribution report and its reproducible figure."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/research_A_expanded_risk_attribution_results'
LABEL={'market_pnl':'市场','spread_pnl':'500减300','growth_value_pnl':'成长减价值','macro_pnl':'商品、黄金及国债代理','residual_pnl':'剩余部分','fees_pnl':'手续费'}
MACRO=['metal_futures_pnl','energy_chemical_futures_pnl','meal_futures_pnl','gold_price_pnl','government_bond_price_pnl']

def table(d):
    x=d.copy()
    for c in x.select_dtypes('number'):x[c]=x[c].map(lambda v:'—' if pd.isna(v) else f'{v:,.2f}')
    return x.to_markdown(index=False)

def main():
    total=pd.read_csv(OUT/'total_pnl_bridge.csv');year=pd.read_csv(OUT/'calendar_year_pnl_bridge.csv');ep=pd.read_csv(OUT/'episode_pnl_bridge.csv');timing=pd.read_csv(OUT/'exposure_level_and_covariation.csv');state=pd.read_csv(OUT/'state_and_industry_pnl_bridge.csv');audit=json.loads((OUT/'checks.json').read_text(encoding='utf-8'))
    daily=pd.read_parquet(OUT/'daily_attribution.parquet');d=daily[daily.model.eq('扩展八因子')].set_index('date');d['macro_pnl']=d[MACRO].sum(axis=1)
    y=year[year.model.eq('扩展八因子')].copy();y['macro_pnl']=y[MACRO].sum(axis=1)
    exposure=pd.read_parquet(OUT/'daily_lagged_exposures.parquet');ex=exposure[exposure.model.eq('扩展八因子')&exposure.factor.eq('growth_value')]
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    fig,axes=plt.subplots(2,2,figsize=(16,10),layout='constrained')
    colors=['#3569a8','#bd7c25','#a04c98','#4b9b87','#cb5a4a','#808080'];cols=list(LABEL)
    for c,color in zip(cols,colors):axes[0,0].plot(d.index,d[c].cumsum(),label=LABEL[c],color=color,lw=1.4)
    axes[0,0].plot(d.index,d.net.cumsum(),color='black',lw=2,label='实际累计净盈亏')
    axes[0,0].set(title='同一账户的累计盈亏拆解',ylabel='人民币元');axes[0,0].legend(fontsize=8,ncol=2);axes[0,0].axhline(0,color='#aaa',lw=.6)
    axes[0,1].plot(ex.date,ex.exposure,color='#a04c98',lw=1.1);axes[0,1].axhline(0,color='black',lw=.6)
    axes[0,1].set(title='事前估计的成长减价值净暴露',ylabel='对组合净值的收益敏感度；负值偏价值')
    pos=np.zeros(len(y));neg=np.zeros(len(y))
    for c,color in zip(cols,colors):
        a=y[c].to_numpy();axes[1,0].bar(y.year.astype(str),a,bottom=np.where(a>=0,pos,neg),color=color,label=LABEL[c]);pos+=np.maximum(a,0);neg+=np.minimum(a,0)
    axes[1,0].scatter(y.year.astype(str),y.net,color='black',marker='D',s=24,zorder=5)
    axes[1,0].axhline(0,color='black',lw=.6);axes[1,0].set(title='连续账户逐年贡献；黑点为净盈亏',ylabel='人民币元（2021与2026非完整年）')
    e=ep[ep.model.eq('扩展八因子')].copy();e['macro_pnl']=e[MACRO].sum(axis=1);p=np.zeros(len(e));n=p.copy();labels=['2022全年','2023全年','2026年6月后','最大回撤峰谷']
    for c,color in zip(cols,colors):
        a=e[c].to_numpy();axes[1,1].bar(labels,a,bottom=np.where(a>=0,p,n),color=color);p+=np.maximum(a,0);n+=np.minimum(a,0)
    axes[1,1].scatter(labels,e.net,color='black',marker='D',s=24,zorder=5);axes[1,1].axhline(0,color='black',lw=.6);axes[1,1].set(title='失效阶段：有风格保护仍会亏损',ylabel='人民币元')
    for ax in axes.flat:ax.grid(axis='y',alpha=.15)
    fig.suptitle('广度择势：交易与净值完全不变，仅改变风险解释\n2021-11-15—2026-11-13；1万元；冻结历史归因，并非新增样本外',fontsize=15)
    fig.savefig(OUT/'A_expanded_risk_attribution.png',dpi=150);plt.close(fig)
    s=total.copy();s['macro_pnl']=s[MACRO].sum(axis=1,min_count=1)
    maincols=['model','market_pnl','spread_pnl','growth_value_pnl','macro_pnl','residual_pnl','fees_pnl','net']
    m=pd.read_csv(ROOT/'research/results/research_extended_price_history_results/account_metrics.csv');m=m[m.scope.eq('原720价格需求版')&m.rule.eq('原配置')&m.account.eq('近五年')].iloc[0]
    cov=pd.read_csv(OUT/'risk_covariance_shares.csv');cov=cov[cov.model.eq('扩展八因子')].copy();cov['variance_share_percent']=100*cov.variance_share
    t=timing[timing.model.eq('扩展八因子')].copy()
    ss=state[state.model.eq('扩展八因子')&state.state.isin(['高广度旧仓','低广度旧仓'])].copy();ss['macro_pnl']=ss[MACRO].sum(axis=1)
    text=r'''# 从风险暴露到实际盈亏：广度择势A的进一步拆解

研究日期：2026-11-25。行情冻结至2026-11-13，不代表截至研究当天。规则、ETF选择、权重和交易均未改变。

## 结论

原双因子以外的收益不能直接称为Alpha。加入同属沪深300的成长减价值收益后，原剩余盈亏从8,395.48元降至3,309.79元；加上五类跨资产代理后为3,330.68元。相同历史训练日期上的双因子与原模型结果一致，因此这里不是训练样本变化造成的差异。

最明显的新解释是**动态的成长—价值风格暴露**。八因子账本中，该项贡献7,166.44元，但它不能解释为“买成长赚的钱”：成长减价值暴露均值约−0.159，约74.8%的交易日为负，更接近经常偏价值、偶尔转向成长的组合。银行、能源等行业身份也会映射到这条代理，暂时不能独立认定为纯粹的风格择时能力。

加入更多因子不会改变实际赚亏。原账户净赚9,561.30元不变，不能把新增风格项和原残差相加来夸大收益。

## 1. 样本与账户

本轮归因对象是原720价格需求版S001近五年账户，起止2021-11-15—2026-11-13，首个信号2021-11-30，首笔交易2021-12-01。月末定目标，次月首交易日收盘成交；高广度五只30/25/20/15/10%，低广度低波五只各20%；本金1万元、100份取整、双边万五且每笔最低5元、ETF印花税零，期末不强制清仓。期间手续费2,235元。

原研究目录1,870只、1,848只有行情、673只可分类行业候选；此前覆盖及行业分类纠正结果保留。此处解释的是**已经选出的实际组合**，不能为了扩大归因样本另换持仓。实际涉及60个调仓时点、46只ETF、45个历史指数键、28个旧分类标签；逐期均为五只目标，详细指数去重数见monthly_actual_holdings_coverage.csv。旧分类标签可能混入宽基，不能视为28个纯行业。本轮未新增成分股归因。

新增解释变量包括沪深300成长000918、价值000919，以及有色期货159980、能源化工期货159981、豆粕期货159985、黄金518880、5年国债511010的价格收益。成长/价值指数各4,094条日线，其余代理已在本地完整覆盖本账户。所有持仓月份模型均有足够历史，长窗共同有效样本最低240天、短窗60天；持仓期间每日风险因子无缺值，无模型被排除。没有将不存在的早期商品ETF收益填零。

这是一项冻结账户的解释研究，不是新增策略、不是新样本外。2010档无法用相同八因子完整支持；近三年、近一年本次不重新独立建账，下列年度与事件区间均是同一连续账户的切片，不能冒充每年重新投入1万元的结果。原策略既有多窗口回测仍保留。

## 2. 严格定义：从已知系数到实际人民币盈亏

令t为收益实现日，q为当前旧仓所用信号日。信号日q严格早于该批仓位买入日。用截至q的252天、60天分别做带截距OLS，有效样本下限200、50，斜率取两窗算术平均。所有嵌套模型都使用八因子完整时点的同一训练行：

$$r_{i,d}=a_{i,q}+\sum_{k=1}^{K}b_{i,k,q}f_{k,d}+\varepsilon_{i,d},\quad K\in\{2,3,8\}.$$

$$f_{1,d}=r_{300,d},\qquad f_{2,d}=r_{500,d}-r_{300,d},\qquad f_{3,d}=r_{300成长,d}-r_{300价值,d}.$$

余下五因子依次为上述期货、黄金、国债ETF日复权价格收益。风格指数为收盘价格指数日收益；并非完全一致的总回报口径。期货ETF包含展期、费用、跟踪及折溢价影响，不是实物商品；国债ETF不是纯利率冲击。模型没有声称使用官方Barra数据。

令v_{i,t-1}为前一交易日收盘实际持仓市值，V为组合现金账本净值，G_{i,t}为按实际份额、现金分红及合法拆分计算的毛盈亏，C_t为实际手续费。风险归因定义为：

$$P_{k,t}=\sum_i v_{i,t-1}\bar b_{i,k,q} f_{k,t},\qquad U_t=\sum_iG_{i,t}-\sum_kP_{k,t}.$$

$$V_t-V_{t-1}=\sum_kP_{k,t}+U_t-C_t.$$

P与U单位均为元。U包含拟合截距、未建模行业波动、个股/指数特有波动、估计误差以及价格收益与实际现金账本的差异，**不是纯Alpha**。回归训练使用ETF复权收益；真实份额、分红和手续费使用现金账本，不以复权因子跳变猜测拆分数量。

调仓当天的价格盈亏仍属于昨天旧仓，使用旧信号系数；当天新仓收盘后才开始贡献下一交易日收益。当天公布的新系数不会反套旧仓当日盈亏。账户每日净值与原研究存档逐点一致，所有归因项逐日相加与现金净值变化完全相等。

## 3. 完整盈亏桥

以下金额均为元。不同模型间的空白代表该模型没有此项，而不是某项观测缺失被当作零。

{TOTAL}

注意：7,308.30元的三因子风格项，不等于双因子残差减少的5,085.69元。加入相关变量后，市场及500−300系数也重新估计。八因子同理。不能把归因变化当作可赚取的独立增量，更不能默认剥掉某项风险后剩余利润可原样保留。

八因子里，三种商品期货合计约−142.59元，黄金价格敏感度约+725.84元，国债价格敏感度约−160.85元；这些是原股票ETF持仓的共振归因，**没有新增实际黄金或期货仓位**。

## 4. 收益偏向价值，还是风格切换？

定义组合对k的事前日暴露：

$$e_{k,t}=\frac{\sum_i v_{i,t-1}\bar b_{i,k,q}}{V_{t-1}},\qquad P_{k,t}=V_{t-1}e_{k,t}f_{k,t}.$$

取本研究区间e的日均值为\(\bar e_k\)，可做纯描述的恒等分解：

$$\sum_tP_{k,t}=\sum_t V_{t-1}\bar e_k f_{k,t}+\sum_tV_{t-1}(e_{k,t}-\bar e_k)f_{k,t}.$$

{TIMING}

成长减价值这一项约973元来自固定平均暴露，约6,193元来自实际暴露围绕全期均值的变化与后续因子收益共振。因此，仅说“一直买价值”不够；历史收益中存在明显的动态风格成分。

但全期均值用到了整个区间，只是记账参照，并非可提前交易的规则；变化也包含行业更换、估计系数变化、持仓市值漂移等，不能直接称为6,193元的择时Alpha。区分主动排序与被动行业身份，还需要同池同广度随机排序及固定行业载荷对照。

## 5. 为什么弱市仍会亏？

{EPISODES}

2022年：在八因子解释下，市场项约−1,974元，成长减价值风格项约+1,347元，剩余部分仅约+79元，再扣475元手续费，全年仍亏1,097元。并非毫无防御，而是风格保护不够抵消下跌。

2023年：本连续账户全年接近持平，净赚19.90元，并非所有口径都亏损。市场约−598元、500−300约+381元、风格约+189元、剩余约+362元，手续费420元吞掉不少收益。不能把其他年份独立账户的亏损率直接套到此账户。

2026年6月后：市场项约−3,101元，风格项约+2,565元，剩余约−299元，加上其他风险及235元费用，仍亏1,174元。这个金额基于2021年起账户当时的本金和仓位，不是6月新投1万元的独立回测。

最大回撤发生于2022-01-20至2022-04-26，峰谷亏2,512.50元，回撤23.82%。八因子市场项约−2,018元，成长减价值仅补约199元，剩余约−328元；直到2024-09-30才修复。低波排序并未去掉市场下跌风险。

按持有月份广度分组的**毛盈亏贡献**如下。手续费另按实际订单记账，换仓日可能同时涉及新旧状态，因此这里不把费用粗暴全归一个状态，也不把表中持仓毛贡献当作独立可交易策略。

{STATES}

低广度的剩余项约−758元，而高广度约+4,089元。结合原规则，低广度根本不用A排序，所以不能把这部分损失简单归结为“A无效”。低波组合常有价值风格保护，却仍保留系统性市场风险，这更接近实际失效机制。

## 6. 风险来源与收益来源不是同一张表

定义每日归因收益为\(c_{k,t}=P_{k,t}/V_{t-1}\)，则协方差分配为：

$$s_k=\frac{\operatorname{Cov}(c_{k,t},r_{p,t})}{\operatorname{Var}(r_{p,t})}.$$

所有风险项、剩余项、费用项相加为100%；第一天无相邻日净值收益，按既有指标约定剔除。它衡量对日净值波动的协方差贡献，既不是利润百分比，也不是相互独立风险方差比例，可能为负或大于100%。

{COV}

八因子市场项约占56.2%的每日波动协方差，成长减价值约8.2%，剩余约26.4%。风格可能贡献很多累计盈利，却仍不足以保护某些急跌区间；这是“收益看起来很好”与“仍怕熊市”同时成立的原因之一。

## 7. 原账户绩效与下一步

本次仅风险解释变化，绩效沿用且逐日核验原现金账户：区间净收益95.613%，年化14.380%，年化波动20.665%，夏普0.698，年化单因子Jensen Alpha16.108%，Beta0.825；最大回撤23.815%。峰至修复652个交易日，谷至修复591个交易日。区间单边换手率39.167倍，计划月调仓，实际期间调仓59天、首建仓另列，447笔订单。无风险利率为历史当时可知的1年期中国国债收益率，非零；不改变现金实际不计息的设定。Alpha来自策略与基准日超额收益回归，与上述H/行业回归截距不是同一个量。

现阶段有证据支持：**A选择出的组合混有动态成长—价值暴露；市场下跌是其关键风险；模型剩余随市场状态变化。**没有证据证明：剩余部分就是纯选股能力、成长价值系数对应纯粹Barra风格、或将代理从A中扣除即可改善实盘。

下一步优先固定交易预算与广度分支，以同池随机行业排序及固定行业长期载荷为对照，检验实际组合的动态风格共振是否超出行业身份和随机选取能产生的程度。继续保留2022、2023、2026年6月后的失败或弱收益阶段；不根据这次记账结果再追配某个赢家行业。

![原账户实际盈亏与风险分解](A_expanded_risk_attribution.png)

## 来源与可复核文件

- 账户与信号：../research_extended_price_history_results/account_targets.parquet、industry_representatives.parquet、account_engine.py；原现金指标account_metrics.csv。
- 风险因子：../research_H_external_risks_results/daily_factor_proxies.parquet；成长价值下载data/A_macro_proxy_20261113/manifest.json；ETF日线data/etf_full_history_2010。
- daily_attribution.parquet逐日精确盈亏桥，holding_day_attribution.parquet逐代码贡献，lagged_coefficients.parquet每月事前系数，daily_lagged_exposures.parquet组合实际暴露，exposure_level_and_covariation.csv恒等分解，checks.json一致性检查。
- 本轮没有模型参数搜索，未改变实盘规则与看板。因子相关、行业持仓重叠、滚动估计误差和旧分类偏差仍在；这是模型条件下的统计归因，不能升级为唯一的因果解释。
'''
    text=text.replace('{TOTAL}',table(s[maincols].rename(columns=LABEL))).replace('{TIMING}',table(t[['factor','mean_exposure','constant_mean_exposure_pnl','varying_exposure_pnl','total_pnl']])).replace('{EPISODES}',table(e[['episode','start','end',*cols,'net']].rename(columns=LABEL))).replace('{STATES}',table(ss[['state','market_pnl','spread_pnl','growth_value_pnl','macro_pnl','residual_pnl']].rename(columns=LABEL))).replace('{COV}',table(cov[['component','variance_share_percent']]));(OUT/'原策略的动态风格与实际盈亏.md').write_text(text,encoding='utf-8')
    # Cash performance is referenced rather than silently creating a new account.
    assert np.isclose(m.final,d.value.iloc[-1]);assert np.isclose(pd.read_csv(OUT/'risk_covariance_shares.csv').query("model == '扩展八因子'").variance_share.sum(),1.)
    print('REPORT_AND_CHART_READY',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
