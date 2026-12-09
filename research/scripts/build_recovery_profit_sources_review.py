"""Distinguish basket choice, market sensitivity, timing and execution cost."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_recovery_profit_sources import RULES,ANCHOR

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_recovery_profit_sources_results'
ORDER=['原低波','黄金趋势20_60',ANCHOR,*RULES]
def table(d,pct=()):
    z=d.copy()
    for c in pct:
        if c in z:z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.2%}')
    for c in z.select_dtypes('float'):z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.3f}')
    return z.to_markdown(index=False)

def main():
    m=pd.read_csv(OUT/'account_metrics.csv');n=pd.read_parquet(OUT/'account_nav.parquet');tr=pd.read_parquet(OUT/'account_trades.parquet');t=pd.read_parquet(OUT/'targets.parquet');beta=pd.read_csv(OUT/'exante_market_beta_scaling.csv');diag=pd.read_csv(OUT/'arithmetic_profit_mechanism_by_month.csv',parse_dates=['entry']);null=pd.read_parquet(OUT/'exposure_matched_timing_placebos.parquet');coverage=pd.read_csv(OUT/'timing_diagnostic_quote_coverage.csv');checks=json.loads((OUT/'checks.json').read_text(encoding='utf-8'))
    assert not m.duplicated(['pool','rule','account','fee_case']).any()
    for fee,g in tr.groupby('fee_case'):
        minimum,rate=(5,.0005) if fee=='标准费用' else (10,.001);assert np.allclose(g.fee,np.maximum(minimum,g.amount*rate))
    for (pool,rule,account,fee),g in n.groupby(['pool','rule','account','fee_case']):
        v=np.r_[10000,g.sort_values('date').value];dd=v/np.maximum.accumulate(v)-1;a=int(dd.argmin());p=int(np.flatnonzero(v[:a+1]==v[:a+1].max())[-1]);m.loc[m.pool.eq(pool)&m.rule.eq(rule)&m.account.eq(account)&m.fee_case.eq(fee),'peak_to_trough_trading_days']=a-p
    m.to_csv(OUT/'account_metrics.csv',index=False)
    old=pd.read_parquet(ROOT/'research/results/research_two_layer_stock_recovery_results/targets.parquet');old=old[old.rule.eq(ANCHOR)]
    for (pool,rule),g in t.groupby(['pool','rule']):
        expected=old[old.pool.eq(pool)&~old.stock_recovery][['entry','code','weight']].sort_values(['entry','code']).reset_index(drop=True);actual=g[~g.stock_recovery][['entry','code','weight']].sort_values(['entry','code']).reset_index(drop=True);assert expected.equals(actual)
    cols=['original_basket_advantage','constant_exposure_advantage','within_month_timing','basket_minus_wide','wide_advantage','scaled_wide_advantage'];sums=diag.groupby(['pool','sample'])[cols].sum().reset_index();sums.to_csv(OUT/'arithmetic_mechanism_summary.csv',index=False);annualdiag=diag[diag['sample'].eq('共同2020以后')].assign(year=lambda z:z.entry.dt.year).groupby(['pool','year'])[cols].sum().reset_index();annualdiag.to_csv(OUT/'arithmetic_mechanism_by_year.csv',index=False)
    placebo=[]
    for (pool,sample),g in null.groupby(['pool','sample']):
        x=g.arithmetic_advantage.to_numpy();a=g.actual_arithmetic_advantage.iloc[0];placebo.append(dict(pool=pool,sample=sample,trials=len(x),actual=a,random_median=np.median(x),random025=np.quantile(x,.025),random975=np.quantile(x,.975),actual_percentile=np.mean(x<a),upper_tail_p=(1+(x>=a).sum())/(len(x)+1)))
    placebo=pd.DataFrame(placebo);placebo.to_csv(OUT/'timing_placebo_summary.csv',index=False)
    good=m[m.coverage.eq('complete')];standard=good[good.fee_case.eq('标准费用')];windows=standard[standard.account.isin(['连续2019起','连续2020起','近五年','近三年','近一年','六月起'])];windows.to_csv(OUT/'window_comparison.csv',index=False);annual=standard[standard.account.str.fullmatch(r'\d{4}')].pivot(index=['pool','account'],columns='rule',values='net_return').reindex(columns=ORDER);annual.to_csv(OUT/'annual_independent_accounts.csv');stress=good[good.fee_case.eq('双倍费用')&good.account.isin(['近五年','近三年','近一年','六月起'])];stress.to_csv(OUT/'double_fee_comparison.csv',index=False)
    short=standard[standard.pool.eq('动态全行业')&standard.account.isin(['近五年','近三年','近一年','六月起'])].pivot(index='rule',columns='account',values='net_return').reindex(ORDER)
    risk=standard[standard.pool.eq('动态全行业')&standard.account.eq('近五年')][['rule','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','turnover','rebalance_days','fees']].set_index('rule').reindex(ORDER).reset_index()
    scaling=beta.groupby('pool').agg(months=('scale','size'),mean_scale=('scale','mean'),min_scale=('scale','min'),max_scale=('scale','max'),clipped_months=('clipped','sum'),mean_stock_beta=('stock_beta','mean'),mean_scaled_beta=('scaled_beta','mean'),min_common_long=('long_n','min'),min_common_short=('short_n','min')).reset_index();scaling.to_csv(OUT/'beta_control_audit.csv',index=False)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False});fig,axes=plt.subplots(2,2,figsize=(16,10),layout='constrained');colors={ANCHOR:'#8050a0','黄金趋势20_60':'#b5812d','同择时沪深300':'#6898bd','同择时中证500':'#77a58e','同择时双宽基':'#3b7692','同择时双宽基Beta缩放':'#cf7960'}
    for ax,label in zip(axes[0],['近五年','六月起']):
        for rule,color in colors.items():
            z=n[n.pool.eq('动态全行业')&n.rule.eq(rule)&n.account.eq(label)&n.fee_case.eq('标准费用')].sort_values('date');ax.plot(z.date,z.value,label=rule,color=color,lw=1.3)
        ax.set(title='同择时、不同篮子：'+label,ylabel='独立账户净值（元）');ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.15)
    z=null[null.pool.eq('动态全行业')&null['sample'].eq('共同2020以后')];a=z.actual_arithmetic_advantage.iloc[0];axes[1,0].hist(z.arithmetic_advantage*100,bins=45,color='#a4b9c9');axes[1,0].axvline(a*100,color='#8050a0',lw=2,label='真实进出位置');axes[1,0].set(title='同月股票天数不变，仅循环移动位置',xlabel='相对黄金/现金的日毛收益简单加总（百分点）',ylabel='次数（不是独立市场历史）');axes[1,0].legend(fontsize=8)
    z=sums[sums.pool.eq('动态全行业')&sums['sample'].isin(['共同2020以后','2026六月以后'])].set_index('sample').reindex(['共同2020以后','2026六月以后']);xx=np.arange(len(z))
    for k,(col,label,color) in enumerate([('original_basket_advantage','原篮子','#8050a0'),('wide_advantage','双宽基','#3b7692'),('scaled_wide_advantage','Beta缩放宽基','#cf7960')]):axes[1,1].bar(xx+(k-1)*.24,z[col]*100,.24,label=label,color=color)
    axes[1,1].set(xticks=xx,xticklabels=['2020以后完整月','2026六月后完整月'],title='理想化毛贡献：行业差异与市场Beta',ylabel='日收益简单加总（百分点），非复利利润');axes[1,1].axhline(0,color='black',lw=.5);axes[1,1].legend(fontsize=8)
    fig.suptitle('恢复层改善来自哪里：固定进出时间，拆开行业、市场风险和择时\n行情冻结至2026-11-13；新增研究日2026-11-26；不改实盘，非新增样本外',fontsize=14);fig.savefig(OUT/'recovery_profit_sources.png',dpi=150);plt.close(fig)
    text=r'''# 恢复层收益来源：同择时换篮子与暴露天数置换

研究日期2026-11-26，价格冻结至2026-11-13。高广度A、黄金防守、恢复条件、退出条件与目标转换日期全部固定，未改实盘/看板。本轮新增{NEW}个真实现金账户，原有控制组复用并核验。

## 先说机制结论

这里的“改善”指恢复层相对黄金/现金在近一年、六月的局部增量，不是整个历史全面升级。证据更偏向**持有对象的行业韧性与风险差异**，尚不支持把它解释为稳定的大盘反弹择时能力。

- 同样进出时点，六月独立1万元：原五行业+4.20%，沪深300−7.79%、中证500−16.46%、双宽基−12.04%、Beta缩放双宽基−3.94%。原篮子先前已核验，利润主要来自银行、白酒，不能把这一段外推成普遍上涨规律。
- 一维市场Beta不能解释全部差距。近五年原篮子实际账户Beta0.431、Beta缩放宽基0.425，净收益分别110.38%与94.85%；原篮子手续费还更高（2128元对1415元）。但这不是完全风险中性比较，剩余差额仍可含行业/风格、非线性与估计误差，不能命名纯Alpha。
- 同月股票天数不变、循环移动进出位置，2020后真实时点仅位于随机分布约42.1%分位，上尾p约0.580；2019起约39.1%分位。六月后约86.5%分位、上尾p约0.136，近期相对有利，但样本很少、未校正多重研究，不能证明稳定优势。
- 理想化日毛贡献分解中，2020后实际原篮子相对防守的简单加总约9.85个百分点，相同月均股票暴露的参照约11.88个百分点，月内时点项约−2.03个百分点。2022、2024、2026时点项为正，2021、2023、2025为负，方向不稳定。这些数字不是复利利润，也不是实际账户人民币归因。

因此不继续把这套恢复信号包装成“看准大盘”。下一步应先解释原低波篮子的行业和风格暴露，并固定恢复规则作对照，而不是继续优化入场阈值；近期银行白酒赚钱不构成将它们永久加入组合的依据。

## 1. 本轮检验的问题

上一轮动态池六月回补赚4.20%，但固定11类亏3.08%。这可能是入场退出时间有信息，也可能是恰好持有银行、白酒等较有韧性的行业，或只是市场Beta不同。因此本轮不继续改信号，只换恢复时买的股票篮子。

主恢复规则仍是：低广度B<70%，沪深300与中证500过去20日均上涨，行业20日正收益比例相对5日前扩大时才入场；已持股票后，宽基共同转正条件失效就退出。周末收盘判断、下一交易日收盘执行。月初冻结原低波五只，黄金20/60双正才防守持有，否则现金。高广度原A五档不变。

## 2. 四个对照只改什么

| 对照 | 恢复时持有 |
|---|---|
| 原篮子 | 月初原低波五行业，各20% |
| 同择时沪深300 | 沪深300ETF 510300，100% |
| 同择时中证500 | 中证500ETF 510500，100% |
| 同择时双宽基 | 两只各50% |
| 同择时双宽基Beta缩放 | 双宽基按事前Beta比缩小，余下现金，不加杠杆 |

宽基只是事先定义的机制对照，不是用这两只代替全市场行业样本。所有目标转换日、月初等待规则与防守时段相同，但真实交易笔数不相同：宽基仅1—2只，原篮子5只，所以有最低佣金差异。真实账户展示该差异，毛收益诊断则暂去除费用；不能把少付费用当作行业选取优势。

## 3. 数据覆盖与风险配平

起点目录1870ETF、1848有行情、673行业候选；动态2019起71ETF/65历史指数键/28行业/95月/2033时点，早期每期5起、2020后11—28行业；固定2020初11类24只历史代表ETF。黄金审查全部16产品，按历史流动性选代表。没有重新筛成功ETF，没有加入白银，上市、退市、分类、同指数重复及成分历史不完整等既有限制保留。

Beta配平仅使用每个月初信号之前的数据。在相同完整训练日期上，252/60日单市场带截距OLS后取平均：

$$r_{i,d}=a_i+b_i r_{300,d}+\varepsilon_{i,d},\qquad b_{篮子}=\sum_i w_i b_i,\quad b_{宽基}=\tfrac12(b_{300}+b_{500}).$$

$$q_m=\min(1,\max(0,b_{篮子}/b_{宽基})),\qquad w_{300}=w_{500}=q_m/2,\quad w_{现金}=1-q_m.$$

这不是原A中的双因子Beta，也不是Barra或策略绩效回归Beta。这里只近似匹配一维市场敏感度，不能同时匹配规模、行业、估值、流动性和波动；比值超出0—1时会截断，不实现完全配平。

{SCALE}

动态66个低广度月有3个截断，固定池59个月有16个截断。每个模型最低200/50联合有效日要求均满足，具体日期与系数在exante_market_beta_scaling.csv。不得用事后实现Beta倒推仓位。

## 4. 真实扣费账户

全部独立1万元、100份、双侧万五且最低5元、股票ETF零印花税、现金不计息。区间不是月初时等下一月初后才允许恢复交易，避免继承已有仓位。价格、分红、拆分、现金与份额日账本逐日闭合。2026截至11月13日。

{SHORT}

近五年指标：

{RISK}

完整逐年独立账户：

{ANNUAL}

全部收益、年化、波动、夏普、Alpha/Beta、最大回撤与峰谷/修复交易日、换手及实际调仓频率见account_metrics.csv。评价用当时可得1年期中国国债利率；现金实际不计息。2010数据不足、固定池2019未定义继续列明，未以现金填补未知历史。

## 5. 把“承担了多少股票风险”与“何时承担”拆开

这部分是统计诊断，不是现金回测。按月初冻结五行业的固定权重计算理想化每日组合收益r篮子,d，防守资产收益r防守,d，S_d为真实恢复规则在该段日收益开始前已经执行的股票状态（0或1）。实际转换收盘当日的收益仍属于旧仓，状态从下一交易日生效，避免偷用同日收盘。

$$G=\sum_d S_d(r_{篮子,d}-r_{防守,d}).$$

令每月有效日的平均股票状态为\(\bar S_m\)，则有恒等式：

$$G=\sum_m\bar S_m\sum_{d\in m}(r_{篮子,d}-r_{防守,d})+\sum_m\sum_{d\in m}(S_d-\bar S_m)(r_{篮子,d}-r_{防守,d}).$$

第一项是保持相同月平均股票暴露的毛贡献，第二项是月内选择承担这些暴露的时点所对应的增量。\(\bar S_m\)事后才知道，不是可提前交易的常数仓位规则。

{MECHANISM}

单位是日简单收益的加总，不是多年复利收益、现金利润或Jensen Alpha。每日固定权重意味着理想化日再平衡，原现金账户只在既定转换日重置，因此不能拿这几项凑成实际人民币利润。最后一个不足整月的2026年11月剔除，缺报价日双方共同排除{EXCLUDED}条产品池/日记录，详细逐月覆盖见timing_diagnostic_quote_coverage.csv；没有把缺失当成零。

## 6. 同样暴露天数，真实进出位置是否更好？

对每个低广度月份，保持S序列中股票天数不变，将整个序列循环平移随机距离，保留大部分连续段结构。5000次随机路径独立移动各月，再比较毛贡献G。该诊断允许事后知道股票天数，不是可执行策略；没有佣金、整手、税或本金路径，不能用它报告投资夏普。

{PLACEBO}

上尾p=(1+随机路径不低于真实的次数)/(5000+1)。这是本次历史及置换设计下的条件位置，不是校正长期反复研究后的显著性，也不是5000个独立市场周期。股市收益异方差、事件聚集、月边界和循环平移不完全可交换，都限制其解释。

## 7. 行业与市场敏感度的剩余差异

相同S下还满足：

$$G_{篮子}=G_{双宽基}+\sum_d S_d(r_{篮子,d}-r_{双宽基,d}).$$

表中basket_minus_wide为第二项，scaled_wide_advantage为使用当时Beta缩放后双宽基相对于防守的毛贡献。这有助于判断减少市场风险能解释多少，但剩余差额仍可能混合行业和风格、低波暴露、估计误差及运气，不能直接叫独立Alpha。

逐年分解保留：

{YEAR}

2026六月后的银行、白酒具体现金利润已在上一轮逐笔审计，不能仅因这两类贡献大就固定下一次仍买它们。原行业篮子是月初按历史低波选择，不是本轮事后挑赢家。

## 8. 双倍费用对照

{STRESS}

费率和最低收费同时加倍，重算现金与整手，不是从原净收益扣估计费用。宽基订单少，本来就有执行优势；市场敏感度缩放也会改变资金占用及后续份额，不能将所有账户差称作择时能力。

## 9. 如何理解这轮机制证据

先看相同时间下换篮子的效果，再看一维市场Beta缩放，最后看相同暴露天数的时点移动。只有三者结合，才不会把“多持了股票”“持的是防御行业”和“真的会择时”混成一个结论。若宽基在相同时段仍差、而原篮子较好，收益更依赖选取对象；若真实时点并未优于置换，则不应宣称抓住稳定大盘反弹规律。

本轮继续保持恢复信号冻结。下一步可研究股票篮子相对于大盘的风格及共同风险，并以更多年份验证，不能因某个月银行白酒赚钱就追配它们。原S001、黄金现金候选和两层恢复候选均保留，不修改实盘或看板；新增旧历史不是新增样本外。

![恢复层收益来源](recovery_profit_sources.png)
'''
    pct=['net_return','cagr','volatility','alpha','max_drawdown'];metriccols=['pool','rule','account','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','turnover','rebalance_days','fees']
    text=text.replace('{NEW}',str(checks['new_cash_accounts'])).replace('{SCALE}',table(scaling)).replace('{SHORT}',table(short.reset_index(),list(short.columns))).replace('{RISK}',table(risk,pct)).replace('{ANNUAL}',table(annual.reset_index(),ORDER)).replace('{MECHANISM}',table(sums,[x for x in sums if x not in ['pool','sample']])).replace('{EXCLUDED}',str(int(coverage.excluded_days.sum()))).replace('{PLACEBO}',table(placebo,['actual','random_median','random025','random975','actual_percentile'])).replace('{YEAR}',table(annualdiag,[x for x in annualdiag if x not in ['pool','year']])).replace('{STRESS}',table(stress[metriccols],pct))
    (OUT/'恢复层的行业风险与择时收益来源.md').write_text(text,encoding='utf-8');assert '{SHORT}' not in text
    checks['non_recovery_targets_unchanged']=True;checks['fee_schedules_verified']=True;checks['no_duplicate_accounts']=True;(OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8');print('RECOVERY_PROFIT_SOURCES_REVIEW_READY',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
