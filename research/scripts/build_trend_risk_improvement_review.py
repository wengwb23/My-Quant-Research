"""Compare failed exit rules with a subsequent benchmark-risk exposure hypothesis."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_trend_failure_exits import BASE,OUT as EXITS
from research_benchmark_risk_budget import OUT,MODELS

def table(d):
    x=d.copy()
    for c in ['net_return','cagr','volatility','alpha','max_drawdown','median_increment','exposure','scaled_estimated_vol','original_estimated_vol']:
        if c in x:x[c]=x[c].map(lambda v:'—' if pd.isna(v) else f'{v:.2%}')
    for c in x.select_dtypes('float'):x[c]=x[c].map(lambda v:'—' if pd.isna(v) else f'{v:.3f}')
    x=x.rename(columns={'pool':'样本池','rule':'规则','account':'独立账户','fee_case':'费用情景','net_return':'净收益','cagr':'年化收益','volatility':'年化波动','alpha':'年化Alpha','beta':'Beta','sharpe':'夏普','max_drawdown':'最大回撤','turnover':'单边换手倍数','rebalance_days':'实际调仓日','fees':'佣金元','median_increment':'收益增量中位数'})
    return x.to_markdown(index=False)

def main():
    m=pd.read_csv(OUT/'account_metrics.csv');n=pd.read_parquet(OUT/'nav.parquet');screen=pd.read_csv(OUT/'necessary_screen.csv');roll=pd.read_csv(OUT/'old_history_rolling.csv');bridge=pd.read_csv(OUT/'profit_cost_bridge.csv');audit=pd.read_csv(OUT/'risk_budget_audit.csv');exitm=pd.read_csv(EXITS/'account_metrics.csv');exitcheck=json.loads((EXITS/'checks.json').read_text(encoding='utf-8'));check=json.loads((OUT/'checks.json').read_text(encoding='utf-8'))
    std=m[m.coverage.eq('complete')&m.fee_case.eq('标准费用')];summary=std[std.account.isin(['2020至2025','近5年','近3年','近1年','2026年初起','2026前五月','2026六月起'])]
    named=['2020至2025','2026年初起'];ex=exitm[exitm.pool.eq('动态全行业')&exitm.account.isin(named)&exitm.fee_case.eq('标准费用')]
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,2,figsize=(15,9))
    for ax,(pool,label) in zip(axes.flat,[('动态全行业','2020至2025'),('动态全行业','2026年初起'),('2020初固定11类','2020至2025'),('2020初固定11类','2026年初起')]):
        for rule in [BASE,*MODELS]:
            g=n[n.pool.eq(pool)&n.rule.eq(rule)&n.account.eq(label)&n.fee_case.eq('标准费用')].sort_values('date');ax.plot(pd.to_datetime(g.date),g.value/10000,label=rule)
        ax.set_title(pool+' '+label+'（各自1万元）');ax.grid(alpha=.25);ax.legend(fontsize=8);ax.tick_params(axis='x',rotation=20)
    fig.suptitle('不猜反转，先约束入场风险：相对沪深300的事前波动预算\n行情冻结2026-11-13；两阶段探索，非新增样本外');fig.tight_layout();fig.savefig(OUT/'risk_budget_review.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(13,4))
    for rule in [BASE,*MODELS]:
        g=n[n.pool.eq('动态全行业')&n.rule.eq(rule)&n.account.eq('2019起连续')&n.fee_case.eq('标准费用')].sort_values('date');v=g.value.to_numpy();d=v/np.maximum.accumulate(np.r_[10000,v])[1:]-1;ax.plot(pd.to_datetime(g.date),d*100,label=rule)
    ax.legend();ax.grid(alpha=.25);ax.set_ylabel('回撤 %');fig.tight_layout();fig.savefig(OUT/'risk_budget_drawdown.png',dpi=150);plt.close(fig)
    summaryrisk=audit[audit.asset.ne('现金')].groupby(['pool','rule','asset']).agg(months=('entry','nunique'),mean_exposure=('exposure','mean'),min_exposure=('exposure','min'),cap_months=('exposure',lambda v:int(v.lt(.999999).sum())))
    summaryrisk.to_csv(OUT/'risk_budget_summary.csv')
    annual=std[std.account.str.contains('逐年独立')].pivot(index=['pool','account'],columns='rule',values='net_return');annual.to_csv(OUT/'annual_accounts.csv')
    # Independent check that saved curve endpoints reconcile to each metric and no accounts duplicate.
    keys=['pool','rule','account','fee_case'];assert not m.duplicated(keys).any()
    last=n.sort_values('date').groupby(keys).tail(1).merge(m[keys+['final']],on=keys,validate='one_to_one');assert np.allclose(last.value,last.final)
    check.update(saved_curve_final_values_verified=len(last),no_duplicate_labels=True)
    (OUT/'checks.json').write_text(json.dumps(check,indent=2),encoding='utf-8')
    passed=screen.loc[screen.passes_return_screen,'rule'].tolist()
    extra_path=OUT/'half_control_and_adverse_execution.csv'
    extra=pd.read_csv(extra_path) if extra_path.exists() else pd.DataFrame()
    text=rf'''# 改良趋势反转风险：退出失败后，改检验入场风险预算

研究日期2026-11-27，行情统一冻结2026-11-13以与既有实验公平比较，不是截至今天。第一阶段{exitcheck['new_ledgers']}个退出候选账本；失败后提出第二阶段{check['new_ledgers']}个风险预算账本，总计{exitcheck['new_ledgers']+check['new_ledgers']}次旧行情重算。第二阶段不是事前统一预注册、两者也都不是新增样本外。全部未修改实盘、看板或S001。

## 本轮判断

行业与黄金都做宽基风险预算，是值得保留的风险控制备选，不能称全面提高收益：动态2020—2025净收益182.00%→172.94%，夏普1.019→1.073；近五年收益111.28%→106.50%，最大回撤21.34%→11.41%；2026年内收益6.53%→7.62%，最大回撤21.11%→10.96%。固定池2026年内−8.23%→−3.24%，最大回撤23.95%→15.48%，仍会亏损。

改善机制主要是少暴露于高波动资产，并非A筛选更准：2026动态黄金毛损益多696.50元，行业毛损益少587.80元，佣金少0.72元，净多109.42元。只约束行业今年反而少赚，不能漏掉黄金风险。旧总收益两池并未都提高、旧滚动四格也只三格非负，因此未通过最大收益版本的必要筛选。该方案作为风险层继续研究，不替换正式策略。

## 1. 为什么不采用更快止损

第一阶段固定原月度选择，仅周度行业R20转负退出、黄金R20与R60同时转负退出，或两者组合。三者都未通过截至2025的两池滚动收益必要筛选，2020—2025两池总收益也都低于不退出版本。

动态2020—2025，行业提前卖出39笔，其中26笔在下次月度成交前复权价格上涨；黄金双负退出仅2笔，两笔之后均上涨。它们不是独立样本，未完整结束月份排除，这些数量仅描述该单一标准费用连续账户，不把跨账户重复事件相加。行业退出净少赚1864.71元，但佣金反而少10.59元，主要损失是卖出后少参与行情及资金路径影响，并非手续费变高。2026行业退出仅多赚80.70元，不能拿这一小改善覆盖长历史失败。

{table(ex[['rule','account','net_return','sharpe','max_drawdown','fees']])}

完整失败结果见[行业与黄金退出](../research_trend_failure_exits_results/行业与黄金趋势失效退出检验.md)。修改2026以后的价格不改变截至2025的50个动态退出信号，已做因果时间检查；这不等于证明整个数据仓库无偏差。

## 2. 从入场风险约束推导仓位，而不是再挑止损点

原月度选择、黄金20/60入场、广度70%及五档行业内部配比都不变，只把名义总投入比例改成c，其余留现金。

令w为原组合权重，m为510300市场收益，分别用信号日前含当日252日、60日的共同有效收益做Ledoit–Wolf收缩协方差，最低200/50观测。取两窗协方差平均，抽取组合子矩阵与市场方差：

$$\widehat\Sigma_t=\tfrac12(\widehat\Sigma_{{252,t}}+\widehat\Sigma_{{60,t}}),\qquad
\widehat v_{{p,t}}=w_t^\top\widehat\Sigma_{{p,t}}w_t,\quad
\widehat v_{{m,t}}=(\widehat\Sigma_t)_{{m,m}}.$$

仓位选择问题是：不加杠杆，并尽量保留原投入，但估计总波动不超过同期宽基。

$$\max_{{0\le c\le1}}c\quad\text{{subject to}}\quad c^2\widehat v_{{p,t}}\le\widehat v_{{m,t}}.$$

因此有闭式解：

$$c_t=\min\left(1,\sqrt{{\widehat v_{{m,t}}/\widehat v_{{p,t}}}}\right),\qquad
w^*_{{i,t}}=c_tw_{{i,t}},\qquad w^*_{{cash,t}}=1-c_t.$$

现金原本就是目标时维持现金。一个版本只约束行业，另一个同时约束黄金。黄金只是用沪深300作人民币风险预算参照，不代表两者是同类资产，也不声称黄金收益与股票可互换。

这个解由选定风险约束推出，但选沪深300作风险目标、252/60与收缩估计仍是建模假设，不能声称为最大收益最优仓位。共同样本收缩下的市场方差也会依赖所估的资产集合。约束的是事前估计总波动，不是未来实际波动、最大回撤或Beta≤1；大盘本身剧烈波动时相对预算也可能宽松。月中不调整，仍有跳空和估计滞后风险。

例如c=0.6时，行业五档从30/25/20/15/10%变为18/15/12/9/6%，现金40%；黄金目标则60%黄金、40%现金。100份取整、费用和成交日价格会改变实际权重，事前名义约束不等于成交后严格相等。

## 3. 覆盖、费用和边界

目录1870、1848有行情、673行业候选；动态实际71ETF/65指数键/28类/95月2033行业月观察，固定2020初11类另测，黄金16产品按历史可得性选代表。同指数高度重复，分类与部分身份为静态代理，退市更名覆盖仍有限。逐期池规模、目录与排除原因在本目录附表，沿用上一轮完整审计，不把实际五只持仓当信号全池。

2010真实ETF同规则不足保留，不制造早期收益；动态2019、固定2020起。近五/三/一年、2026年内、前五月、六月、各自然年全部独立1万元，空仓等下一月度调仓，不继承历史仓位。六月两个候选仍与基线一样空仓，不能创造新机会。六月新账户0不等于继承旧仓没有损失，前一轮连续账户六月后−4.39%的基线记录保留。

每笔双边万五最低5，ETF印花税0、100份取整、现金实际利息0，期末不强制清仓；双倍费用万十最低10另测。Sharpe/Alpha按历史可见中国1年期国债，回归基准510300；Alpha是混合资产相对股票的统计截距，不是纯选行业能力。下方另附全资产风险版本与固定半仓的组合执行压力，不直接套用旧策略的压力结果。

## 4. 全部独立区间结果

{table(summary[['pool','rule','account','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','turnover','rebalance_days','fees']])}

完整峰/谷/修复日、峰谷/谷修复/总修复时长、实际起止、首次信号及成交日见account_metrics.csv；年度全部指标也在该文件，年度净收益另存annual_accounts.csv。单一区间年化、夏普及样本较少的Alpha都不宜过度解读。

## 5. 旧行情收益筛选与实际仓位

{table(screen)}

通过原收益必要筛选：{'、'.join(passed) if passed else '无'}。该筛选要求四格旧滚动中位增量不负且两池2020—2025净收益提高，并不直接评价全部风险收益取舍。风险更低但收益也低的版本可作风险控制研究，不能因此声称实现了超额收益改善。

{table(roll)}

{table(summaryrisk.reset_index())}

## 6. 费用加倍与改善来源

{table(m[m.coverage.eq('complete')&m.fee_case.eq('双倍费用')][['pool','rule','account','net_return','sharpe','max_drawdown','fees']])}

{table(bridge)}

净增量=行业毛损益变化＋黄金毛损益变化−额外佣金，逐账户严格对平。减少原风险资产投入是核心机制，不是A排名信息增强；也可能少赚单边上涨。现金的复利与整手路径影响会传到之后所有资产，所以上述只是实现账户归因，不是独立因果效应。不能把利润差全部叫择时Alpha。

## 7. 固定半仓参照与不利执行

补充30个账户配置，固定50%投资只是透明的机械减仓参照，未选取历史最佳比例，也不与动态预算严格风险匹配。组合压力为双边万十最低10元、额外推迟一个交易日、买入价提高15bp与卖出价降低15bp，真实现金与整手重算；信号仍冻结在原日，不能使用延迟日的新价格重新估计权重。压力后的持仓按真实收盘估值，成交差额进入损益。未模拟涨跌停排队与真实市场冲击。

{table(extra[['pool','rule','account','fee_case','net_return','sharpe','max_drawdown','fees']]) if len(extra) else '补充执行对照尚未生成，不能声称已通过。'}

风险预算相对固定半仓的差异混合了平均仓位、资产价格路径和时间变化，不可直接叫择时收益；若需要证明动态变化本身有信息，还需同暴露预算置换与后续未见行情，不能只看上表胜负。

![两池净值](risk_budget_review.png)

![动态池长期回撤](risk_budget_drawdown.png)
'''
    (OUT/'趋势反转退出与宽基风险预算改良.md').write_text(text,encoding='utf-8');print('TREND_RISK_IMPROVEMENT_REVIEW_READY',flush=True)

if __name__=='__main__':main()
