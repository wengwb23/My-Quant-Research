"""Auditable explanation of strategy profit, style exposure and the A increment."""

# Shared project locations and imports, independent of the script folder.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_root = getattr(_layout_sys.modules.get('project_paths'), 'ROOT', None)
if _layout_root is None:
    _layout_file = _LayoutPath(globals().get('__file__', _LayoutPath.cwd() / '_generated.py')).resolve()
    _layout_root = next(p for p in _layout_file.parents if (p / 'project_paths.py').is_file())
if str(_layout_root) not in _layout_sys.path:
    _layout_sys.path.insert(0, str(_layout_root))
from project_paths import ROOT as PROJECT_ROOT, source_path

import numpy as np
import sys
import pandas as pd
import statsmodels.api as sm
import summarize_etf_A01 as shared
from research_etf_return_sources import ROOT,OUT,COLS,LABELS
from research_etf_return_sources_ablation import NAMES

SECTORS={'telecom':'通信','oil_gas':'油气','metals':'有色金属','bank':'银行','chemicals':'化工',
 'consumer':'消费','defense':'国防军工','environment':'环保','healthcare':'医疗医药','electronics':'电子',
 'insurance_finance':'保险金融','software':'软件','semiconductor':'半导体','media':'传媒',
 'industry_machinery':'工业机械','auto':'汽车','clean_energy':'新能源','utilities':'公用事业',
 'appliances':'家电','securities':'证券','retail_tourism':'零售旅游','construction':'建筑',
 'agriculture':'农业','transport':'交通运输','steel':'钢铁','coal':'煤炭','materials':'建材材料','realestate':'房地产'}


def main():
 sys.stdout.reconfigure(encoding='utf-8')
 shared.LABELS=NAMES
 risk,_=shared.metrics(OUT/'ablation/accounts_continuous_10000')
 annual,_=shared.metrics(OUT/'ablation/accounts_annual_10000')
 d=pd.read_parquet(OUT/'account_and_factor_panel.parquet')
 ablation=pd.read_parquet(OUT/'ablation/accounts_continuous_10000/daily_nav.parquet')
 raw=ablation[ablation.rule.eq('raw_momentum')].set_index('date').value.sort_index()
 d['active']=d.strategy-(raw/raw.shift().fillna(10000)-1)
 common=d.dropna(subset=COLS+['active'])
 active_rows=[]
 for scope,g in [('all',common),*list(common.groupby('branch'))]:
  for model,c in [('market',['market']),('old_two',['market','spread']),('all_seven',COLS)]:
   fit=sm.OLS(g.active,sm.add_constant(g[c])).fit(cov_type='HAC',cov_kwds={'maxlags':5})
   for term in fit.params.index:
    ci=fit.conf_int().loc[term]
    active_rows.append(dict(sample=scope,model=model,term=term,beta=fit.params[term],t=fit.tvalues[term],
                            low=ci.iloc[0],high=ci.iloc[1],r2=fit.rsquared,n=len(g)))
 active=pd.DataFrame(active_rows);active.to_csv(OUT/'A_incremental_style_regressions.csv',index=False)
 monthly=pd.read_parquet(OUT/'ablation/monthly.parquet')
 piv=monthly.pivot(index='entry',columns='rule',values='gross')
 breadth=monthly.drop_duplicates('entry').set_index('entry').breadth
 delta=(piv.original-piv.raw_momentum)[breadth.ge(.7)]
 fit=sm.OLS(delta.to_numpy(),np.ones((len(delta),1))).fit(cov_type='HAC',cov_kwds={'maxlags':3})
 checks=pd.DataFrame([dict(high_months=len(delta),mean_gross_difference=delta.mean(),wins=int(delta.gt(1e-12).sum()),
                          losses=int(delta.lt(-1e-12).sum()),unchanged=int(delta.abs().le(1e-12).sum()),
                          without_best3=delta.drop(delta.nlargest(3).index).mean(),hac_t=fit.tvalues[0])])
 checks.to_csv(OUT/'A_incremental_checks.csv',index=False)
 reg=pd.read_csv(OUT/'factor_regressions.csv')
 linked=pd.read_csv(OUT/'linked_return_contributions.csv')
 pnl=pd.read_parquet(OUT/'actual_etf_pnl.parquet')
 branch=pnl.groupby('branch').pnl.sum().rename('净利润（元）').to_frame()
 branch['占全期净利润']=branch.iloc[:,0]/pnl.pnl.sum()
 sectors=pnl.groupby('category').pnl.sum().sort_values(ascending=False).rename(index=SECTORS).rename('净利润（元）').to_frame()
 sectors['占全期净利润']=sectors.iloc[:,0]/pnl.pnl.sum()
 state=reg[reg['sample'].isin(['普涨追强','低波防守'])&reg.model.eq('all_seven')&reg.term.ne('const')]
 state_view=state.pivot(index='term',columns='sample',values='beta').reindex(COLS).rename(index=LABELS)
 global_view=reg[reg['sample'].eq('all')&reg.model.eq('all_seven')].copy()
 global_view['term']=global_view.term.map(lambda x:LABELS.get(x,x))
 gross=linked[linked.model.eq('all_seven')&linked['sample'].eq('all')].copy()
 gross.term=gross.term.map(LABELS)
 gross['贡献（百分点）']=gross.initial_capital_contribution*100
 gross=gross[['term','cny','贡献（百分点）']]
 sensitivity=linked[linked['sample'].eq('all')&linked.model.isin(['all_seven','stock_five'])&linked.term.eq('Size')]
 report=r'''# 广度择势策略：收益究竟来自哪里

## 核心判断

目前更有证据的画像是“普涨时追逐行业相对强势，其他时候转向低波、低换手与价值防守”。它会随广度切换风险风格。整套策略的214.58%累计收益不是A因子自身的收益，也不是已经证明的纯alpha。

有两个不同层次：组合本身明显带有市场与500−300混合价差暴露，并有偏小市值倾向；但A相对原始动量所增加的收益，现有这些常见风格代理仍解释得很少。后者应保留为“行业选择、未建模风险及可能的研究偏差”，不能强行取一个纯风格名字。

## 样本与实际账户

原策略不改变，以1万元从2020-01-02运行至2026-11-02，最终31458.30元，净赚21458.30元；单边万五、每笔最低5元、ETF印花税0、100份整手，计入分红与拆分。行业损益从交易流水、每日市值及分红应收款逐日重建，严格对上实际净值，不依赖风格回归。

全期对照均使用相同账户引擎、日期与资金。原始动量版只把A换成过去20日原始收益，保留两个窗口的中位数持续筛选、广度分支和普涨排名权重。始终低波用于展示模块差异；沪深300持有账户按同一引擎处理整手、费用、现金和月度可用现金再投资，不等于不含现金限制的复权价格比值。

'''
 report+=shared.display(risk)
 report+='\n## 盈利发生在哪个分支\n\n'+shared.table(branch.assign(占全期净利润=branch['占全期净利润'].map(lambda x:f'{x:.2%}')).round(2).reset_index())
 report+=r'''
全82个月中有24个普涨分支。按实际资金规模和所属持有区间加总，约97.2%的净利润来自普涨追强，低波分支累计净赚596元。这个比例是实际元损益分布，受本金增长和复利影响，不是时间加权收益，更不是证明换到任何普涨资产都能赚同样的钱。调仓日价格收益与费用按结束的持有区间归类，初始费用归入初始分支。

## 实际赚钱的行业

'''
 report+=shared.table(sectors.assign(占全期净利润=sectors['占全期净利润'].map(lambda x:f'{x:.2%}')).round(2).reset_index())
 report+=r'''
通信、油气、有色金属三类合计约占全期净利润55.6%；加银行和化工，约74.5%。这些是实际持仓损益归属，含已实现、持有期价格变化和分红，费用也已分配到ETF。它表明赚到的行情跨越科技与资源、金融，不是固定押某一个行业。行业名称采用原研究的粗分类；分类本身仍有局限。

## 风格代理如何构造

没有官方Barra历史数据。使用自建、行业内分组的股票风格收益。股票研究池每月只有154—248只股票、中位数220只，9—16个行业；不能视为覆盖全A股的正式Barra。月末已知特征用于下月分组，不按未来收益分组。

Size为对数总市值，正方向“大减小”；Momentum为约12个月剔除最近20日的收益，正方向“长期强减弱”；Liquidity为20日日均换手率的对数，正方向“高换手减低换手”；EarningsYield为PE倒数，正方向“高盈利收益率减低盈利收益率”；Volatility为20日日收益标准差，正方向“高波减低波”。

每行业至少8只股票，最高三分之一与最低三分之一等权收益相减，再行业等权。日收益两端及行业汇总至少80%有效覆盖；因此缺失会影响实际有效权重。因子是未扣费的研究参照，不是可执行多空账户，也没有对其他全部风格严格正交。

七因子模型包括市场超额收益、500−300、五个股票风格；截距带入，标准误HAC(5)。风格共同数据期为2020-01-03至2026-09-30，共1635个完整日收益。完整风格归因结算到9月30日；不能与11月2日的全期金额混加。

## 哪些风格最清楚

'''
 report+=shared.table(global_view[['term','beta','t','low','high','r2']].round(4))
 report+=r'''
全期市场暴露为正，500−300混合价差暴露为正，Size为负；偏小市值的系数证据较清楚。但标准的长期股票Momentum证据较弱，不能把整个利润解释为“股票动量因子”。行业20日相对动量与股票12减1个月Momentum不同；这个检验也不能否定行业动量。

回归R²约61.4%只表示这些代理解释了日收益变动的比例，不表示61.4%的利润来自因子。市场单因子β在全期约0.83，同期市场本身收益有限，也不能把0.83或R²当作利润比例。

## 风格随广度切换

下表为相同股票风格代理的分状态事后净收益回归系数，不是预测系数，也不是某风格在利润中的占比。

'''
 report+=shared.table(state_view.round(4).reset_index())
 report+=r'''
普涨期最清楚的特征是更强的500−300混合价差暴露、较低盈利收益率一侧，以及高波动一侧；低波期更偏高盈利收益率、低换手，并带偏小市值倾向。普涨的Momentum方向为正但证据不强；未测正式Growth因子，不能把低盈利收益率直接叫纯成长。

全期平均的盈利收益率和波动系数接近0，不能据此说策略没有这些风格：两个分支方向相反，会互相抵消。这是本轮比只看全期回归更重要的发现。

## 模型估计的利润贡献

按“普涨／低波”分别估计事后β，在实际每日资产规模上链接收益贡献。下表截至2026-09-30，实际累计净收益221.94%，净利润22194元；以后到11月2日又发生了损益变化。

'''
 report+=shared.table(gross.rename(columns={'term':'模型分项','cny':'贡献（元）'}).round(2))
 report+=r'''
各项严格加总为该截止日账户损益。公式为：

$$r_{P,t}=r_{f,t}+\sum_k\hat b_{k,s(t)}f_{k,t}+u_t-c_t,$$

$$C_k=\sum_t V_{t-1}\hat b_{k,s(t)}f_{k,t},\qquad
\sum_k C_k+C_f+C_u-C_{\rm fees}=V_T-V_0.$$

$s(t)$为收益所属持有区间的策略分支，$\hat b$使用该分支全样本事后回归，不能用于提前交易。费用使用实际交易流水；未解释项加回显式费用再单列费用。无风险项是超额收益回归的基准分解项，并非账户真的收到国债利息，现金仍不计息。

这套模型中，500−300价差贡献约41.75个百分点，是最明显的已识别风格项；价值、高低换手和波动项也有正贡献。Size只有约1.50个百分点，不能因负Size系数显著，就认定主要靠小盘赚钱。仍有约127.94个百分点处于未解释池，其中包括模型截距、行业选择、未捕捉的共同风险、误差及研究偏差；不可称为纯alpha。

## 归因并不唯一

相同截止日期，去掉500−300，仅用市场加五种股票风格重新归因，Size贡献从约1.50变成21.79个百分点。说明混合价差与Size等代理重叠，归因金额会重新分配；不能精确声称多少比例“属于纯小盘”。模型相关系数及另一组金额保存在factor_correlations.csv和linked_return_contributions.csv。

## A自身是否只是多买了某个风格

'''
 av=active[active['sample'].eq('all')&active.model.eq('all_seven')]
 report+=shared.table(av[['term','beta','t','low','high','r2']].round(5))
 intercept=av[av.term.eq('const')].iloc[0]
 report+=f'\n原A相对原始动量，在高广度24个月的平均月毛收益差约{delta.mean():.2%}；去掉改善最大的3个月后约{checks.without_best3.iloc[0]:.2%}。逐年独立账户除2025年外均高于原始动量，但均为已经研究过的历史。\n'
 report+=f'\n对两个实际账户的日收益差回归，七因子仅解释约{intercept.r2:.2%}的日差异波动，截距按252倍日截距约{252*intercept.beta:.2%}，HAC t约{intercept.t:.2f}。这不是“98.9%的利润是alpha”，也不是保证未来仍有该截距；只是现有这些风格代理无法把A的增量完整命名为Size、股票Momentum等风格。有限股票池的覆盖不足、行业相对强弱和反复研究偏差都可能留在余项中。\n'
 report+=r'''
## 当前可说与不可说

目前有证据支持：整套策略是一种状态切换的行业相对动量配置，普涨期偏中盘／高弹性／较低盈利收益率一侧，其他时期转向低波价值与低换手防守。其收益主要在普涨窗口兑现，实际获利行业分布也支持跨行业轮动。

还不能准确说：原A增加的收益已经被某一个标准Barra风格解释清楚，或未解释部分就是可持续的独立alpha。原500−300的优势可能与剥离混合风格后更好保留行业差异有关；本轮确认了组合现象与对照增量，尚未完成因果机制证明。

## 逐年独立回测及指标

'''
 report+=shared.display(annual,True)
 recovery=pd.concat([risk.assign(scope='连续'),annual.assign(scope='逐年')])[['scope','period','rule','recovery']]
 recovery.rule=recovery.rule.map(NAMES)
 report+='\n'+shared.table(recovery)
 report+=r'''

收益和风险指标沿用约定：实际自然日年化，日波动×√252，历史已知中国1年期国债收益率用于夏普和超额收益回归，α按252倍日截距，β相对沪深300ETF；最大回撤包含初始本金，修复以交易日计；区间换手为买卖额/(2×平均资产)，调仓次数排除初次建仓及期末清仓。年度边界为年初首交易日至次年首交易日，2026截至11月2日。

原策略未改动。所有历史都已多次尝试和研究，82个月且仅24个普涨信号，不构成独立样本外验证；历史ETF覆盖与静态行业分类仍是限制。研究没有官方Barra，不能把代理结果提升为全市场官方风格归因。

方法参照：[MSCI风格与行业风险模型](https://www.msci.com/data-and-analytics/factor-investing/equity-factor-models)、[MSCI收益归因说明](https://www.msci.com/data-and-analytics/portfolio-management/performance-attribution)。本研究所有系数和贡献金额均来自本地自建代理，未使用这些页面的官方数值。

## 文件与复现

- research_etf_return_sources.py：股票波动代理、净值／风格面板、回归、逐日链接与实际行业损益。
- research_etf_return_sources_ablation.py：原A、原始动量、始终低波及沪深300持有的目标组合。
- summarize_etf_return_sources.py：对照风险指标、A增量回归及本报告。
- factor_regressions.csv、ex_ante_style_summary.csv：事后与事前风格暴露。
- linked_return_contributions.csv、daily_linked_contributions.parquet：链接到实际资产规模的模型贡献。
- actual_etf_pnl.parquet、actual_sector_pnl.csv：逐日对账后的实际ETF／行业损益。
- A_incremental_style_regressions.csv、A_incremental_checks.csv：A相对原始动量的增量。
- ablation/accounts_continuous_10000、ablation/accounts_annual_10000：对照账户净值、交易及全套指标。
'''
 (OUT/'收益来源研究.md').write_text(report,encoding='utf-8')
 print('ABLATION\n',risk[['rule','net_return','cagr','sharpe','alpha','beta']].round(4).to_string(index=False))
 print('BRANCH\n',branch.to_string())
 print('A CHECKS\n',checks.round(5).to_string(index=False))
 print('STATE\n',state_view.round(4).to_string())
 print('Report',OUT/'收益来源研究.md')


if __name__=='__main__':main()
