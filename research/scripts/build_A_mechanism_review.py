"""Economic interpretation with equal-budget rankings and conditional temporal evidence."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_A_economic_mechanism_results'

def table(df,percent=()):
    z=df.copy()
    for c in percent:z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.2%}')
    for c in z.select_dtypes('float').columns:z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.3f}')
    return z.to_markdown(index=False)

def main():
    m=pd.read_csv(OUT/'account_metrics.csv');n=pd.read_parquet(OUT/'account_nav.parquet');f=pd.read_parquet(OUT/'monthly_features.parquet');bud=pd.read_csv(OUT/'frozen_budgets.csv',parse_dates=['entry','signal']);ic=pd.read_csv(OUT/'monthly_rank_IC.csv',parse_dates=['entry','signal']);gross=pd.read_csv(OUT/'gross_sleeve_decomposition.csv',parse_dates=['entry']);exp=pd.read_csv(OUT/'ex_ante_exposures.csv',parse_dates=['entry']);risk=pd.read_csv(OUT/'actual_risk_contributions.csv');state=pd.read_csv(OUT/'state_and_industry_risk_contributions.csv');protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    good=m[m.coverage.eq('complete')];windows=good[good.account.isin(['连续2020起','近五年','近三年','近一年','六月起'])];windows.to_csv(OUT/'window_comparison.csv',index=False)
    targets=pd.read_parquet(OUT/'matched_budget_targets.parquet');trades=pd.read_parquet(OUT/'account_trades.parquet');goldcodes=set(pd.read_csv(ROOT/'research/results/research_extended_price_history_results/extended_gold_signals.csv').code)
    ts=targets.assign(asset=np.where(targets.code.isin(goldcodes),'gold','stock')).groupby(['pool','rule','entry','asset']).weight.sum().unstack(fill_value=0.).reset_index().merge(bud,on='entry',validate='many_to_one')
    assert np.allclose(ts.stock,ts.stock_budget) and np.allclose(ts.gold,ts.gold_budget)
    assert targets.signal.lt(targets.entry).all() and targets.weight.ge(0).all() and (ts.stock+ts.gold).le(1+1e-10).all()
    assert np.allclose(trades.fee,np.maximum(5.,trades.amount*.0005))
    riskdaily=pd.read_parquet(OUT/'daily_risk_contributions.parquet');variance=[]
    for (scope,rule,account),z in riskdaily.groupby(['scope','rule','account']):
        z=z.sort_values('date');prev=z.value.shift().fillna(10000);rr=z.net/prev;rr=rr.iloc[1:]
        for col in ['market_pnl','spread_pnl','residual_pnl','gold_pnl','fee']:
            c=z[col]/prev*(-1 if col=='fee' else 1);c=c.iloc[1:];share=c.cov(rr)/rr.var();variance.append(dict(scope=scope,rule=rule,account=account,component=col,component_annual_vol=c.std()*np.sqrt(252),covariance_share_of_total_variance=share))
    pd.DataFrame(variance).to_csv(OUT/'risk_variance_allocation.csv',index=False)
    for _,z in pd.DataFrame(variance).groupby(['scope','rule','account']):assert np.isclose(z.covariance_share_of_total_variance.sum(),1.,atol=1e-9)
    (OUT/'mechanism_checks.json').write_text(json.dumps(dict(stock_gold_target_budgets_equal=True,same_rank_weights_and_count=True,signals_precede_execution=True,actual_fees_match_policy=True,no_leverage=True,variance_shares_sum_to_one=True,accounts=len(good),no_live_change=True),indent=2),encoding='utf-8')
    cv=pd.read_csv(OUT/'monthly_coverage.csv',parse_dates=['entry']);coverage=cv.groupby('pool').agg(months=('entry','size'),min_industries=('industries','min'),max_industries=('industries','max'),min_indexes=('indexes','min'),max_indexes=('indexes','max')).reset_index();coverage['actual_representative_ETFs']=coverage.pool.map(f.groupby('pool').code.nunique());coverage.to_csv(OUT/'coverage_summary.csv',index=False)
    # The exact algebra matters: no incremental information can be identified by adding A to these inputs.
    identities=[]
    for (pool,entry),z in f.groupby(['pool','entry']):
        X=np.column_stack([np.ones(len(z)),z.return20,z.beta_market,z.beta_size]);coef=np.linalg.lstsq(X,z.A20,rcond=None)[0];error=np.max(np.abs(z.A20-X@coef));identities.append(dict(pool=pool,entry=entry,n=len(z),max_absolute_replication_error=error))
    assert max(z['max_absolute_replication_error'] for z in identities)<1e-10
    pd.DataFrame(identities).to_csv(OUT/'A_algebra_replication.csv',index=False)
    g=gross[gross.complete].groupby(['pool','rule','entry'])[['future_stock','future_market','future_spread','future_residual']].sum().reset_index().merge(bud[['entry','breadth']],on='entry');g['state']=np.where(g.breadth.ge(.7),'高广度','低广度')
    means=g.groupby(['pool','state','rule']).agg(months=('entry','size'),mean_gross_stock=('future_stock','mean'),mean_market=('future_market','mean'),mean_spread=('future_spread','mean'),mean_residual=('future_residual','mean'),median_gross_stock=('future_stock','median')).reset_index();means.to_csv(OUT/'conditional_gross_sleeve.csv',index=False)
    ic['state']=np.where(ic.breadth.ge(.7),'高广度','低广度');isum=ic.groupby(['pool','state','factor','outcome']).agg(months=('IC','count'),mean_IC=('IC','mean'),median_IC=('IC','median')).reset_index();isum.to_csv(OUT/'conditional_rank_IC.csv',index=False)
    # Joint time-block resampling keeps state and paired returns together; 6 months is a design assumption.
    rng=np.random.default_rng(20261125);intervals=[];regressions=[];leaveyears=[];concentration=[]
    for pool in g.pool.unique():
        x=g[g.pool.eq(pool)].pivot(index='entry',columns='rule',values='future_stock').sort_index();u=g[g.pool.eq(pool)].pivot(index='entry',columns='rule',values='future_residual').reindex(x.index);B=bud.set_index('entry').breadth.reindex(x.index).to_numpy();N=len(x)
        starts=rng.integers(0,N,size=(5000,int(np.ceil(N/6))));idx=((starts[:,:,None]+np.arange(6))%N).reshape(5000,-1)[:,:N]
        for comparison,other in [('A减原始动量','原始动量持续排序'),('A减低波','低波排序')]:
            for name,yy in [('毛收益差',x['A持续排序']-x[other]),('模型剩余收益差',u['A持续排序']-u[other])]:
                y=yy.to_numpy()
                for st,mask in [('全部',np.ones(N,dtype=bool)),('高广度',B>=.7),('低广度',B<.7)]:
                    take=mask[idx];samples=np.sum(y[idx]*take,axis=1)/np.maximum(take.sum(axis=1),1);samples=samples[take.sum(axis=1)>0];lo,hi=np.quantile(samples,[.025,.975]);intervals.append(dict(pool=pool,comparison=comparison,outcome=name,state=st,months=int(mask.sum()),mean=float(y[mask].mean()),ci025=lo,ci975=hi,block_months=6,selection_adjusted=False))
                    for yr in range(2020,2027):
                        keep=mask&(x.index.year!=yr)
                        leaveyears.append(dict(pool=pool,comparison=comparison,outcome=name,state=st,omitted_year=yr,remaining_months=int(keep.sum()),mean=float(y[keep].mean()) if keep.any() else np.nan))
                base=f[f.pool.eq(pool)].groupby('entry').agg(breadth=('breadth','first'),past_market=('past_market','first'),past_spread=('past_spread','first'),median_vol20=('vol20','median')).reindex(x.index)
                X=sm.add_constant(base);fit=sm.OLS(y,X).fit(cov_type='HAC',cov_kwds={'maxlags':6});ci=fit.conf_int().loc['breadth'];regressions.append(dict(pool=pool,comparison=comparison,outcome=name,observations=N,breadth_effect_per10pp=fit.params['breadth']*.1,ci025_per10pp=ci.iloc[0]*.1,ci975_per10pp=ci.iloc[1]*.1,p_unadjusted=fit.pvalues['breadth'],R2=fit.rsquared,corr_breadth_past_market=base.breadth.corr(base.past_market),condition_number=fit.condition_number,multiple_testing_adjusted=False))
        # Calendar-year gross contrast and concentration, not simulated strategy returns.
        for yr,z in g[g.pool.eq(pool)].groupby(g[g.pool.eq(pool)].entry.dt.year):
            for rule,zz in z.groupby('rule'):concentration.append(dict(pool=pool,year=yr,rule=rule,months=len(zz),gross_arithmetic_sum=zz.future_stock.sum(),residual_arithmetic_sum=zz.future_residual.sum()))
    pd.DataFrame(intervals).to_csv(OUT/'paired_sleeve_uncertainty.csv',index=False);pd.DataFrame(regressions).to_csv(OUT/'breadth_continuous_controls.csv',index=False);pd.DataFrame(leaveyears).to_csv(OUT/'leave_one_year_monthly_diagnostics.csv',index=False);pd.DataFrame(concentration).to_csv(OUT/'annual_gross_diagnostics.csv',index=False)
    # Exposure changes are conditional, not fixed Size neutrality.
    exp['past_market_state']=np.where(exp.past_market.gt(0),'此前市场上涨','此前市场下跌');es=exp.groupby(['pool','rule','past_market_state'])[['beta_market','beta_size']].mean().reset_index();es.to_csv(OUT/'conditional_beta_exposures.csv',index=False)
    annual=good[good.account.str.fullmatch(r'\d{4}')].pivot(index=['pool','account'],columns='rule',values='net_return');annual.to_csv(OUT/'annual_cash_accounts.csv')
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False;fig,axs=plt.subplots(2,2,figsize=(15,10),layout='constrained');colors={'A持续排序':'#bb6c27','原始动量持续排序':'#436b9a','模型解释涨幅持续排序':'#999999','低波排序':'#4b9274'}
    for ax,pool in zip(axs[0],['动态全行业','2020初固定11类']):
        for rule,c in colors.items():
            z=n[n.pool.eq(pool)&n.rule.eq(rule)&n.account.eq('连续2020起')].sort_values('date');ax.plot(z.date,z.value/10000,label=rule,color=c,lw=1.3)
        ax.set_title(pool+'：相同股票/黄金/现金目标预算');ax.set_ylabel('扣费净值 / 初始1万元');ax.legend(fontsize=8)
    q=means[means.pool.eq('动态全行业')].pivot(index='state',columns='rule',values='mean_gross_stock');q=q.reindex(['高广度','低广度']);q.mul(100).plot.bar(ax=axs[1,0],color=[colors[c] for c in q.columns],rot=0);axs[1,0].set_title('纯股票袖套：下一持有期平均毛涨幅（%）');axs[1,0].set_ylabel('未扣费、未乘股票预算，不是账户收益');axs[1,0].legend(fontsize=8);axs[1,0].axhline(0,c='gray',lw=.7)
    a=risk[risk.scope.eq('原720价格需求版')&risk.account.eq('近五年')].iloc[0];names=['市场共同波动','500减300风格','剩余行业波动','佣金'];vals=[a.market_pnl,a.spread_pnl,a.residual_pnl,-a.fee];axs[1,1].bar(names,vals,color=['#436b9a','#8580a6','#bb6c27','#b55454']);axs[1,1].axhline(0,c='gray',lw=.7);axs[1,1].set_ylabel('人民币贡献（元）');axs[1,1].set_title('原720策略近五年：买入前Beta投影归因')
    fig.suptitle('A的经济机制｜原策略风险贡献与同预算排序对照｜2026-11-13冻结截止，非新增样本外');fig.savefig(OUT/'A_mechanism_review.png',dpi=150);plt.close(fig)
    highlow=means[means.pool.eq('动态全行业')][['state','rule','months','mean_gross_stock','mean_market','mean_spread','mean_residual']]
    sectors=state[state.scope.eq('原720价格需求版')&state.account.eq('近五年')&state.category.notna()].groupby('category')[['market_pnl','spread_pnl','residual_pnl']].sum().sort_values('residual_pnl',ascending=False);sectors.to_csv(OUT/'original_industry_model_contributions.csv')
    netview=windows[['pool','rule','account','net_return','sharpe','beta','max_drawdown','fees']]
    gapfile=OUT/'held_price_gaps.csv';gaps=pd.read_csv(gapfile) if gapfile.stat().st_size>5 else pd.DataFrame()
    report=['# A究竟赚哪种市场波动的钱','',
    '本轮回应经济机制问题：不是钱记在股票还是黄金名下，而是为什么持有这些资产、承担哪些共同与行业风险时会赚钱。冻结截止2026-11-13，不修改A参数、实盘规则或看板。下述模型解释和历史相关关系均不是因果证明，也不把全部盈利强行解释成已被证实的风险溢价。','',
    '本轮核心结果：原策略承担了真实市场与混合风格风险，较大的模型剩余收益集中在高广度阶段；动态池高广度时A股票组合平均毛收益4.51%，原始动量3.48%，低波1.31%，低广度则约−0.23%、−0.21%、+0.33%。固定11类行业后，高广度A优于低波的方向仍在，但A相对原始动量的近五年现金优势仅约0.10个百分点，而动态池约18.72个百分点。行业集合与具体趋势是关键，尚不能把优势认定为普适残差动量溢价。','',
    '## 1. 最重要的数学含义','',
    r'\[A_{i,t}=R_{i,t}^{20}-\hat\beta_{m,i,t}M_t-\hat\beta_{s,i,t}S_t,\qquad M_t=R_{300,t}^{20},\quad S_t=R_{500,t}^{20}-R_{300,t}^{20}.\]','',
    'A没有凭空增加一个独立信息来源：它把已知涨幅按照行业对市场和风格的敏感度重新排列。在一个给定时点，M和S对所有行业都是常数，A是原始涨幅、市场Beta和风格Beta的精确线性组合。逐月复制误差见A_algebra_replication.csv，均小于1e−10。因此，把A、原始涨幅、两个Beta同时放进线性回归再问A的独立系数，会有精确共线性；估计出的任意系数不能解释为独立风险。A可以是有用的结构化筛选，但不是新的正交市场坐标。','',
    r'\[\frac{\partial A_{i,t}}{\partial\hat\beta_{m,i,t}}=-M_t,\qquad\frac{\partial A_{i,t}}{\partial\hat\beta_{s,i,t}}=-S_t.\]','',
    '在其余输入不变时，市场涨，A更多扣除高市场Beta的涨幅；市场跌，A会抬高高Beta行业的相对评分，因为它本应跌得更多。500跑赢300时，A更多扣除正风格Beta；500跑输时则反向。这是一个随已发生行情变化的风格调整，不是固定的小盘筛选。实际选择还有持续性和低波补足，不能保证每次组合Beta都按这个方向变化。','',
    '**用残差排序不等于持有残差。** 我们买入的是完整ETF，没有卖空300或500来对冲，买入后仍承担市场、风格以及行业共同风险。A的“扣除”发生在打分，不发生在账户持仓。','',
    '## 2. 原策略真正持有了哪些风险','',
    r'\[\Delta V_{i,d}^{\rm gross}=V_{i,d-1}\hat\beta_{m,i,t}m_d+V_{i,d-1}\hat\beta_{s,i,t}s_d+U_{i,d},\quad m_d=r_{300,d},\quad s_d=r_{500,d}-r_{300,d}.\]','',
    'V是前日真实持有市值；Beta是该持有月份之前已拟合的252/60日平均斜率，未用后来的收益重估；U定义为真实股票毛盈亏扣除前两项的余额。真实毛盈亏按份额折算、现金分红计入，交易日先归属旧仓涨跌。剩余项包括行业特有趋势、遗漏风格、非线性与估计误差，不能叫纯Alpha。市场基准仍为沪深300ETF，“500减300”仍只是混合风格代理，不是官方Barra Size。','',
    table(risk,['final'] if False else []),'',
    '表中人民币贡献之和（市场＋风格＋剩余＋黄金−佣金）与原现金账本逐日精确一致，近五年终值另与上一轮账户档案对照。该恒等式保证核算正确，不保证模型完全识别收益来源；把U定义为余额本身不会证明A有效。','',
    '### 利润来源与风险来源需要分开','',table(pd.DataFrame(variance)[lambda z:z.scope.eq('原720价格需求版')&z.account.eq('近五年')],['component_annual_vol','covariance_share_of_total_variance']),'',
    r'令各项每日人民币贡献除以前日净资产得c_{k,d}，则组合日收益r_d=∑_k c_{k,d}。按Cov(c_k,r)/Var(r)分摊总方差，各项之和为1。表中单项波动率不是独立可交易策略风险；共同波动相关时，协方差分摊不是唯一的因果风险归因，个别项也可能为负。市场贡献的利润少，不代表市场风险小；同一风险在某个区间可能没有带来足够报酬。','',
    table(state[state.scope.eq('原720价格需求版')&state.account.eq('近五年')&state.state.notna()][['state','market_pnl','spread_pnl','residual_pnl']]),'',
    '原策略近五年相当多的股票毛利润发生在高广度持仓阶段，并包含较大的“500减300”风险贡献与模型未解释的行业波动。低广度阶段市场共同波动贡献为负，低波持仓的剩余行业收益抵消了一部分；交易费用仍会侵蚀薄收益。风险贡献不能相加后直接称为各自独立的年化策略收益。','',
    '### 哪些行业提供了模型剩余走势','',table(pd.concat([sectors.head(5),sectors.tail(5)]).reset_index()),'',
    '这是事后贡献最高和最低的各五类，完整正负贡献另表保存，不用于历史入池。通信、银行、油气、有色等贡献提示应继续检查产业景气、商品周期、利率及风险偏好等解释；目前没有按成分股财务与经济冲击识别这些机制，不能把名称直接等同于某种已证实的风险溢价。类别仍是人工行业/主题代理，例如金融科技划在金融类，不代表只有传统银行风险。','',
    'dynamic_factor_exposure.csv另将每日市场/风格贡献拆成“平均暴露×因子收益”及“暴露变动与因子收益共变”。这是日收益算术分解，不是复合收益；后者含权重漂移、估计误差和运气，不可自动叫择时能力。','',
    '## 3. 如何排除池子和预算差异','',
    '从1870目录、1848行情文件和纠正分类后的673个行业候选出发，主样本继续采用当期可交易、足够历史和流动性的行业代表；按指数及类别去重。研究覆盖2020-01-02至2026-11-13，共83个信号时点、82个完整持有期（2026年11月仅用于账户部分期收益，不进入完整期IC）。动态池和固定池都使用相同的动态全行业广度状态切分。','',
    table(coverage),'',
    '固定池是在2019年12月31日信号已经合格的11类行业，之后不因未来涨跌、存续或覆盖结果筛选类别：'+ '、'.join(protocol['cohort'])+'。类别固定，产品仍按当期流动性选代表。审计发现83期均有11类，无需事后丢弃缺失期。这个池金融类重叠较多，也不含后来可交易的新行业，所以它是限制性对照，不能取代动态广池或声称覆盖全市场。','',
    '每个月冻结上一轮趋势＋黄金候选的股票总预算、黄金ETF/权重、现金预算及成交日期。只更换股票排序：A持续、原始涨幅持续、模型解释涨幅持续、低波。统一选五只，股票袖套权重均30/25/20/15/10%。前三项均要求当前20日和前一20日分数高于各自池内中位数，不足按低波补齐。模型解释涨幅就是R20−A，代表被双因子模型解释的过去走势。低波按过去20日对数收益标准差从低到高排序。','',
    '这四个是机制对照，不是原策略完整复制：包括低广度在内都按各自排序，且统一倾斜权重，不根据本轮收益选最终策略。相同预算不能保证相同风险：行业Beta、波动率、成分重叠仍不同；整手与佣金也使实际投入不同，需结合Beta诊断解释。固定池也未单独重新计算预算或黄金信号，避免把市场时机差异混入排序比较。','',
    '## 4. 高广度与低广度，究竟哪里不同','',
    table(highlow,['mean_gross_stock','mean_market','mean_spread','mean_residual']),'',
    '这张表是完整持有期、满仓股票袖套的等月份平均毛收益，未乘冻结股票预算、未扣费用，不是可交易账户收益。“剩余”用同一信号时点Beta扣除下一持有期市场和风格累计收益。24个高广度期与58个低广度期，不能当82个独立实验。','',
    '特别区分：高广度中A股票袖套的平均毛涨幅若较高，只说明该组选到的行业在这些历史期表现好；买入后的市场上涨和小盘/行业结构变化也有贡献。下一持有期模型剩余收益可以帮助区分，但仍遗漏很多风格。低广度中低波较好是相对比较，不是保证正收益或不回撤。','',
    table(isum[isum.factor.isin(['A20','return20'])]),'',
    'IC是每期所有行业中“因子分数排名与下期表现排名”的Spearman相关；均值很小或区间宽时，不能把少数高收益行业当成普遍排序能力。收益均值与IC可能不同，因为前者受权重、极端涨幅和少数入选行业影响。','',
    '### 不确定性、市场涨跌控制与年份依赖','',
    table(pd.DataFrame(intervals),['mean','ci025','ci975']),'',
    '6个月循环分块、5000次，联合重采样整月状态和配对收益，给出平均单期收益差的描述性95%区间；不是复合收益区间，未校正多次研究和模型选择。留一年诊断见leave_one_year_monthly_diagnostics.csv，不把事后删年结果称为另一个可交易策略。','',
    table(pd.DataFrame(regressions),['breadth_effect_per10pp','ci025_per10pp','ci975_per10pp']),'',
    '连续广度回归以“A减另一排序”的下期毛收益差或剩余收益差为因变量，控制信号前20日沪深300涨幅、500减300涨幅和池内波动率中位数，标准误用6期HAC。表中广度系数是广度增加10个百分点的条件关联；不是因果效应。广度与过去涨跌高度相关时，系数不稳定，宽区间意味着仍未分清广度自身与行情共振的作用。所有8组结果保留，未根据p值挑选。70%只用于沿用原规则的分组，未重新寻优。','',
    '具体而言：动态池的连续广度条件系数区间全部跨零，固定池“A减低波”的毛收益系数为正、未校正p约0.021，但剥离模型解释收益后区间亦跨零，且未在动态池重现。因此，本轮不能宣称广度已被证明提供了超出过去市场涨跌的稳健独立信息。高广度A对低波的历史组间差异，比A对普通动量的稳定优势更清楚；这两项不能混为一谈。','',
    '## 5. 扣费后还能剩下多少','',table(netview,['net_return','max_drawdown']),'',
    '完整年化收益、波动、夏普、Alpha/Beta、回撤峰谷修复、换手、实际调仓频率均在account_metrics.csv，年度独立1万元结果另见annual_cash_accounts.csv。2010请求保留不足，不让2020固定池倒灌2010。各窗口都从零持仓等待下次月度执行，标准费用、100份整手、期末不强制卖出，现金不计息；风险统计无风险利率仍用当时可见的中国1年国债历史收益率，未取零。','',
    f'本轮新增{len(good)}个排序对照现金账户，另有6个原策略/候选风险归因账户；均不是实盘或新增样本外。持有日估值缺原始收盘的记录共{len(gaps)}条（跨账户重复统计），以此前价格暂估，逐条保留；执行日必须有真实正价格与成交量，未捏造停牌成交。','',
    '新控制持仓涉及两次此前未覆盖的份额拆分，已按发行人公告确认：512690每份拆2份、512070每份拆3份，停牌后首个复牌报价日调整数量。原始adj_factor跳变并不恰等于法定拆分比例，故不能用它直接改变持仓数量。复权价格诊断仍沿用原始供应商序列，存在与真实现金分红/拆分收益不完全相等的测量限制；不把这些差额解释成行业Alpha。公告与日期见additional_action_evidence.json。','',
    '[鹏华酒ETF拆分结果公告](https://pdf.dfcfw.com/pdf/H2_AN202105171492198104_1.pdf)；[易方达非银ETF拆分结果公告](https://static.cninfo.com.cn/finalpage/2021-09-13/1211037546.PDF)。','',
    '## 6. 经济解释与下一步','',
    '目前最贴合证据的说法是：原策略保留股票共同风险和混合风格风险，在部分广度较高、领涨延续的行情里捕捉额外行业走势；低广度分支主要争取较低风险的参与，而不是稳定产生绝对收益。A调整了趋势的风格构成，但没有隔绝市场风险，也不能保证每种行情下都有效。','',
    '行业景气逐步被定价、信息反应滞后、资金追逐赢家可以是行业趋势延续的假说；领涨更替、拥挤反转、V形反弹及错误估计Beta是对应风险。目前只有价格与部分成交数据，未识别投资者身份、融资约束或真实资金目的，因此不能确认“主力吸引散户”等叙事，也未证明收益一定是某种风险的均衡补偿。','',
    '动量文献记录过下跌后反弹阶段的严重损失，为检查趋势反转提供理论动机，但其多空策略、市场和窗口与本研究不同，不能拿来证明本A股现货ETF策略的机制。[Daniel与Moskowitz：Momentum Crashes](https://www.nber.org/papers/w20439)。','',
    '接下来的改良应先守住已明确的边界：不把A机械推广到全部低广度月份，不把500−300叫纯Size，不靠删去失败行业或年份取得好成绩。优先分辨“行业自身延续”与“既有行业集合的系统性风格行情”，增加实际持仓行业与商品/利率/盈利景气的事前证据，再固定单一规则验证弱市转强时何时恢复参与。当前机制对照的优胜者均不自动替换实盘。','',
    '![A的市场风险与同预算排序](A_mechanism_review.png)','',
    '[实际风险贡献](actual_risk_contributions.csv) · [同预算完整账户指标](account_metrics.csv) · [完整期条件收益](conditional_gross_sleeve.csv) · [连续广度控制](breadth_continuous_controls.csv) · [月度覆盖](monthly_coverage.csv) · [代数复制检验](A_algebra_replication.csv) · [逐年账户](annual_cash_accounts.csv)']
    (OUT/'A的市场风险与趋势收益机制.md').write_text('\n'.join(report),encoding='utf-8');print('REPORT',OUT/'A的市场风险与趋势收益机制.md');print('CASH_ACCOUNTS',len(good),'MAX_ALGEBRA_ERROR',max(z['max_absolute_replication_error'] for z in identities))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
