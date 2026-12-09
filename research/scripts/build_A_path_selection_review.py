"""Report A signal construction and concentration without inventing new strategy performance."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_A_path_selection_results';SOURCE=ROOT/'research/results/research_A_economic_mechanism_results'
COMP=['intercept20','recent_surprise20','compounding20'];LABEL={'intercept20':'回归截距×20','recent_surprise20':'最近20日回归误差之和','compounding20':'复利差异项'}

def table(x,percent=()):
    z=x.copy()
    for c in percent:z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.2%}')
    for c in z.select_dtypes('float').columns:z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.3f}')
    return z.to_markdown(index=False)

def main():
    f=pd.read_parquet(OUT/'features_with_components.parquet');sel=pd.read_parquet(OUT/'selected_signal_components.parquet');diff=pd.read_csv(OUT/'A_minus_raw_sector_decisions.csv',parse_dates=['entry']);paths=pd.read_parquet(OUT/'forward_paths.parquet');corr=pd.read_csv(OUT/'A_component_rank_correlations.csv');ic=pd.read_csv(OUT/'component_forward_IC.csv',parse_dates=['entry']);rest=pd.read_csv(OUT/'previous_window_restatement.csv');overlap=pd.read_csv(OUT/'ranking_overlap.csv');gaps=pd.read_csv(OUT/'path_quote_gaps.csv')
    shares=[]
    for (pool,entry),z in f.groupby(['pool','entry']):
        assert np.allclose(z.A20,z[COMP].sum(axis=1),atol=1e-10)
        for c in COMP:shares.append(dict(pool=pool,entry=entry,state=z.state.iloc[0],component=c,covariance_share=z[c].cov(z.A20)/z.A20.var()))
    sh=pd.DataFrame(shares);assert np.allclose(sh.groupby(['pool','entry']).covariance_share.sum(),1.)
    sh.to_csv(OUT/'monthly_signal_variance_shares.csv',index=False);sv=sh.groupby(['pool','component']).covariance_share.mean().reset_index();sv['component']=sv.component.map(LABEL);sv.to_csv(OUT/'signal_component_summary.csv',index=False)
    # Mean IC and paired incremental IC uncertainty; no selected trading rule is fitted.
    isum=ic.groupby(['pool','state','factor','outcome']).agg(months=('IC','count'),mean_IC=('IC','mean')).reset_index();isum.to_csv(OUT/'component_IC_summary.csv',index=False);rng=np.random.default_rng(20261125);interval=[]
    for pool in ic.pool.unique():
        for outcome in ['forward_return','forward_residual']:
            z=ic[ic.pool.eq(pool)&ic.outcome.eq(outcome)];w=z.pivot(index='entry',columns='factor',values='IC').sort_index();states=z.groupby('entry').state.first().reindex(w.index).to_numpy();N=len(w);starts=rng.integers(0,N,size=(5000,int(np.ceil(N/6))));ix=((starts[:,:,None]+np.arange(6))%N).reshape(5000,-1)[:,:N]
            for c in ['intercept20','recent_surprise20']:
                y=(w[c]-w.A20).to_numpy()
                for state,mask in [('全部',np.ones(N,dtype=bool)),('高广度',states=='高广度'),('低广度',states=='低广度')]:
                    take=mask[ix];den=take.sum(axis=1);boot=np.sum(y[ix]*take,axis=1)[den>0]/den[den>0];lo,hi=np.quantile(boot,[.025,.975]);interval.append(dict(pool=pool,outcome=outcome,comparison=c+' minus A',state=state,months=int(mask.sum()),mean_IC_difference=float(y[mask].mean()),ci025=lo,ci975=hi,selection_adjusted=False))
    pd.DataFrame(interval).to_csv(OUT/'component_incremental_IC_uncertainty.csv',index=False)
    restsummary=rest.assign(changed_month=rest.changed_flags.gt(0)).groupby('pool').agg(months=('entry','size'),changed_months=('changed_month','sum'),changed_flags=('changed_flags','sum'),industry_observations=('n','sum'),median_abs_restatement=('restatement_median_abs','median')).reset_index();restsummary['fraction_changed']=restsummary.changed_flags/restsummary.industry_observations;restsummary.to_csv(OUT/'restatement_summary.csv',index=False)
    monthly=diff.groupby(['pool','state','entry'])[['gross_difference','residual_difference','market_difference','spread_difference','budgeted_gross_difference']].sum().reset_index();assert np.allclose(monthly.gross_difference,monthly.residual_difference+monthly.market_difference+monthly.spread_difference,atol=1e-10);monthly.to_csv(OUT/'monthly_ranking_advantage.csv',index=False)
    sectors=diff.groupby(['pool','state','category'])[['gross_difference','residual_difference','budgeted_gross_difference']].sum().reset_index();sectors.to_csv(OUT/'industry_ranking_advantage.csv',index=False);kind=diff.groupby(['pool','state','kind'])[['gross_difference','residual_difference']].sum().reset_index();kind.to_csv(OUT/'selection_vs_weighting_advantage.csv',index=False)
    concentration=[]
    for (pool,state),z in monthly.groupby(['pool','state']):
        zz=z.sort_values('gross_difference',ascending=False);concentration.append(dict(pool=pool,state=state,months=len(z),winning_months=int(z.gross_difference.gt(1e-12).sum()),gross_difference_arithmetic_sum=z.gross_difference.sum(),top3_positive_sum=zz.gross_difference.clip(lower=0).head(3).sum(),remaining_sum=z.gross_difference.sum()-zz.gross_difference.clip(lower=0).head(3).sum(),remaining_mean=(z.gross_difference.sum()-zz.gross_difference.clip(lower=0).head(3).sum())/(len(z)-3),residual_arithmetic_sum=z.residual_difference.sum()))
    pd.DataFrame(concentration).to_csv(OUT/'winning_period_concentration.csv',index=False)
    # Use exactly the same clean paired months for all future-path comparisons.
    pr=[];paired=[]
    for (pool,entry),z in paths[~paths.path_has_missing_quote].groupby(['pool','entry']):
        for rule,g in z.groupby('rule'):
            g=g.sort_values('held_sessions');end=g.cumulative_residual.iloc[-1];day5=float(g.loc[g.held_sessions.eq(5),'cumulative_residual'].iloc[0]);delta=g.cumulative_residual.diff().dropna();pr.append(dict(pool=pool,entry=entry,state=g.state.iloc[0],rule=rule,total_residual=end,first5=day5,after5=end-day5,without_best3_residual_days=end-delta.clip(lower=0).nlargest(3).sum()))
        w=z.pivot(index='held_sessions',columns='rule',values='cumulative_residual').sort_index();d=w['A持续排序']-w['原始动量持续排序'];inc=d.diff().dropna();paired.append(dict(pool=pool,entry=entry,state=z.state.iloc[0],residual_difference=d.iloc[-1],without_best_advantage_day=d.iloc[-1]-max(inc.max(),0),without_best3_advantage_days=d.iloc[-1]-inc.clip(lower=0).nlargest(3).sum(),fraction_positive_advantage_days=(inc>0).mean()))
    pd.DataFrame(pr).to_csv(OUT/'future_path_periods.csv',index=False);pd.DataFrame(paired).to_csv(OUT/'future_difference_day_concentration.csv',index=False);ps=pd.DataFrame(pr).groupby(['pool','state','rule']).agg(months=('entry','size'),mean_residual=('total_residual','mean'),first5=('first5','mean'),after5=('after5','mean'),without_best3=('without_best3_residual_days','mean')).reset_index();ps.to_csv(OUT/'future_path_summary.csv',index=False)
    signal=sel.groupby(['pool','state','rule'])[['positive_day_fraction','path_efficiency','largest_positive_day_share','top3_positive_day_share']].mean().reset_index();signal.to_csv(OUT/'selected_path_summary.csv',index=False)
    coverage=f.groupby('pool').agg(industry_observations=('code','size'),ETF=('code','nunique'),signals=('entry','nunique'),first_signal=('signal','min'),last_signal=('signal','max')).reset_index();num=f.groupby(['pool','entry']).category.nunique();coverage['min_industries']=coverage.pool.map(num.groupby('pool').min());coverage['max_industries']=coverage.pool.map(num.groupby('pool').max());coverage.to_csv(OUT/'coverage_summary.csv',index=False)
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False;fig,axs=plt.subplots(2,2,figsize=(15,10),layout='constrained')
    sv[sv.pool.eq('动态全行业')].set_index('component').covariance_share.mul(100).plot.bar(ax=axs[0,0],rot=10,color=['#537b9d','#ac7a34','#7e9a73']);axs[0,0].set_title('A信号横截面变化的协方差分摊：逐月等权');axs[0,0].set_ylabel('不是收益归因（%）')
    a=isum[isum.pool.eq('动态全行业')&isum.outcome.eq('forward_residual')&isum.factor.isin(['A20','intercept20','recent_surprise20'])].pivot(index='state',columns='factor',values='mean_IC').reindex(['高广度','低广度']);a.columns=['A','截距部分','近期偏离部分'];a.plot.bar(ax=axs[0,1],rot=0,color=['#ac7a34','#537b9d','#7e9a73']);axs[0,1].axhline(0,c='gray',lw=.7);axs[0,1].set_title('与下一完整期剩余收益的平均排名相关');axs[0,1].set_ylabel('描述性IC，不是净收益或显著性证明');axs[0,1].legend(fontsize=8)
    z=monthly[monthly.pool.eq('动态全行业')&monthly.state.eq('高广度')].sort_values('entry');axs[1,0].bar(z.entry.dt.strftime('%Y-%m'),z.gross_difference*100,color=np.where(z.gross_difference.ge(0),'#ac7a34','#537b9d'));axs[1,0].tick_params(axis='x',rotation=90,labelsize=7);axs[1,0].axhline(0,c='gray',lw=.7);axs[1,0].set_title('24个高广度持有期：A减普通动量毛差额');axs[1,0].set_ylabel('股票袖套百分点，未扣费，非账户收益')
    z=ps[ps.pool.eq('动态全行业')&ps.state.eq('高广度')].set_index('rule');z[['first5','after5']].mul(100).rename(columns={'first5':'买入后前5日','after5':'第5日至下次调仓'}).plot.bar(stacked=True,ax=axs[1,1],rot=0,color=['#537b9d','#ac7a34']);axs[1,1].set_title('高广度的相对走势：并非只在买入后立即兑现');axs[1,1].set_ylabel('模型剩余涨幅（%，初始资金基准）');axs[1,1].legend(fontsize=8)
    fig.suptitle('A的构成、行业替换与路径｜2020—2026-11-13冻结样本｜纯机制诊断，不改实盘');fig.savefig(OUT/'A_path_selection.png',dpi=150);plt.close(fig)
    top=monthly[monthly.pool.eq('动态全行业')&monthly.state.eq('高广度')].sort_values('gross_difference',ascending=False).head(3);sect=sectors[sectors.pool.eq('动态全行业')&sectors.state.eq('高广度')].sort_values('gross_difference',ascending=False)
    report=['# A的内部构成与行业趋势如何贡献收益','',
    '本轮继续固定上一轮样本、A及普通动量排序，不增加交易规则或优化参数。核心结论：A的排序变化主要来自近期偏离模型的走势；这部分在历史诊断中未显示稳健的额外预测力。A相对普通动量的高广度优势，又明显集中在少数行业替换和月份。因此，“A主要衡量什么”与“A为什么有时能赚钱”必须分开。','',
    '## A不是单一的回归Alpha','',
    r'设r_{i,d}=P^*_{i,d}/P^*_{i,d-1}−1，m_d=r_{300,d}，s_d=r_{500,d}−r_{300,d}。用截至信号日t的252日和60日样本，各拟合r_i=a+β_m m+β_s s+ε，按原规则取两个斜率的平均；为拆解含义，同样令ā为两个截距的平均，ε̄_{i,d}=r_{i,d}−ā−β̄_m m_d−β̄_s s_d。P*为供应商复权收盘。','',
    r'\[A_{i,t}=20\bar a_{i,t}+\sum_{d=t-19}^{t}\bar\varepsilon_{i,d}+C_{i,t}.\]','',
    r'\[C_{i,t}=\left(R_i^{20}-\sum r_i\right)-\bar\beta_m\left(R_{300}^{20}-\sum m\right)-\bar\beta_s\left[(R_{500}^{20}-R_{300}^{20})-\sum s\right].\]','',
    '这里的求和都覆盖相同20个交易日。第一部分是拟合窗口截距折算20日，不是策略Alpha；第二部分是最近20日相对这个拟合模型的误差之和，可以正也可以负，不等于独立随机噪声；第三部分是累计复利涨幅与日涨幅相加的差异。上述是精确代数恒等式，所有有效观察均核对，不是新收益因子已经有效的证明。截距与误差都在信号时可计算；模型包含最近20日数据，所以也不能把误差叫真正样本外预测误差。','',
    table(sv,['covariance_share']),'',
    '份额为每个月Cov(部分,A)/Var(A)，再对83个月等权平均，各月三项相加为1。这解释的是因子数值横截面变化，**不是约78%的投资利润来自近期误差**。这些部分相关，不能当成互相独立的金融坐标。A与日残差之和或路径效率的高相关，还部分来自共用分子，不能拿构造相关性冒充独立经济证据。','',
    '## 数值占比大，不代表预测信息多','',
    table(isum[isum.factor.isin(['A20','intercept20','recent_surprise20'])&isum.outcome.eq('forward_residual')]),'',
    '下一完整持有期剩余涨幅仍按信号时已知Beta扣除随后300和500减300的涨幅，非纯Alpha。截距部分在高广度的平均IC高于A；近期偏离部分主导A数值，却未显示同等强的平均IC。其优势是否可信要看配对区间，而不是选最高均值。','',
    table(pd.DataFrame(interval)[lambda z:z.outcome.eq('forward_residual')],['mean_IC_difference','ci025','ci975']),'',
    '固定11类池低广度中，截距部分相对A的IC改善约0.118，描述性配对区间不跨零，但截距自身平均IC仅约0.007，主要是相对A的负相关改善，不等于已经找到了可赚钱的正向因子。动态广池中该改善仅约0.025、区间跨零。高广度截距优于A的区间两池也都跨零，尚无理由按均值直接换因子。','',
    '区间来自6个月循环分块5000次，联合保留月份与广度状态，未校正多次探索与行业池选择；同一市场周期也不是独立样本。已估计Beta和误差会产生测量关系，不能从单次IC推导因果。这个结果只提出“较慢的拟合平均偏离是否比短期偏离更可靠”的待检验问题，不据此修改A、删去近期成分或配置新仓位。','',
    '## 两个窗口的持续性，有一部分来自重新解释过去','',
    r'原前窗评分为A^{old|t}=R_i^{old}−β̄_{m,t}M^{old}−β̄_{s,t}S^{old}。若冻结使用前窗结束时的Beta，则A^{old|t−20}=R_i^{old}−β̄_{m,t−20}M^{old}−β̄_{s,t−20}S^{old}。','',
    r'\[A^{old|t}-A^{old|t-20}=-(\bar\beta_{m,t}-\bar\beta_{m,t-20})M^{old}-(\bar\beta_{s,t}-\bar\beta_{s,t-20})S^{old}.\]','',
    table(restsummary,['median_abs_restatement','fraction_changed']),'',
    '动态池1920个行业时点中39个持续性资格变化，发生在29个信号月，影响不是完全为零，但也不是绝大多数资格。原规则的信息都在当时可见，因此这里没有发现未来函数或必须修复的错误。它表达的是“以当前风险结构看，过去两段是否强”，不完全等同于“过去两个独立时点都曾判强”。冻结旧Beta会改变策略，尚未作为新账户回测；本轮不宣称该修改能提高收益。','',
    '## A相对普通动量到底换对了什么','',
    r'同一期股票袖套的毛收益差为Δ_t=∑_i(w^A_{i,t}−w^R_{i,t})R_{i,t→next}。两边初始权重都合计1，因此相同常数收益项抵消，但不同Beta暴露仍然保留。进一步用信号Beta将Δ分成市场、500减300和剩余差额，逐项与上一轮毛收益对照精确复现。','',
    table(pd.DataFrame(concentration),['gross_difference_arithmetic_sum','top3_positive_sum','remaining_sum','remaining_mean','residual_arithmetic_sum']),'',
    '上表是跨期差额的**算术和**，不是可复利账户累计收益。动态池24个高广度期的毛差额合计24.81个百分点，其中最好的三期20.07个百分点，其余21期4.74个百分点；14期为正。不能由此断言收益虚假，但不能把24期平均优势当成均匀、随时可复制的回报。事后删除最佳期是脆弱性描述，不是可以执行的规则。','',
    table(top[['entry','gross_difference','residual_difference']],['gross_difference','residual_difference']),'',
    '2026年2月，A相对普通动量多配油气561360，单项毛差额约8.18个百分点，也少持随后下跌的传媒；2020年12月多配军工、避开部分银行和能源；2020年8月较大部分优势来自少持随后回落的半导体。这些是本地价格与固定权重重放，不推断战争、政策或主力动机。A的价值既可能来自多持继续上涨的行业，也可能来自少持原始涨幅高、随后回落的行业。','',
    table(pd.concat([sect.head(5),sect.tail(5)])[['category','gross_difference','residual_difference']],['gross_difference','residual_difference']),'',
    '行业表同样是事后差额算术和，负值不是该行业自身必然下跌。例如少持随后上涨的半导体，也会使A相对普通动量的差额为负。完整正负行业和所有月份都保存，不按未来贡献删选行业。selection_vs_weighting_advantage.csv另分A新增、A避开、共同持仓的权重变化；它们不是三个独立策略。','',
    '## 趋势并不是每天平滑上涨','',
    table(signal[signal.pool.eq('动态全行业')],['positive_day_fraction','largest_positive_day_share','top3_positive_day_share']),'',
    '上表等权统计五只已入选股票ETF的信号前20日路径，包含按原规则低波补足的产品。以日风险调整涨跌e_d=r_i−βm m−βs s定义正日比例；路径效率为∑e/∑|e|；最大/前三正日份额为其正e占全部正e之和。它们衡量的是风险调整后的相对涨跌，不是原始收盘上涨天数。高广度A入选者的正日比例只有约52%，前三个正日约占全部正偏离的58%，说明入选强势可以伴随频繁回吐；与普通动量差异亦不大。','',
    table(ps,['mean_residual','first5','after5','without_best3']),'',
    '未来路径用u(h)=R_i(entry→h)−βm M(entry→h)−βs S(entry→h)，再按初始股票袖套权重合计；第5日后的贡献定义为u(next)−u(5)，分母都用买入时资金，避免误加两段不同本金的百分比。动态池高广度A剩余毛涨幅平均约2.07%，其中前5日约0.45%、后段约1.63%，并非全在买入后马上兑现。','',
    '删掉事后最好的三个正剩余日，会使两种排序的平均剩余收益都变负。这提示收益对关键交易日有依赖，但任何有波动的股票策略都可能如此，不能单凭删好日子证明过拟合，也不能由此发明能提前避开坏日子的交易规则。future_difference_day_concentration.csv还在**同一对照月份的同一天**删除最佳相对贡献日，避免用两套不同日期伪造公平比较。','',
    '## 覆盖与检验边界','',table(coverage),'',
    '沿用1870目录、1848行情文件、673个可分类行业候选的历史资格审计；动态池实际71只行业代表、逐期11—28类，固定池实际24只代表、始终11类；83个信号月、82个完整持有期，24个高广度、58个低广度。数据冻结至2026-11-13；11月未完期只参与信号构成统计，不参与完整期收益差和IC。目录、排除原因、逐期ETF与指数数仍链接上一轮审计，不把更多ETF当更多独立行情。','',
    f'完整持有期端点均有真实复权报价。日路径有{len(gaps)}条缺报价记录（跨池重复），涉及{len(gaps[["pool","entry"]].drop_duplicates())}个池×月，均来自2021年5月14日酒ETF拆分停牌；暂沿用此前报价，但未来路径汇总与删日诊断统一剔除整个月的两侧比较，保留完整期端点收益及原现金回测。原供应商复权因子与法定拆分比可能不同，信号仍沿用原价格定义，不把测量误差当Alpha。','',
    '本轮是因子构造、相关性、路径和已有排序差额的机制诊断，没有新增交易规则或可交易因子账户，因此不虚构年化、夏普和Alpha/Beta。上一轮相同股票/黄金预算控制的96个账户已包含万五佣金最低5元、ETF印花税0、100份整手、滞后国债无风险利率及完整回撤修复、换手与调仓频率指标，继续保留且没有重写：[完整现金指标](../research_A_economic_mechanism_results/account_metrics.csv)。2010历史不足不能被本轮构成拆解补齐，更多旧样本也不是新增样本外。','',
    '## 对策略理解的推进','',
    'A更像“按近期风险结构调整过的相对趋势分数”，主体是新近偏离，而非稳定的企业价值或纯长期Alpha。策略收益可以来自一些新近偏离在较广泛上涨时继续扩展，也可以来自避开原始涨幅中随大盘/风格一起涨、随后回吐的部分；行业机会集合和少数强走势月份影响很大。它承担的代价是近期偏离消退、行业领涨换人、估计Beta改变、错过少数关键上涨日，以及持有完整ETF带来的市场风险。','',
    '更值得下一步冻结验证的，是将“拟合截距”和“近期偏离”分开比较，检验前者能否减少后者在低广度中的反转损耗；同时保留当前A对照，沿用相同池、时间、预算、成本和失败年份。现在不能根据较高IC就直接替换，更不能把三项当作已经独立、可以任意拼装的市场基。实盘与看板不变。','',
    '还须区分原策略与本轮诊断：原策略低广度分支按低波选行业，A主要作用于高广度分支。因此低广度的A诊断失败，不能直接解释成原策略这段亏损“都是A导致”；只修改A，也未必能改善低波分支的损耗。若把截距作为低广度新排序，属于另一个需要完整验证的策略，不是修正一个公式即可取得现有回测收益。','',
    '![A内部构成与行业差额](A_path_selection.png)','',
    '[信号构成](signal_component_summary.csv) · [预测差异区间](component_incremental_IC_uncertainty.csv) · [前窗重估影响](restatement_summary.csv) · [逐月排序差额](monthly_ranking_advantage.csv) · [全部行业差额](industry_ranking_advantage.csv) · [未来路径](future_path_summary.csv) · [样本覆盖](coverage_summary.csv)']
    (OUT/'A的内部构成与行业趋势.md').write_text('\n'.join(report),encoding='utf-8');print('REPORT',OUT/'A的内部构成与行业趋势.md');print('IDENTITIES_AND_PAIR_CONTRIBUTIONS_VERIFIED',len(f),len(diff))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
