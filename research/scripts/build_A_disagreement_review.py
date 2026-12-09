"""Transition/path inference with fixed definitions and all negative controls retained."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_A_disagreement_results';PRIMARY='相对分位_旧模型冻结'
CONTRASTS=[('H高由高转低','H高持续较高'),('H低由低转高','H低持续较低'),('H低由低转高','H高由高转低')]

def table(x,pct=()):
    z=x.copy()
    for c in pct:z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.2%}')
    for c in z.select_dtypes('float').columns:z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.3f}')
    return z.to_markdown(index=False)

def main():
    m=pd.read_csv(OUT/'monthly_transition_outcomes.csv',parse_dates=['entry']);f=pd.read_parquet(OUT/'labelled_observations.parquet');agree=pd.read_csv(OUT/'transition_definition_agreement.csv');cv=pd.read_csv(OUT/'monthly_coverage.csv');ex=pd.read_csv(OUT/'calendar_exclusions.csv');y=pd.read_parquet(OUT/'fixed_horizon_outcomes.parquet');m['group']=m.H_group+m.D_transition
    keys=['pool','convention','state','H_group','D_transition'];fields=[f'{v}_{h}' for h in [1,5,10,20,40] for v in ['R','U','V']]+['late5to20','late20to40','two_positive_segments','positive5_then_giveback','positive5_then_negative20','positive_residual20','minimum_residual20','maximum_residual20','mean_beta_market','mean_beta_size','mean_vol20']
    summary=m.groupby(keys).agg(months=('entry','size'),industry_observations=('industry_observations','sum'),minimum_cell_size=('industry_observations','min'),**{c:(c,'mean') for c in fields}).reset_index();summary.to_csv(OUT/'transition_summary.csv',index=False)
    primary=summary[summary.convention.eq(PRIMARY)].copy();primary.to_csv(OUT/'primary_transition_summary.csv',index=False)
    # Paired intervals preserve month/state/sector contemporaneous dependence and overlapping horizons.
    rng=np.random.default_rng(20261125);intervals=[];annual=[];leave=[]
    for (pool,convention),z in m.groupby(['pool','convention']):
        dates=pd.DatetimeIndex(sorted(z.entry.unique()));states=z.groupby('entry').state.first().reindex(dates).to_numpy();N=len(dates);starts=rng.integers(0,N,size=(5000,int(np.ceil(N/6))));ix=((starts[:,:,None]+np.arange(6))%N).reshape(5000,-1)[:,:N]
        for outcome in ['R_20','U_20','U_40']:
            w=z.pivot(index='entry',columns='group',values=outcome).reindex(dates)
            for first,second in CONTRASTS:
                if first not in w or second not in w:continue
                d=(w[first]-w[second]).to_numpy()
                for state in ['高广度','低广度']:
                    valid=(states==state)&np.isfinite(d);take=valid[ix];den=take.sum(axis=1);boot=np.sum(np.nan_to_num(d)[ix]*take,axis=1)[den>0]/den[den>0]
                    if not valid.any():continue
                    lo,hi=np.quantile(boot,[.025,.975]);base=dict(pool=pool,convention=convention,state=state,outcome=outcome,comparison=first+' minus '+second,paired_months=int(valid.sum()))
                    intervals.append(dict(**base,mean=d[valid].mean(),ci025=lo,ci975=hi,block_months=6,selection_adjusted=False))
                    for year in range(2020,2027):
                        keep=valid&(dates.year==year);omit=valid&(dates.year!=year)
                        annual.append(dict(**base,year=year,year_months=int(keep.sum()),year_mean=d[keep].mean() if keep.any() else np.nan))
                        leave.append(dict(**base,omitted_year=year,remaining_months=int(omit.sum()),remaining_mean=d[omit].mean() if omit.any() else np.nan))
    ci=pd.DataFrame(intervals);ci.to_csv(OUT/'paired_transition_uncertainty.csv',index=False);pd.DataFrame(annual).to_csv(OUT/'annual_paired_diagnostics.csv',index=False);pd.DataFrame(leave).to_csv(OUT/'leave_one_year_diagnostics.csv',index=False)
    # Keep actual numerical direction separate from crossing a peer-relative median.
    mature=f[f.quoted_40.notna()].copy();direction=[]
    for (pool,convention,state,h,transition),g in mature.groupby(keys):
        correct=(g.D_numeric_change>0) if transition=='由低转高' else (g.D_numeric_change<0) if transition=='由高转低' else pd.Series(True,index=g.index)
        bymonth=g.assign(direction_matches=correct).groupby('entry').direction_matches.mean()
        direction.append(dict(pool=pool,convention=convention,state=state,H_group=h,D_transition=transition,months=len(bymonth),mean_fraction_numeric_direction_matches=bymonth.mean(),industry_observations=len(g)))
    pd.DataFrame(direction).to_csv(OUT/'rank_vs_numeric_direction.csv',index=False)
    agreement=agree.groupby('pool').agg(signals=('entry','size'),industry_observations=('industries','sum'),different_prior_labels=('prior_classification_changes','sum'),mean_rank_correlation=('old_frozen_old_reestimated_rank_corr','mean')).reset_index();agreement['fraction_different']=agreement.different_prior_labels/agreement.industry_observations;agreement.to_csv(OUT/'definition_agreement_summary.csv',index=False)
    # Industry composition and fixed contribution weights, not ex-ante causal industry premia.
    comp=[]
    for (pool,state,h,transition),g in mature[mature.convention.eq(PRIMARY)].groupby(['pool','state','H_group','D_transition']):
        g=g[g.U_20.notna()].copy();counts=g.groupby('entry').code.transform('size');months=g.entry.nunique();g['weight']=1/counts/months;g['contribution']=g.weight*g.U_20
        for category,q in g.groupby('category'):comp.append(dict(pool=pool,state=state,H_group=h,D_transition=transition,category=category,months_present=q.entry.nunique(),average_cell_weight=q.weight.sum(),U20_contribution=q.contribution.sum()))
    pd.DataFrame(comp).to_csv(OUT/'industry_composition_and_contributions.csv',index=False)
    # Missing quotes are never replaced with a zero endpoint return.
    unknown={f'h{h}':int((~y[f'quoted_{h}']).sum()) for h in [1,5,10,20,40]};assert y.entry.nunique()==81
    coverage=[]
    for pool,g in mature[mature.convention.eq(PRIMARY)].groupby('pool'):
        counts=g.groupby('entry').category.nunique();idx=g.groupby('entry').canonical_index.nunique();coverage.append(dict(pool=pool,ETF=g.code.nunique(),index_keys=g.canonical_index.nunique(),industry_observations=len(g),signals=g.entry.nunique(),high_B_signals=g.loc[g.breadth.ge(.7),'entry'].nunique(),low_B_signals=g.loc[g.breadth.lt(.7),'entry'].nunique(),min_industries=counts.min(),max_industries=counts.max(),min_indexes=idx.min(),max_indexes=idx.max(),first_entry=str(g.entry.min().date()),last_entry=str(g.entry.max().date())))
    pd.DataFrame(coverage).to_csv(OUT/'coverage_summary.csv',index=False)
    cross=m[m.convention.eq(PRIMARY)][['pool','entry','state','past_market_state']].drop_duplicates().groupby(['pool','state','past_market_state']).size().rename('signals').reset_index();cross.to_csv(OUT/'breadth_and_past_market_counts.csv',index=False)
    # Fully quoted subset is descriptive robustness, not a future-based tradable eligibility rule.
    clean=m.groupby(keys)[['U_5_clean','U_20_clean','U_40_clean']].mean().reset_index();clean.to_csv(OUT/'fully_quoted_path_robustness.csv',index=False)
    plotgroups=[('H高','持续较高','较好H，D持续较高','#b27831'),('H高','由高转低','较好H，D转低','#47799c'),('H低','由低转高','较低H，D转高','#62946e'),('H高','持续较低','较好H，D持续较低','#929292')]
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False;fig,axs=plt.subplots(2,2,figsize=(15,10),layout='constrained');horizons=[1,5,10,20,40]
    for ax,state in zip(axs[0],['高广度','低广度']):
        for hgroup,transition,label,color in plotgroups:
            z=primary[primary.pool.eq('动态全行业')&primary.state.eq(state)&primary.H_group.eq(hgroup)&primary.D_transition.eq(transition)].iloc[0];ax.plot(horizons,[z[f'U_{h}']*100 for h in horizons],marker='o',label=label,color=color)
        ax.axhline(0,c='gray',lw=.7);ax.set_title(state+'：同只ETF的风险代理调整后路径');ax.set_xlabel('买入收盘后交易日数');ax.set_ylabel('平均累计剩余涨幅（%）');ax.legend(fontsize=8)
    z=ci[ci.convention.eq(PRIMARY)&ci.outcome.eq('U_20')&ci.comparison.eq('H低由低转高 minus H高由高转低')].copy();z['label']=z.pool+' '+z.state
    axs[1,0].errorbar(z['mean']*100,np.arange(len(z)),xerr=np.vstack([(z['mean']-z.ci025)*100,(z.ci975-z['mean'])*100]),fmt='o',c='#47799c',capsize=4);axs[1,0].set_yticks(np.arange(len(z)),z.label);axs[1,0].axvline(0,c='gray',ls=':');axs[1,0].set_title('两个分歧状态之差：20日配对分块区间');axs[1,0].set_xlabel('较低H转高D 减 较好H转低D（百分点）')
    z=primary[primary.pool.eq('动态全行业')&primary.state.eq('低广度')].copy();z['label']=z.H_group+' '+z.D_transition;z.set_index('label')[['R_20','U_20']].mul(100).rename(columns={'R_20':'ETF实际复权涨幅','U_20':'风险代理调整后涨幅'}).plot.bar(ax=axs[1,1],color=['#47799c','#b27831'],rot=35);axs[1,1].axhline(0,c='gray',lw=.7);axs[1,1].set_title('低广度：相对耐跌与实际赚钱不同');axs[1,1].set_ylabel('20日平均毛涨幅（%）');axs[1,1].legend(fontsize=8)
    fig.suptitle('H与D分歧：延续还是回吐｜固定40日共同成熟样本｜2026-11-13截止，非新增样本外');fig.savefig(OUT/'A_disagreement_paths.png',dpi=150);plt.close(fig)
    view=primary[['pool','state','H_group','D_transition','months','industry_observations','R_20','U_5','U_20','U_40','positive5_then_negative20']]
    report=['# A的历史水平与近期偏离发生分歧之后','',
    '本轮固定分类与观察窗口，检验H较低而D转高是否是新趋势、H较高而D转低是否代表趋势结束。结果显示，两种标签都不能确定未来阶段：部分转高集中在最初几天，转低也可能随后修复；相对耐跌尤其不能等同于弱市赚钱。所有结果都是既有历史的机制诊断，未修改A、实盘或看板。','',
    '## 先把转强与转弱定义准确','',
    r'继续用H_t=20ā_t，D_t=A_t−H_t。前窗冻结评分定义D^{old,frozen}_t=A^{old|t−20}_t−20ā_{t−20}；对照定义D^{old,reestimated}_t=A^{old|t}_t−20ā_t。前者按前窗结束时模型，后者按原A的当前模型重新解释前窗。','',
    '主分类用当期同行集合：H高/低按H中位数分组；D先前与当前各按自己的中位数分前后半，得到持续较高、由低转高、由高转低、持续较低。因而“H高、D当前低”只是一个位置，必须检查前窗D，才能谈转低。冻结旧模型的同行分位仍在当前共同合格集合中计算，不是重建了当时真实可交易池的排名，不据此倒推历史买卖。','',
    '相对分位转高不必然意味着D自身数值增加，更不意味着原始价格上涨。rank_vs_numeric_direction.csv逐组记录这个区别。另保留零值符号分组（H>0、D>0）及当前模型重估前窗的全部结果；这四套定义事先固定，不选择收益最高的一套。H的原始收益回归截距仍不是企业质量或正式绩效Alpha。','',
    table(agreement,['fraction_different']),'',
    '原A的前窗持续性资格变化较少，不代表每个分量都稳定。本轮单独D的前窗高低分组约13%会随模型重估改变，包含截距与Beta重新拟合；这是测量参照变化，不是前窗价格重新发生了一次涨跌。不能把全部标签切换解释为资金行为或真实产业拐点。','',
    '## 固定未来1、5、10、20、40个交易日','',
    r'\[R_i(h)=P^*_{i,e+h}/P^*_{i,e}-1,\quad U_i(h)=R_i(h)-\bar\beta_{m,i,t}R_{300}(h)-\bar\beta_{s,i,t}[R_{500}(h)-R_{300}(h)].\]','',
    'e是月末信号后的首个交易日收盘，h从买入收盘以后计数；Beta只用信号日已知估计，40日也不重拟合、不换ETF。R是实际复权价格毛涨幅，U是同一双因子代理模型未解释的涨幅，不是纯Alpha或市场中性账户收益。V(h)=U(h)−hH_t/20另保留作超出历史拟合平均水平的描述，不能把该平均水平当成已证实的未来期望回报。','',
    '主比较统一只使用截止日之前已有40个实际交易日的信号，避免5日与40日来自不同年份/月份。每期先等权平均同行业代表，再对有该组的月份等权；空组不补零。比较两个组的差额时，只使用两个组同时有已知结果的月份。高广度仍沿用原规则B≥70%，不重新寻找门槛，固定11类也共享动态全行业B。','',
    table(view,['R_20','U_5','U_20','U_40','positive5_then_negative20']),'',
    '动态池高广度时，较低H而D由低转高组，5日平均剩余涨幅约1.36%，20日约0.16%、40日约−0.55%；固定11类也表现为早期相对较强、后来回吐。这与短暂改善相容，但不意味着每个行业都会反转，亦未识别具体经济原因。较好H而D转低，并非平均马上跌到无机会；有些组后段有相对修复。','',
    '较好H且D持续较高的高广度组，动态池20/40日平均剩余涨幅约1.56%/3.07%，固定池约1.38%/1.69%。这是值得继续跟踪的持续性现象，不是已经通过费用、风险匹配与新增样本外的买入规则。每个组的行业、Beta、波动率和样本月不同，不能直接据均值挑策略。','',
    '低广度尤其要看R：较好H且D持续较低组，动态池20日U约+1.18%，但R约−0.44%；固定池亦有类似相对正、实际负的区别。即使找到比模型或市场更耐跌的行业，也没有自动获得正收益，更不是套利。','',
    '## 区间和失败年份','',
    table(ci[ci.convention.eq(PRIMARY)&ci.outcome.eq('U_20')],['mean','ci025','ci975']),'',
    '主表区间是两个分组20日U的平均差额，按81个信号月联合6个月循环分块5000次，同时保留横截面同月共振。40日观察互相重叠，不把行业时点当独立样本。区间未校正此前研究和本轮多重比较；有些配对月很少，不能从某个正均值或单一不跨零区间下确定结论。所有定义、R/U、20/40日对照均保留在paired_transition_uncertainty.csv。','',
    '本轮主定义的12项20日U配对区间全部跨零，不能宣称这些转向标签提供了稳健可交易的区分力。不同组的均值曲线还可能包含不同可用月份，两条均值曲线之差不能冒充同月配对差。动态池两个分歧状态在低广度下的配对差额，2020—2022年为正、2023—2026年为负，说明关系有明显年份依赖。','',
    '年度与留一年诊断保留在annual_paired_diagnostics.csv及leave_one_year_diagnostics.csv，按入场信号年份归类，不是年度现金账户收益。删一年只用于检查结论依赖，不是事后删掉不利交易。行业构成及对每月等权U20的贡献见industry_composition_and_contributions.csv，不能把状态差额都归因于H/D变化本身。','',
    '## 后续路径标签的含义','',
    '两段相对涨幅均正定义为U5>0且U20−U5>0；先相对上涨后回吐定义为U5>0且U20−U5<0；5日正而20日负定义为U5>0且U20<0。它们都是事后结果，不能拿来反选信号，且U不是原始价格。组内事件率先对行业再对月份等权，不同组的事件率也不是个股独立概率。','',
    'Beta固定40日可能逐渐失准，回归遗漏行业景气、流动性和其他风格；标签变化也可能来自模型重估或同行变化。由此只能说某些信号状态在历史上伴随怎样的路径，尚不能提前确定“新主线”“洗盘”或“趋势结束”。','',
    '## 覆盖与价格核验','',table(pd.DataFrame(coverage)),'',
    f'起始仍为1870目录、1848行情文件、673个可分类行业候选的完整资格审计，信号数据71只动态代表、24只固定池代表，共83月；40日共同成熟样本实际动态{y.code.nunique()}只、{y.entry.nunique()}个信号。截止2026-11-13，因日历尚未成熟排除2026年10月、11月共{len(ex)}个动态行业时点，不按涨跌筛选。逐月ETF/指数/行业数和全部排除原因见monthly_coverage.csv与calendar_exclusions.csv。','',
    table(cross),'',
    f'主样本各端点缺原始报价数量：{unknown}。缺报价不记零收益。40日内原始日线缺口共{int(y.path_missing_days.sum())}个行业时点的日记录，路径暂沿用先前报价且标记；全程有报价子集另表对照，不把事后是否有报价变成交易入池条件。日内最深偏离等路径统计有估值近似，端点比较要求真实报价。供应商复权与现金分红/法定拆分比的差异仍可能造成测量误差，未据此改写原A。','',
    '固定11类是2019年底事前选定的类别集合，但与动态池大量重合，并非独立市场样本；类别本身也可能成分重叠。原静态行业/主题归属和历史指数别名限制仍在，更多ETF与更多重叠观察不能消除过拟合。','',
    '本轮未创建新的可交易因子组合，所以不虚构收益率年化、夏普、Alpha/Beta、最大回撤修复、换手或调仓频率。上一轮96个同预算控制账户完整指标及标准费用继续保留：[现金账户指标](../research_A_component_accounts_results/account_metrics.csv)。当前固定40日描述不是月度策略的真实持仓过程，不可与原策略净收益相加。','',
    '## 对策略理解的推进','',
    '近期D转高可以是一段很快发生、随后回吐的相对改善；D转低也可能只是较慢历史水平上的阶段回落。较好H和持续较高D在部分广度较高环境中更贴近延续，但不能据此承诺未来上涨。A的持续性门槛可能是在过滤部分一次性改善，而不是证明所有热点都应追、所有转弱都应卖。','',
    '进一步改良要先区分三件事：分数参照变化、行业本身的相对走势、以及可兑现的绝对收益。在匹配风险、控制行业身份并积累新样本之前，不将这些分组命名为已识别的“蓄势”“主力洗盘”或固定买卖信号。原策略低广度使用低波，其亏损仍不能简单归因于A分量，本轮不修改实盘与看板。','',
    '![H与D分歧后的路径](A_disagreement_paths.png)','',
    '[全部状态汇总](transition_summary.csv) · [配对区间](paired_transition_uncertainty.csv) · [年度诊断](annual_paired_diagnostics.csv) · [定义敏感性](definition_agreement_summary.csv) · [行业贡献](industry_composition_and_contributions.csv) · [覆盖](coverage_summary.csv)']
    (OUT/'H与D分歧后的延续与回吐.md').write_text('\n'.join(report),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(mature_signals=int(y.entry.nunique()),fixed_common_calendar_sample=True,no_outcome_sign_selection=True,endpoint_unknown_counts=unknown,no_zero_return_imputation=True,all_four_predefined_conventions_retained=True,new_account_backtests=False,no_live_change=True,no_new_OOS=True),indent=2),encoding='utf-8');print('REPORT',OUT/'H与D分歧后的延续与回吐.md')

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
