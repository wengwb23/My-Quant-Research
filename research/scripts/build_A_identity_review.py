"""Separate explanatory association from purged chronological incremental prediction."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_A_identity_controls_results';MODEL0='风险身份基准';PRIMARY='category'

def table(df,pct=()):
    z=df.copy()
    for c in pct:z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.2%}')
    for c in z.select_dtypes('float').columns:z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.4f}')
    return z.to_markdown(index=False)

def main():
    f=pd.read_parquet(OUT/'inputs.parquet');p=pd.read_parquet(OUT/'annual_forward_predictions.parquet');m=pd.read_csv(OUT/'forward_monthly_diagnostics.csv',parse_dates=['entry']);co=pd.read_csv(OUT/'descriptive_coefficients.csv');fit=pd.read_csv(OUT/'descriptive_fit_audit.csv');train=pd.read_csv(OUT/'training_cutoff_audit.csv',parse_dates=['first_test_signal','training_end_entry','latest_label_known'])
    assert (fit['columns']-fit['rank']).eq(fit.expected_intercept_redundancy).all();assert (train.latest_label_known<=train.first_test_signal).all();assert (train.training_end_entry<train.first_test_signal).all()
    for _,g in p.groupby(['pool','outcome','identity','entry']):
        assert g.groupby('model').code.nunique().nunique()==1
        assert len(g.drop_duplicates(['model','code']))==len(g)
    allmetrics=[m.assign(subset='全部合格行业')]
    known=[]
    for (pool,outcome,identity,model,entry),g in p[~p.unseen_identity].groupby(['pool','outcome','identity','model','entry']):
        if len(g)<2:continue
        y=g.actual-g.actual.mean();z=g.prediction-g.prediction.mean();known.append(dict(pool=pool,outcome=outcome,identity=identity,model=model,entry=entry,state='高广度' if g.breadth.iloc[0]>=.7 else '低广度',n=len(g),IC=g.prediction.rank().corr(g.actual.rank()),MSE=float(np.mean((y-z)**2)),zero_relative_MSE=float(np.mean(y**2)),cold_start_fraction=0.,subset='仅训练已见身份'))
    allmetrics.append(pd.DataFrame(known));m=pd.concat(allmetrics,ignore_index=True);m.to_csv(OUT/'forward_diagnostics_with_known_subset.csv',index=False)
    summary=[];annual=[];rng=np.random.default_rng(20261125);uncertainty=[]
    for (pool,outcome,identity,subset,model),g in m.groupby(['pool','outcome','identity','subset','model']):
        summary.append(dict(pool=pool,outcome=outcome,identity=identity,subset=subset,model=model,months=len(g),mean_IC=g.IC.mean(),mean_MSE=g.MSE.mean(),relative_MSE_vs_zero=1-g.MSE.mean()/g.zero_relative_MSE.mean(),mean_industries=g.n.mean(),cold_start_fraction=g.cold_start_fraction.mean()))
        for year,q in g.groupby(g.entry.dt.year):annual.append(dict(pool=pool,outcome=outcome,identity=identity,subset=subset,model=model,year=year,months=len(q),mean_IC=q.IC.mean(),mean_MSE=q.MSE.mean()))
    for (pool,outcome,identity,subset),g in m.groupby(['pool','outcome','identity','subset']):
        ic=g.pivot(index='entry',columns='model',values='IC').sort_index();ms=g.pivot(index='entry',columns='model',values='MSE').reindex(ic.index);states=g.groupby('entry').state.first().reindex(ic.index).to_numpy();N=len(ic);starts=rng.integers(0,N,size=(5000,int(np.ceil(N/6))));ix=((starts[:,:,None]+np.arange(6))%N).reshape(5000,-1)[:,:N]
        for model in ['加入A','加入H_D_转向']:
            a=ms[model].to_numpy();b=ms[MODEL0].to_numpy();d=(ic[model]-ic[MODEL0]).to_numpy()
            for state,mask in [('全部',np.ones(N,dtype=bool)),('高广度',states=='高广度'),('低广度',states=='低广度')]:
                mask=mask&np.isfinite(a)&np.isfinite(b)&np.isfinite(d);take=mask[ix];den=take.sum(axis=1);ok=den>0;bs_ic=np.sum(np.nan_to_num(d)[ix]*take,axis=1)[ok]/den[ok];bs_gain=1-np.sum(a[ix]*take,axis=1)[ok]/np.sum(b[ix]*take,axis=1)[ok];lo,hi=np.quantile(bs_ic,[.025,.975]);gl,gh=np.quantile(bs_gain,[.025,.975])
                uncertainty.append(dict(pool=pool,outcome=outcome,identity=identity,subset=subset,model=model,state=state,months=int(mask.sum()),delta_IC=d[mask].mean(),IC_ci025=lo,IC_ci975=hi,relative_MSE_improvement=1-a[mask].mean()/b[mask].mean(),MSE_ci025=gl,MSE_ci975=gh,selection_adjusted=False))
    su=pd.DataFrame(summary);un=pd.DataFrame(uncertainty);su.to_csv(OUT/'forward_summary.csv',index=False);un.to_csv(OUT/'incremental_prediction_uncertainty.csv',index=False);pd.DataFrame(annual).to_csv(OUT/'annual_forward_summary.csv',index=False)
    coverage=[]
    for pool,g in f.groupby('pool'):
        test=p[p.pool.eq(pool)&p.identity.eq(PRIMARY)&p.outcome.eq('R_20')&p.model.eq(MODEL0)];ct=g.groupby('entry').category.nunique()
        coverage.append(dict(pool=pool,all_ETF=g.code.nunique(),all_index_keys=g.canonical_index.nunique(),all_industry_observations=len(g),all_signals=g.entry.nunique(),min_industries=ct.min(),max_industries=ct.max(),test_ETF=test.code.nunique(),test_industry_observations=len(test),test_signals=test.entry.nunique(),test_high_signals=test.loc[test.breadth.ge(.7),'entry'].nunique(),test_low_signals=test.loc[test.breadth.lt(.7),'entry'].nunique(),first_test=str(test.entry.min().date()),last_test=str(test.entry.max().date())))
    pd.DataFrame(coverage).to_csv(OUT/'coverage_summary.csv',index=False)
    selected=co[co.stage.eq('行业及风险')&co.model.eq('加入H_D_转向')&co.outcome.eq('R_20')&~co.predictor.str.contains('beta|log')].copy();selected.to_csv(OUT/'primary_explanatory_coefficients.csv',index=False)
    hidentity=co[co.model.eq('加入H_D_转向')&co.predictor.eq('z_H_high')][['pool','outcome','stage','beta','ci025','ci975']]
    audit=train[train.model.eq(MODEL0)&train.outcome.eq('R_20')][['pool','identity','test_year','first_test_signal','training_months','latest_label_known','test_months','unseen_identity_rows']];audit.to_csv(OUT/'compact_training_audit.csv',index=False)
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False;fig,axs=plt.subplots(2,2,figsize=(15,10),layout='constrained')
    z=selected[selected.pool.eq('动态全行业')].copy();labels={'z_H_low':'H，低广度','z_H_high':'H，高广度','z_D_low':'D，低广度','z_D_high':'D，高广度','z_change_D_low':'D转向，低广度','z_change_D_high':'D转向，高广度'};axs[0,0].errorbar(z.beta*100,np.arange(len(z)),xerr=np.vstack([(z.beta-z.ci025)*100,(z.ci975-z.beta)*100]),fmt='o',c='#47799c',capsize=4);axs[0,0].set_yticks(np.arange(len(z)),z.predictor.map(labels));axs[0,0].axvline(0,c='gray',ls=':');axs[0,0].set_title('控制行业与风险后的历史关联');axs[0,0].set_xlabel('因子增加一期横截面标准差，20日涨幅差（百分点）')
    z=su[su.identity.eq(PRIMARY)&su.outcome.eq('R_20')&su.subset.eq('全部合格行业')].pivot(index='pool',columns='model',values='mean_IC');z.plot.bar(ax=axs[0,1],rot=0,color=['#b17c35','#65936c','#47799c']);axs[0,1].axhline(0,c='gray',lw=.7);axs[0,1].set_title('2022—2026逐年冻结：平均排名IC');axs[0,1].set_ylabel('不是收益率');axs[0,1].legend(fontsize=8)
    z=un[un.identity.eq(PRIMARY)&un.outcome.eq('R_20')&un.subset.eq('全部合格行业')&un.state.eq('全部')].copy();z['label']=z.pool+' '+z.model;axs[1,0].errorbar(z.delta_IC,np.arange(len(z)),xerr=np.vstack([z.delta_IC-z.IC_ci025,z.IC_ci975-z.delta_IC]),fmt='o',c='#47799c',capsize=4);axs[1,0].set_yticks(np.arange(len(z)),z.label);axs[1,0].axvline(0,c='gray',ls=':');axs[1,0].set_title('加入信号后的IC增量与6月块区间');axs[1,0].set_xlabel('相对行业与风险基准的排名相关增量')
    z=su[su.pool.eq('动态全行业')&su.identity.eq(PRIMARY)&su.outcome.eq('R_20')&su.subset.eq('全部合格行业')].set_index('model').reindex([MODEL0,'加入A','加入H_D_转向']);z.relative_MSE_vs_zero.mul(100).plot.bar(ax=axs[1,1],rot=0,color=['#47799c','#b17c35','#65936c']);axs[1,1].axhline(0,c='gray',lw=.7);axs[1,1].set_title('对照“同行无预期差异”的预测误差');axs[1,1].set_ylabel('MSE改善（%，负值为误差更大）')
    fig.suptitle('A的额外信息：历史解释与提前判断分开｜冻结至2026-11-13，非真正新增样本外');fig.savefig(OUT/'A_identity_controls.png',dpi=150);plt.close(fig)
    mainview=su[su.identity.eq(PRIMARY)&su.outcome.eq('R_20')&su.subset.eq('全部合格行业')];mainci=un[un.identity.eq(PRIMARY)&un.outcome.eq('R_20')&un.subset.eq('全部合格行业')&un.state.eq('全部')]
    stateci=un[un.identity.eq(PRIMARY)&un.outcome.eq('R_20')&un.subset.eq('全部合格行业')&un.state.ne('全部')]
    report=['# 控制行业身份和风险后A还剩多少额外信息','',
    '本轮把解释历史与提前判断分开。控制行业长期平均差异、市场Beta、500减300Beta、波动与成交额后，H在高广度下仍有正的历史关联；D和D的转向较弱。但逐年冻结模型、只用此前已走完标签的预测，没有证明加入A或H/D/转向能稳定改善判断。历史关联可以帮助理解收益，不能自动解释成可利用的预测能力。','',
    '## 控制的是什么','',
    r'令F为A或(H,D,ΔD)，ΔD=D_t−D^{old,frozen}_t；每个变量在同一信号时点、同一池内减均值除以样本标准差。风险控制Z包括β_m、β_s、log(过去20日波动率)、log(过去20日成交额均值)。','',
    r'\[y_{i,t+h}=\mu_t+\gamma_{g(i)}+\theta_L^{\mathsf T}F_{i,t}I(B_t<0.7)+\theta_H^{\mathsf T}F_{i,t}I(B_t\ge0.7)+\lambda_L^{\mathsf T}Z_{i,t}I(B_t<0.7)+\lambda_H^{\mathsf T}Z_{i,t}I(B_t\ge0.7)+e_{i,t}.\]','',
    'μ为月份效应，吸收同月所有行业共同变化；γ主版本为行业/主题类别效应，对照改为跟踪指数键效应，吸收样本内不随时间变化的身份差异。风险项和信号项都允许随原广度状态改变，避免只让信号享有状态拟合自由度。A与H/D从不同时进入，避免A=H+D的精确共线性。月内每行权重1/n，防止后期行业更多就自动获得更多时间权重。','',
    'y分别用实际20日复权涨幅R20、原双因子代理扣除后的U20与U40。H仍是拟合平均相对水平，D包含近期误差和原复利差异，ΔD还包含模型重新估计的影响，不是直接的资金流或基本面加速度。','',
    '风险控制项是事前估计Beta等特征的条件线性关系，不等于真的对冲，也不能完全控制每个月变化的风险价格。U20/U40则另按信号Beta乘随后实际因子涨幅做补充校正，仍有模型误差和遗漏风险。','',
    table(selected[['pool','predictor','beta','ci025','ci975']],['beta','ci025','ci975']),'',
    '动态池高广度H增加一期横截面标准差，与未来20日涨幅约增加1.00个百分点相关，近似区间约0.32—1.67；固定11类约1.30个百分点。这个关系在加上固定行业身份后仍出现，所以不能仅解释成“某个行业在全部年份一贯较好”。但行业的时变景气、遗漏风格、Beta误差与选择偏差仍可能影响它；不能把系数当因果溢价或独立Alpha。','',
    table(hidentity,['beta','ci025','ci975']),'',
    '更细的指数键控制后，动态池高广度H对实际R20的系数约0.76个百分点、区间约[−0.02,+1.54]，跨零；但对U20仍约+0.90个百分点、区间[+0.05,+1.74]，U40则跨零。固定11类部分关系仍为正。不能因此断言“指数身份解释了全部效果”，也不能只挑U20宣布纯Alpha：更细控制增加参数、结果依赖收益口径和期限，模型校正仍可能遗漏风险。行业级控制不是已剥离所有主题与风格暴露的证明。','',
    '区间采用6个月滞后的时间聚合得分协方差近似，同月跨行业共振和相邻月相关均纳入，未做多重探索调整。81个信号月中高广度仅24个，仍是小时间样本。官方文档也提示这种面板协方差在短时间维度下可能不可靠，故下文更重视逐年冻结与配对误差。[statsmodels面板稳健协方差说明](https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_nw_groupsum.html)。','',
    '## 历史回归的正关系能否提前利用','',
    '每年只拟合一次：先以2020—2021为起始历史，再分别对2022—2026做预测；每个年份训练时，必须连目标持有期都已走完，标签截止日不得晚于该年第一次信号日。40日目标会自动排除仍未结束的训练标签。不是把全年12月才知道的收益倒填年初。','',
    '三个模型：身份与风险基准；基准加入A；基准加入H、D与转向。三者采用相同已知特征处理、风险状态自由度和相同测试行。未搜索回看期、正则强度、状态门槛或最佳组合。此前没见过的行业/指数，身份效应设为训练期中心化后的中性0；其Beta和其他信号仍按当时可见数据使用。','',
    '未来月份的共同效应无法事前知道，因此不预测它；仅比较同一期行业的相对排序和相对涨幅误差。IC为预测分数与实际涨幅排名的Spearman相关；MSE为实际值和预测值各自减去当期横截面均值后的均方误差。真实当期均值只用于事后评价，不进入模型输入。','',
    table(mainview[['pool','model','months','mean_IC','mean_MSE','relative_MSE_vs_zero'] ],['relative_MSE_vs_zero']),'',
    '动态池实际20日涨幅的平均IC：基准约0.0267，加入A约0.0312，加入H/D/转向约0.0149；固定11类约0.0203、0.0024、0.0180。加入更多分量没有稳定改善；这与“模型更复杂就更懂市场”不是一回事。','',
    table(mainci[['pool','model','months','delta_IC','IC_ci025','IC_ci975','relative_MSE_improvement','MSE_ci025','MSE_ci975']],['relative_MSE_improvement','MSE_ci025','MSE_ci975']),'',
    '### 原策略主要在高广度使用A，必须单独看这一段','',table(stateci[['pool','model','state','months','delta_IC','IC_ci025','IC_ci975','relative_MSE_improvement']],['relative_MSE_improvement']),'',
    '动态池15个高广度预测月中，加入A的IC增量约+0.0270、描述性区间约[−0.0123,+0.0634]，预测误差约改善0.94%；固定11类加入A却约−0.0248，区间仍跨零。不能因为全期改进小就直接否定高广度分支，也不能只选择动态池正均值宣布可靠。低广度加入H/D/转向的动态池误差反而较大，更不支持把这套线性拆分硬推到弱市。','',
    '配对区间基于57个预测月，6个月循环分块5000次。IC增量是相关系数增量，不是收益百分点；MSE改善为1−模型MSE/基准MSE，负值是误差更大，不能写成投资亏损率。所有身份、结果口径、市场状态和已见身份子集均保留，未挑选有利版本。','',
    '“同行无预期差异”的零相对预测是一个额外校准参照，不是空仓账户，也没有声称行业未来都不涨。若模型连这个参照的误差都不能降低，说明它给出的相对收益幅度不够可靠；不等于市场不存在机会或所有选股方法都无效。','',
    '## 新行业是否拖累了判断','',
    table(su[su.identity.eq(PRIMARY)&su.outcome.eq('R_20')&su.subset.eq('仅训练已见身份')][['pool','model','months','mean_IC','mean_MSE','relative_MSE_vs_zero']],['relative_MSE_vs_zero']),'',
    '上表只在该年度训练时已经见过的身份上重新评价，沿用已冻结的预测，没有重估或按未来收益筛选。它是受限共同子样本，不能升级为全行业结论；新增行业也是策略机会的一部分，主结果仍保留全部当期合格行业。指数身份冷启动更多，完整对照在forward_summary.csv及training_cutoff_audit.csv。','',
    '## 覆盖、标签时间与核验','',table(pd.DataFrame(coverage)),'',
    '沿用1870目录、1848行情文件、673可分类行业候选的历史可用性审计。2020—2026年9月的81个40日共同成熟信号用于解释；2022—2026年9月57个信号用于逐年预测，两池各15个高广度、42个低广度。行情统一冻结至2026-11-13，10/11月尚未满40日不进入共同样本，排除原因与原始报价缺口沿用上一轮逐项记录。','',
    table(audit),'',
    '训练截止、最新标签可见日期、首次测试信号已逐项断言核对；标准化只使用同日同行特征，没有用全历史均值或未来标签。固定效应设计的秩缺失仅为月份和身份截距之间一个等价表示，信号没有额外不可识别共线性。WLS稳健协方差实现使用加权设计和加权残差，本机实现已核对。','',
    '行业/主题与指数键仍来自静态代理资料，可能重叠或身份随时间变化，γ只能控制固定平均差异，不能控制行业×年份的全部动态景气，更不是官方Barra。固定11类和动态池大量共享行情，不算独立重复证据。宏观、持仓成分、价值、真实流动性等风险仍可能遗漏。','',
    '这是历史滚动的模型层面前向检验：每次拟合不偷看其后的标签，但这段历史已经被反复探索，不能改名为真正新增样本外。本轮共36个解释拟合、180个年度模型拟合，没有选出一个最好的再宣称发现。','',
    '## 对A与策略的含义','',
    'H似乎在较广泛上涨环境下描述了部分行业相对强势的延续；D和其转向更容易混入短期偏离及模型参照变化。这个解释比把A当成一个纯行业独立Alpha更贴近证据。但“过去有这种关联”和“现在能稳定提前利用”是两道不同门槛，本轮尚未跨过后者。','',
    '这些线性模型不是S001：原策略还有双窗口资格、离散选五只、补足、权重、状态切换和费用。新增线性预测未改善，不能据此断言原策略全部无效；也不能因原策略历史赚过钱，就认定H/D都有独立预测能力。','',
    '下一步应优先解释高H对应什么可观察的行业风险或景气条件，并检验这种关系何时失效。暂不根据本轮误差去搜索新的混合比例或更多参数；保留原A与已知失败年份，真正升级仍需要冻结后新增数据。实盘与每日看板不变。','',
    '本轮只有解释和排序预测诊断，没有新建可交易账户，故不虚构年化、夏普、Alpha/Beta、回撤修复、换手或调仓频率。上一轮96个机制账户的标准费用及完整风险指标继续保留：[现金账户指标](../research_A_component_accounts_results/account_metrics.csv)。','',
    '![行业风险控制与提前判断](A_identity_controls.png)','',
    '[解释系数](descriptive_coefficients.csv) · [逐年前向汇总](forward_summary.csv) · [配对增量区间](incremental_prediction_uncertainty.csv) · [标签时间审计](training_cutoff_audit.csv) · [逐年系数](annual_fit_coefficients.csv) · [覆盖](coverage_summary.csv) · [核验](checks.json)']
    (OUT/'控制行业与风险后的A信息检验.md').write_text('\n'.join(report),encoding='utf-8');checks=json.loads((OUT/'checks.json').read_text(encoding='utf-8'));checks.update(same_prediction_rows_for_all_models=True,descriptive_rank_deficiency_only_fixed_intercept=True,known_identity_subset_not_refitted=True);(OUT/'checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8');print('REPORT',OUT/'控制行业与风险后的A信息检验.md')

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
