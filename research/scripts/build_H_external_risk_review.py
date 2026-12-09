"""Economic risk proxy interpretation, exact intercept identities and forward risk tracking."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_H_external_risks_results'
LABEL={'growth_value':'成长减价值','metal_futures':'有色金属期货ETF','energy_chemical_futures':'能源化工期货ETF','meal_futures':'豆粕期货ETF','gold_price':'黄金ETF','government_bond_price':'5年国债ETF'}

def table(x,pct=()):
    z=x.copy()
    for c in pct:z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.2%}')
    for c in z.select_dtypes('float').columns:z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.4f}')
    return z.to_markdown(index=False)

def main():
    f=pd.read_parquet(OUT/'sector_features_with_external_risks.parquet');cv=pd.read_csv(OUT/'monthly_coverage.csv');inv=pd.read_csv(OUT/'proxy_inventory.csv');ranks=pd.read_csv(OUT/'regression_rank_and_history_audit.csv');assert ranks['rank'].eq(ranks['columns']).all()
    rows=[];ic=[];sectors=[]
    for (pool,model,entry),g in f.groupby(['pool','model','entry']):
        var=g.H_common.var();hi=g.H_common.gt(g.H_common.median());record=dict(pool=pool,model=model,entry=entry,breadth=g.breadth.iloc[0],industries=len(g),H_rank_corr=g.H_common.rank().corr(g.H_extended.rank()),A_rank_corr=g.A_common.rank().corr(g.A_extended.rank()),H_centered_rank_corr=g.H_common.rank().corr(g.H_centered.rank()),H_abs_mask_gap=g.H_mask_difference.abs().mean(),H_abs_removed=g.H_removed.abs().mean(),H_style_share=(g.H_common-g.H_style_common).cov(g.H_common)/var,H_extra_macro_share=(g.H_style_common-g.H_extended).cov(g.H_common)/var,H_remaining_share=g.H_extended.cov(g.H_common)/var,base_MSE=g.future_MSE_base.mean(),style_MSE=g.future_MSE_style.mean(),extended_MSE=g.future_MSE_extended.mean(),training_base_R2=g.training_R2_base.mean(),training_extended_R2=g.training_R2_extended.mean())
        assert np.isclose(record['H_style_share']+record['H_extra_macro_share']+record['H_remaining_share'],1.)
        for c in [c for c in g if c.startswith('contribution_')]:
            if g[c].notna().any():record[c+'_share']=g[c].cov(g.H_common)/var;record[c+'_highminuslow']=g.loc[hi,c].mean()-g.loc[~hi,c].mean()
        rows.append(record)
        for signal in ['H_common','H_extended','A_common','A_extended']:ic.append(dict(pool=pool,model=model,entry=entry,state='高广度' if g.breadth.iloc[0]>=.7 else '低广度',signal=signal,IC_actual_R20=g[signal].rank().corr(g.forward_R20.rank())))
    m=pd.DataFrame(rows);m.to_csv(OUT/'monthly_risk_diagnostics.csv',index=False);ic=pd.DataFrame(ic);ic.to_csv(OUT/'signal_forward_rank_diagnostics.csv',index=False)
    summary=m.groupby(['pool','model']).agg(signals=('entry','size'),H_rank_corr=('H_rank_corr','mean'),A_rank_corr=('A_rank_corr','mean'),H_abs_mask_gap=('H_abs_mask_gap','mean'),H_abs_removed=('H_abs_removed','mean'),style_signal_share=('H_style_share','mean'),extra_macro_signal_share=('H_extra_macro_share','mean'),remaining_signal_share=('H_remaining_share','mean')).reset_index();summary.to_csv(OUT/'signal_interpretation_summary.csv',index=False)
    rng=np.random.default_rng(20261125);risk=[]
    for (pool,model),g in m.groupby(['pool','model']):
        g=g.sort_values('entry');N=len(g);starts=rng.integers(0,N,size=(5000,int(np.ceil(N/6))));idx=((starts[:,:,None]+np.arange(6))%N).reshape(5000,-1)[:,:N]
        pairs=[('加成长价值','style_MSE','base_MSE')]+([('全部新增','extended_MSE','base_MSE'),('成长价值后再加宏观','extended_MSE','style_MSE')] if model=='扩展8因子' else [])
        for name,new,old in pairs:
            a=g[new].to_numpy();b=g[old].to_numpy();boot=1-a[idx].mean(axis=1)/b[idx].mean(axis=1);lo,hi=np.quantile(boot,[.025,.975]);risk.append(dict(pool=pool,model=model,comparison=name,signals=N,relative_conditional_MSE_gain=1-a.mean()/b.mean(),ci025=lo,ci975=hi,selection_adjusted=False))
    risk=pd.DataFrame(risk);risk.to_csv(OUT/'forward_risk_tracking_uncertainty.csv',index=False)
    info=[]
    for (pool,model),g in ic.groupby(['pool','model']):
        w=g.pivot(index='entry',columns='signal',values='IC_actual_R20').sort_index();states=g.groupby('entry').state.first().reindex(w.index).to_numpy();N=len(w);starts=rng.integers(0,N,size=(5000,int(np.ceil(N/6))));idx=((starts[:,:,None]+np.arange(6))%N).reshape(5000,-1)[:,:N]
        for signal in ['H','A']:
            delta=(w[signal+'_extended']-w[signal+'_common']).to_numpy()
            for state,mask in [('全部',np.ones(N,dtype=bool)),('高广度',states=='高广度'),('低广度',states=='低广度')]:
                take=mask[idx];den=take.sum(axis=1);boot=np.sum(delta[idx]*take,axis=1)[den>0]/den[den>0];lo,hi=np.quantile(boot,[.025,.975]);info.append(dict(pool=pool,model=model,signal=signal,state=state,months=int(mask.sum()),old_IC=w.loc[mask,signal+'_common'].mean(),new_IC=w.loc[mask,signal+'_extended'].mean(),delta_IC=delta[mask].mean(),ci025=lo,ci975=hi,selection_adjusted=False))
    info=pd.DataFrame(info);info.to_csv(OUT/'incremental_signal_information.csv',index=False)
    for (pool,model,category),g in f.groupby(['pool','model','category']):
        sectors.append(dict(pool=pool,model=model,category=category,signals=g.entry.nunique(),ETF=g.code.nunique(),index_keys=g.canonical_index.nunique(),first=str(g.entry.min().date()),last=str(g.entry.max().date()),H_common=g.H_common.mean(),H_extended=g.H_extended.mean(),H_removed=g.H_removed.mean(),growth_signal_part=(g.H_common-g.H_style_common).mean(),extra_macro_signal_part=(g.H_style_common-g.H_extended).mean(),future_MSE_gain_vs_base=1-g.future_MSE_extended.mean()/g.future_MSE_base.mean(),future_MSE_gain_vs_style=1-g.future_MSE_extended.mean()/g.future_MSE_style.mean(),**{c:float(g[c].mean()) for c in g if c.startswith('contribution_')}))
    sectors=pd.DataFrame(sectors);sectors.to_csv(OUT/'industry_risk_interpretation.csv',index=False)
    coverage=[]
    for (pool,model),g in f.groupby(['pool','model']):
        ng=g.groupby('entry').category.nunique();ni=g.groupby('entry').canonical_index.nunique();coverage.append(dict(pool=pool,model=model,ETF=g.code.nunique(),index_keys=g.canonical_index.nunique(),observations=len(g),signals=g.entry.nunique(),high_B_signals=g.loc[g.breadth.ge(.7),'entry'].nunique(),min_industries=ng.min(),max_industries=ng.max(),min_indexes=ni.min(),max_indexes=ni.max(),first_entry=str(g.entry.min().date()),last_entry=str(g.entry.max().date()),min_long=g.train_long_n.min(),min_short=g.train_short_n.min(),minimum_future_days=g.future_days.min()))
    pd.DataFrame(coverage).to_csv(OUT/'coverage_summary.csv',index=False)
    factors=pd.read_parquet(OUT/'daily_factor_proxies.parquet');factors[['market','spread','growth_value',*[c for c in LABEL if c!='growth_value']]].corr().to_csv(OUT/'factor_correlations.csv')
    # Common samples, not comparisons of different dates, underpin all model improvements.
    examples=sectors[sectors.pool.eq('动态全行业')&sectors.model.eq('扩展8因子')&sectors.category.isin(['bank','metals','oil_gas','semiconductor','telecom'])]
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False;fig,axs=plt.subplots(2,2,figsize=(15,10),layout='constrained')
    z=summary[summary.pool.eq('动态全行业')].set_index('model');z[['style_signal_share','extra_macro_signal_share','remaining_signal_share']].mul(100).rename(columns={'style_signal_share':'成长价值差相关部分','extra_macro_signal_share':'额外宏观代理部分','remaining_signal_share':'扩展后剩余'}).plot.bar(stacked=True,ax=axs[0,0],rot=0,color=['#557e9d','#b47e35','#7c9b75']);axs[0,0].set_title('H数值变化的协方差分摊：非收益占比');axs[0,0].set_ylabel('%，两模型日期不同，见覆盖');axs[0,0].legend(fontsize=8)
    z=risk[risk.pool.eq('动态全行业')];labels=z.model+' '+z.comparison;axs[0,1].errorbar(z.relative_conditional_MSE_gain*100,np.arange(len(z)),xerr=np.vstack([(z.relative_conditional_MSE_gain-z.ci025)*100,(z.ci975-z.relative_conditional_MSE_gain)*100]),fmt='o',c='#557e9d',capsize=4);axs[0,1].set_yticks(np.arange(len(z)),labels);axs[0,1].axvline(0,c='gray',ls=':');axs[0,1].set_title('事前Beta对后续20日实际波动的解释');axs[0,1].set_xlabel('条件风险跟踪误差改善（%，不是收益）')
    z=examples.set_index('category');z[['H_common','H_extended']].mul(100).rename(columns={'H_common':'同日期双因子H','H_extended':'扩展8因子H'}).plot.bar(ax=axs[1,0],rot=0,color=['#b47e35','#557e9d']);axs[1,0].axhline(0,c='gray',lw=.7);axs[1,0].set_title('预先关注的行业示例：配对样本平均H');axs[1,0].set_ylabel('H信号值（%），非账户收益');axs[1,0].legend(fontsize=8)
    z.future_MSE_gain_vs_style.mul(100).plot.bar(ax=axs[1,1],rot=0,color='#7c9b75');axs[1,1].axhline(0,c='gray',lw=.7);axs[1,1].set_title('成长价值后再加宏观代理：分行业');axs[1,1].set_ylabel('后续波动跟踪误差改善（%）')
    fig.suptitle('H中的风格与跨资产风险｜2026-11-13冻结截止｜新增代理不自动改实盘');fig.savefig(OUT/'H_external_risks.png',dpi=150);plt.close(fig)
    report=['# H中的成长价值风格与跨资产风险','',
    '本轮有了较具体的收益机制线索：成长减价值差能解释一部分H变化，也能在买入前已估计Beta的条件下解释随后行业共同波动；金属/能源组又有额外商品代理共振。但风险解释改善不等于能预测未来涨跌，更不等于策略收益提高。没有替换A或实盘规则。','',
    '## 新增数据与代理含义','',
    '补下载沪深300成长000918和价值000919的2010-01-04至2026-11-13价格指数，各4094行。两者来自相同沪深300样本池，按成长/价值评分选择样本，原始方法资料与现行编制方案见官方链接；它们仍有行业构成差异和成分重叠，不是官方Barra纯Growth/Value。价格指数未包含分红，与ETF复权收益也不是同一收益口径。','',
    '[中证风格指数方法资料](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/211_000918_Index_Methodology_cn.pdf) · [300成长现行方案](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/000918_Index_Methodology_cn.pdf) · [300价值现行方案](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/000919_Index_Methodology_cn.pdf)。历史价格采用供应商序列，未把现行样本权重倒填过去。','',
    table(inv),'',
    '有色、能源化工和豆粕是期货ETF收益代理，包含展期、保证金现金、费用、跟踪及折溢价影响，不等同于商品现货。能源化工也不是布伦特原油价格。黄金ETF可能混合金价与汇率等因素；5年国债ETF是债券价格代理，不是直接的利率变化，也不覆盖银行全部信用、盈利和政策风险。','',
    '选择依据是研究问题和历史覆盖：三类商品期货ETF沿用目录中已存在的产品；黄金沿用此前518880参考；国债使用历史较长的固定5年期参考，避免不断切换期限。额外ETF只是解释变量，研究对象仍是全部当期合格行业代表。成长ETF早期产品已退市、新产品历史短，所以没有把后来ETF价格倒填2010，改用同母指数的风格指数价格作参考。','',
    '## 怎样拆开H','',
    r'双因子模型r_i=a_2+b_2^T f+e_2，f=(r300,r500−r300)。风格模型增加g=r成长−r价值；扩展模型再加金属期货、能源化工期货、豆粕期货、黄金、国债ETF，共8个因子。所有模型仍用252日与60日OLS、最少200/50观测，截距和斜率分别取平均，H=20ā。','',
    r'在同一拟合窗口，把额外因子写成z=c+Γf+v，则遗漏变量恒等式为a_2=a_ext+β_z^T c。因此H_2−H_ext=10[β_{z,252}^T c_{252}+β_{z,60}^T c_{60}]。','',
    '这精确解释了在给定代理定义下截距为何改变。它不是“发现了等量的因果风险溢价”。相关的风险代理、回归模型和参照零点都会影响分摊。每个模型的双因子与扩展版都使用完全相同日期，另记录原始H与同日期双因子H的差，避免把缺样本当风险解释。','',
    table(summary,['H_abs_mask_gap','H_abs_removed','style_signal_share','extra_macro_signal_share','remaining_signal_share']),'',
    '分摊为每月Cov(部分,H_2)/Var(H_2)，再对月份等权。风格3因子动态池约19.9%的H横截面变化与加入成长价值差后的调整相关；扩展8因子的较短共同样本中，先加成长价值约15.0%、再加宏观约7.0%、剩余约78.0%。**不是20%或22%的投资利润已被解释，更不能把剩余78%叫纯Alpha。**分项可因相关性为负，扣除顺序也影响分项；逐代理联合分解与顺序分解均保留。两个模型日期不同，不能把19.9%与15.0%的差解释为风险消失。','',
    'H行业排名相关约0.80—0.84，A评分相关约0.81—0.86，说明新增参照会改变排序，但也保留大量原有相对强弱。相关高低不能决定哪个交易规则更好，本轮没有据此重选实盘五只ETF。','',
    '## 这些代理只是向历史硬拟合吗','',
    '除了训练期拟合，使用信号前已拟合的系数，检查买入收盘后20日的行业日收益。对照式为r_i,d≈a_t+β_t^T F_d；F_d采用随后真实发生的因子收益，只用于事后风险重建，**它不是事前已知的未来因子、不是涨跌预测、不是可交易收益回测**。两个模型在完全相同的未来有效日上比较均方误差，单个行业区间有18—20个有效日，缺报价不补零。','',
    table(risk,['relative_conditional_MSE_gain','ci025','ci975']),'',
    '成长价值差单独加入时，动态池后续条件风险跟踪误差约下降15.7%，固定池约下降12.8%。这比只看训练期R²增加更有证据价值，说明旧双因子确实遗漏了部分共同波动。仍不是解释15.7%的策略利润，也不代表提前预测能力增加15.7%。','',
    '在扩展模型共同日期上，成长价值后再加五个跨资产代理，全池平均误差反而略增：动态约1.1%、固定约2.2%。所以不能说因子越多越好；需要看特定行业，且不能只挑正结果。6个月分块5000次区间未校正此前探索、代理选择或多重比较，固定池与动态池也不是独立样本。','',
    '### 更会解释波动是否意味着更会选行业','',table(info[info.state.eq('高广度')]),'',
    '这里用同一批信号行业的实际未来20日涨幅排名，比较旧/新H和A的IC，不是现金账户收益。风格3因子在动态池高广度的A均值IC反而由约0.059降至0.029；扩展8因子在自己的较短样本中则有上升。不同模型、池子和状态均有胜负，差额区间另列，不能由风险跟踪改善推出选股能力改善，也不能挑其中一个均值升级实盘。','',
    '## 哪些行业更像这些风险','',
    table(examples[['category','signals','ETF','H_common','H_extended','future_MSE_gain_vs_base','future_MSE_gain_vs_style']],['H_common','H_extended','future_MSE_gain_vs_base','future_MSE_gain_vs_style']),'',
    '这些是事先关注的银行、有色、油气/能源、半导体、通信示例，完整正负行业都在industry_risk_interpretation.csv。每个行业前后H比较用同一批月份，但不同行业可用月份、代表ETF和跟踪指数仍可能不同，不能直接跨行业比较固定长期能力。','',
    '有色组平均H从约+0.71%变为−0.23%，而加宏观代理对后续波动的跟踪误差、相对于已有成长价值模型又改善约19.7%。油气/能源组H由约+1.29%降至+0.71%，后续额外改善约14.7%。这与部分行业相对强势包含商品周期风险共振相容，证据比单看行业名称更具体；仍非识别了外生商品冲击的因果收益。','',
    '银行组后续波动相对旧双因子的解释明显改善，主要来自成长价值参照，宏观代理在其后没有额外改善；因此不能将银行较高H简单归因于国债/降息。风格指数可能与银行ETF共享成分，这种解释也可能包含机械成分共振，本轮没有构造剔除银行后的风格指数。','',
    '通信的平均H变化较小，半导体H甚至上升，不能叫它们已被证明拥有纯独立Alpha；可能仍有未测的产业景气、盈利、流动性、动量或模型误差。扣除更多风险也可能一并扣掉可获得报酬的暴露，追求截距“纯”不等于追求更高净收益。','',
    '## 一个与市场坐标系有关的数学边界','',
    r'若在某拟合窗口将因子平移为F′=F−mean(F)，同时a′=a+β^T mean(F)，则a+β^T F=a′+β^T F′，预测值和残差完全相同，而a′=mean(r_i)。','',
    '这一等价关系已逐窗口数值核对。它说明截距大小离不开因子定义和参照零点，不能把H当成脱离模型的金融基本单位。不是说原H定义错误，而是建立市场坐标系必须先固定参照、单位和扣除风险。数学正交或换原点本身也不会创造投资能力。中心化的截距没有进入任何交易或替换原H。','',
    '## 样本覆盖与限制','',table(pd.DataFrame(coverage)),'',
    '原覆盖仍来自1870ETF目录、1848行情文件、673个可分类行业候选，原研究40日成熟共同样本为70只动态行业代表、81月。风格3因子保留全81月；扩展8因子因期货ETF实际上市和200/50有效日要求，最早只能从2020年12月入场信号起，保留70月、68只动态代表；不足的2020年前期未补零或用后来价格倒填。逐月ETF/指数/行业数、模型排除原因和真实拟合天数均留表。','',
    '两个期限模型各自使用相同有效日期重新拟合基准，早期扩展模型出现的H原始样本差额另列；没有将这部分算作商品风险贡献。所有因子系数都在入场前估计，未来风险跟踪仅给定随后真实因子值；不得将这一检验与上一轮严格年度预测混为一谈。','',
    '供应商复权、价格指数分红缺失、ETF折溢价与展期、静态行业/主题分类、历史指数方法变化、共用成分、滚动短窗系数误差和相关代理仍是限制。未来风险重建的改进只支持这些代理含有有用共同波动信息，不会补办真正新增样本外。','',
    '本轮没有新建可交易账户，故不虚构收益率、年化、波动、夏普、Alpha/Beta、最大回撤修复、换手或调仓频率；此前标准佣金万五最低5元、ETF印花税0、历史国债无风险利率的账户结果保持：[既有机制账户指标](../research_A_component_accounts_results/account_metrics.csv)。','',
    '## 对原A与收益机制的推进','',
    '原双因子的“剩余表现”确实还混有成长价值与部分商品周期共振。有色、能源的证据更接近可观察的经济风险；其他行业剩余不能因尚未解释就称作能力。A应被理解为相对于固定风险参照的趋势分数，而不是客观、唯一、已经独立的Alpha。','',
    '下一步应验证这些风险暴露在原策略持仓中的实际利润和回撤贡献，以及剔除行业自身成分后成长价值解释是否仍成立。新增风险代理是否值得用于选股，必须另做同池、同成本和新增样本验证；本轮不因风险重建更好就直接改成8因子策略。','',
    '![H的外部风险解释](H_external_risks.png)','',
    '[信号分解](signal_interpretation_summary.csv) · [未来风险跟踪](forward_risk_tracking_uncertainty.csv) · [全部行业](industry_risk_interpretation.csv) · [覆盖](coverage_summary.csv) · [缺历史原因](model_history_exclusions.csv) · [代理资料](proxy_inventory.csv) · [核验](checks.json)']
    (OUT/'H中的风格与跨资产风险.md').write_text('\n'.join(report),encoding='utf-8');print('REPORT',OUT/'H中的风格与跨资产风险.md')

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
