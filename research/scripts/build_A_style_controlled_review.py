"""Interpret frozen style-control experiments, retaining failures and all account metrics."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_A_style_controlled_selection_results';STORE=ROOT/'data/etf_full_history_2010'
RULES=['原A','三因子A','截面去风格A']

def table(d,pct=()):
    x=d.copy()
    for c in pct:
        if c in x:x[c]=x[c].map(lambda v:'—' if pd.isna(v) else f'{v:.2%}')
    for c in x.select_dtypes('float'):x[c]=x[c].map(lambda v:'—' if pd.isna(v) else f'{v:.3f}')
    return x.to_markdown(index=False)

def main():
    f=pd.read_parquet(OUT/'features.parquet');m=pd.read_csv(OUT/'account_metrics.csv');nav=pd.read_parquet(OUT/'account_nav.parquet');trades=pd.read_parquet(OUT/'account_trades.parquet');target=pd.read_parquet(OUT/'targets.parquet');coverage=pd.read_csv(OUT/'monthly_coverage.csv');ex=pd.read_csv(OUT/'target_exposures.csv');gross=pd.read_csv(OUT/'gross_monthly_controls.csv');null=pd.read_parquet(OUT/'permutation_distribution.parquet');monthly=pd.read_csv(OUT/'gross_monthly_returns.csv',parse_dates=['entry','stop']);checks=json.loads((OUT/'checks.json').read_text(encoding='utf-8'))
    assert checks['legacy_corrected_targets_identical'] and checks['low_breadth_targets_identical']
    assert np.allclose(trades.fee,np.maximum(5,trades.amount*.0005));assert target.signal.lt(target.entry).all()
    assert np.allclose(target.groupby(['pool','rule','entry']).weight.sum(),1.)
    for (pool,rule,account),g in nav.groupby(['pool','rule','account']):
        v=np.r_[10000,g.sort_values('date').value];dd=v/np.maximum.accumulate(v)-1;t=int(dd.argmin());p=int(np.flatnonzero(v[:t+1]==v[:t+1].max())[-1]);m.loc[m.pool.eq(pool)&m.rule.eq(rule)&m.account.eq(account),'peak_to_trough_trading_days']=t-p
    m.to_csv(OUT/'account_metrics.csv',index=False)
    permutations=[]
    for (pool,method),g in null.groupby(['pool','method']):
        actual=gross[gross.pool.eq(pool)&gross.rule.eq('原A')].gross_return.iloc[0];a=g.gross_return.to_numpy()
        permutations.append(dict(pool=pool,method=method,trials=len(a),actual_gross_return=actual,random_median=np.median(a),random_q025=np.quantile(a,.025),random_q975=np.quantile(a,.975),actual_percentile=np.mean(a<actual),upper_tail_p=(1+(a>=actual).sum())/(len(a)+1)))
    perms=pd.DataFrame(permutations);perms.to_csv(OUT/'permutation_summary.csv',index=False)
    # Paired 6-month circular block uncertainty on complete-month gross differences.
    rng=np.random.default_rng(20261125);uncertainty=[]
    for pool,g in monthly[monthly.entry.dt.to_period('M').ne(pd.Period('2026-11'))].groupby('pool'):
        z=g.pivot(index='entry',columns='rule',values='gross_return').sort_index();state=g.groupby('entry').breadth.first().reindex(z.index).to_numpy()>=.7;N=len(z);starts=rng.integers(0,N,size=(5000,int(np.ceil(N/6))));ids=((starts[:,:,None]+np.arange(6))%N).reshape(5000,-1)[:,:N]
        for rule in RULES[1:]:
            delta=(z[rule]-z['原A']).to_numpy()
            for label,mask in [('全部月份',np.ones(N,bool)),('高广度',state)]:
                take=mask[ids];den=take.sum(axis=1);boot=(delta[ids]*take).sum(axis=1)[den>0]/den[den>0];lo,hi=np.quantile(boot,[.025,.975]);uncertainty.append(dict(pool=pool,rule=rule,state=label,months=int(mask.sum()),mean_gross_difference=delta[mask].mean(),ci025=lo,ci975=hi,search_adjusted=False))
    ci=pd.DataFrame(uncertainty);ci.to_csv(OUT/'paired_monthly_gross_uncertainty.csv',index=False)
    # Explain replacement decisions using identical ex-ante three-factor slopes.
    codes=sorted(set(f.code)|{'510300.SH','510500.SH'})
    raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet',columns=['date','ts_code','adj_close']) for c in codes]);px=raw.drop_duplicates(['date','ts_code'],keep='last').pivot(index='date',columns='ts_code',values='adj_close')
    styles={c:pd.read_parquet(ROOT/f'data/A_macro_proxy_20261113/{c}.parquet').set_index('date').close for c in ['000918','000919']};swaps=[]
    for (pool,entry),z in f.groupby(['pool','entry']):
        stops=monthly[monthly.pool.eq(pool)&monthly.entry.eq(entry)].stop.unique();assert len(stops)==1;stop=pd.Timestamp(stops[0]);tt=target[target.pool.eq(pool)&target.entry.eq(entry)];w0=tt[tt.rule.eq('原A')].set_index('code').weight.reindex(z.code,fill_value=0).to_numpy();R=px.loc[stop,z.code].to_numpy()/px.loc[entry,z.code].to_numpy()-1
        M=px.at[stop,'510300.SH']/px.at[entry,'510300.SH']-1;S=px.at[stop,'510500.SH']/px.at[entry,'510500.SH']-1-M;G=styles['000918'].at[stop]/styles['000918'].at[entry]-styles['000919'].at[stop]/styles['000919'].at[entry]
        for rule in RULES[1:]:
            w=tt[tt.rule.eq(rule)].set_index('code').weight.reindex(z.code,fill_value=0).to_numpy();dw=w-w0;delta=dw*R;cm=dw*z.beta_market3.to_numpy()*M;cs=dw*z.beta_spread3.to_numpy()*S;cg=dw*z.beta_growth.to_numpy()*G
            for k in np.flatnonzero(dw):
                row=z.iloc[k];swaps.append(dict(pool=pool,entry=entry,rule=rule,code=row.code,category=row.category,weight_change=dw[k],gross_difference=delta[k],market_difference=cm[k],spread_difference=cs[k],growth_difference=cg[k],residual_difference=delta[k]-cm[k]-cs[k]-cg[k]))
    swaps=pd.DataFrame(swaps);swaps.to_csv(OUT/'candidate_minus_original_sector_choices.csv',index=False)
    sums=swaps.groupby(['pool','rule'])[['gross_difference','market_difference','spread_difference','growth_difference','residual_difference']].sum().reset_index();sums.to_csv(OUT/'gross_choice_difference_bridge.csv',index=False)
    assert np.allclose(sums.gross_difference,sums[['market_difference','spread_difference','growth_difference','residual_difference']].sum(axis=1))
    sc=swaps.groupby(['pool','rule','category']).gross_difference.sum().reset_index();sc.to_csv(OUT/'industry_choice_difference.csv',index=False)
    windows=m[m.account.isin(['2010请求','连续2020起','近五年','近三年','近一年','六月起'])];windows.to_csv(OUT/'window_comparison.csv',index=False)
    ann=m[m.account.str.fullmatch(r'\d{4}')].pivot(index=['pool','account'],columns='rule',values='net_return');ann.to_csv(OUT/'annual_independent_accounts.csv')
    cover=[]
    for pool,z in f.groupby('pool'):
        c=coverage[coverage.pool.eq(pool)];cover.append(dict(pool=pool,ETF=z.code.nunique(),indices=z.canonical_index.nunique(),industries=z.category.nunique(),monthly_signals=z.entry.nunique(),observations=len(z),min_pool=c.ETF.min(),max_pool=c.ETF.max(),high_breadth_months=int(c.breadth.ge(.7).sum()),first_entry=str(z.entry.min().date()),last_entry=str(z.entry.max().date())))
    cover=pd.DataFrame(cover);cover.to_csv(OUT/'coverage_summary.csv',index=False)
    exsum=ex[ex.breadth.ge(.7)].groupby(['pool','rule']).agg(high_months=('entry','size'),mean_growth_exposure=('beta_growth_target','mean'),mean_market_exposure=('beta_market3_target','mean'),mean_signal_growth_corr=('signal_growth_corr','mean')).reset_index();exsum.to_csv(OUT/'high_breadth_exposure_summary.csv',index=False)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    fig,axes=plt.subplots(2,2,figsize=(15,10),layout='constrained');colors=['#245a88','#cf7940','#4c9471']
    for ax,pool in zip(axes[0],['动态全行业','2020初固定11类']):
        for rule,color in zip(RULES,colors):
            g=nav[nav.pool.eq(pool)&nav.rule.eq(rule)&nav.account.eq('连续2020起')].sort_values('date');ax.plot(g.date,g.value,label=rule,color=color)
        ax.set(title=pool+'：扣费现金账户',ylabel='账户净值（元）');ax.legend();ax.grid(alpha=.15)
    a=ann.loc['动态全行业'];xx=np.arange(len(a))
    for k,(rule,color) in enumerate(zip(RULES,colors)):axes[1,0].bar(xx+(k-1)*.24,a[rule]*100,.24,label=rule,color=color)
    axes[1,0].set(xticks=xx,xticklabels=a.index,title='动态池：每年独立投入1万元',ylabel='扣费净收益（%）');axes[1,0].axhline(0,color='black',lw=.6)
    n=null[null.pool.eq('动态全行业')]
    for method,color in [('全池置换','#8babc4'),('成长载荷分层置换','#d9b489')]:axes[1,1].hist(n[n.method.eq(method)].gross_return*100,bins=45,alpha=.55,label=method,color=color)
    actual=perms[perms.pool.eq('动态全行业')].actual_gross_return.iloc[0];axes[1,1].axvline(actual*100,color='black',label='原A实际排序');axes[1,1].set(title='排序置换：理想化毛收益诊断',xlabel='累计毛收益（%）；不含佣金、整手',ylabel='次数');axes[1,1].legend(fontsize=8)
    fig.suptitle('控制风格能否改善A？同池、同广度、同费用；2020年至2026-11-13\n两种候选均为历史探索，未修改实盘；2026年仅截至11月13日',fontsize=14);fig.savefig(OUT/'A_style_controlled_selection.png',dpi=150);plt.close(fig)
    pct=['net_return','cagr','volatility','alpha','max_drawdown']
    w=windows[windows.coverage.eq('complete')][['pool','rule','account','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','turnover','rebalance_days','fees']]
    text=r'''# A的风格信息与模型改良：两种候选、同池置换及完整现金回测

研究日期：2026-11-25。冻结行情截止2026-11-13；未声称更新至今天。本轮保持原广度、权重、执行与费用，只改高广度分支的A定义，未修改实盘和看板。

## 本轮发现与决策

两种候选都没有形成足够稳定的改良，不替换原模型。动态池原A近五年53.17%、近三年69.75%、近一年12.50%；三因子A为47.00%、75.46%、5.58%；截面去风格A为36.40%、47.12%、1.88%。三因子在近三年局部改善，却在近一年及2026年明显落后；固定11类也不支持持续提升。完整的配对毛收益差区间均跨零，不能断言三因子真实期望收益必然更低，也不能把局部改善说成稳健优势。

置换提供了另一面证据：动态池在成长载荷三分组内打乱A配对排序后，仅约0.1%的随机路径不低于原A；固定11类约2.4%。这说明在当前粗略风格控制下，A仍可能包含额外排序信息，不能仅凭风格归因就判它无用。历史反复研究与行业身份尚未排除，因此不将这两个p值解释为发现新因子的正式显著性。

新增风险变量未必降低组合风险。动态池高广度目标组合的平均成长价值载荷从原A的+0.159降到三因子A的−0.008，但市场载荷反而从0.976升到1.026；截面去风格A也升到1.012。原信号、行业成分和风险相关，剥离一维风格可能换来另一维风险，不能把信号“更纯”当作组合“更安全”。这些是本轮分类纠正池的高广度目标载荷，不是上轮原720账户全部持有日的均值。

2026年6月至11月的六个调仓信号广度均低于70%，因此三个版本六月独立账户完全相同，动态池净收益−4.45%，固定池−6.02%。这是结构性结论：A在这段时间不负责行业选择，只改A无法救低波分支。模型下一步应分开研究高广度排序的置信度与低广度组合风险，而不是继续盲目给A加因子。

## 一、先区分研究问题

上轮发现原账户收益混有成长—价值暴露。这不意味着风格暴露没有价值，也不意味着扣掉更多因子就会改善选行业。本轮分别回答：原A在相近风格中是否仍有排序信息？去掉风格行情或风格载荷相关性，现金账户会不会更好？

**本轮主基线是全目录分类纠正版研究池，不是上轮原720账户。** 主基线与既有全目录原配置目标逐项一致，不能把这两个池子的收益差当成模型改进。另用2020年初已可得的固定11类行业对照，避免只看新品种扩容后的获利。

## 二、范围、资格与限制

起点目录1,870只，其中1,848只有历史行情、673只为行业分类候选，沿用此前完整资格及去重审计。按历史每月可见流动性选择行业代表，同一行业不将多只同指数产品当成独立观察；固定池是固定行业类别而非事后固定ETF代码。风格指数000918/000919从2010年起有日线。

{COVER}

全部2833个行业时点使用同样的原有历史资格，三因子模型没有造成行业样本剔除；共同最少长窗{LONG}天、短窗{SHORT}天。当前模型用于原先20日及前一20日窗口，与原A的“用当前系数重述前窗”一致。逐月ETF、指数键、行业数及广度见monthly_coverage.csv，ETF与行业时点不是独立样本数。

本轮为了同池机制比较，冻结2020—2026共同样本；2010请求档仍列数据不足：早期不具备完整的同定义行业代表及回归预热，不能用后来的ETF回填。此前2019起的完整目录研究与更早受限历史保留，本轮不将它们改称新增样本外。没有下载新成分权重，本轮不属于成分股级Barra归因。

## 三、公式：两种不同的“控制风格”

信号日t，股票ETF日收益r、市场m=r300、第二因子s=r500−r300，新增g=r300成长−r300价值。分别用252/60日带截距OLS，要求200/50个有效观测，系数取平均。

$$r_{i,d}=a_{i,t}+b_{m,i,t}m_d+b_{s,i,t}s_d+b_{g,i,t}g_d+\varepsilon_{i,d}.$$

### 候选一：三因子A——剥离过去实际发生的风格行情

$$A^{(3)}_{i,t}=R_{i,t}^{20}-\bar b_{m,i,t}R_{300,t}^{20}-\bar b_{s,i,t}(R_{500,t}^{20}-R_{300,t}^{20})-\bar b_{g,i,t}(R_{成长,t}^{20}-R_{价值,t}^{20}).$$

R为对应20个交易日的累计简单收益，风格差是两条累计收益相减，原双因子回归系数也重新估计。前窗A3换为此前20个交易日的累计收益，但仍使用当前信号日已经估计好的系数，不使用未来值。原A2不减截距，A3也不减。

### 候选二：截面去风格A——让得分不再线性偏好某种风格载荷

每个池、每个信号日，对所有当时合格的行业分别回归：

$$A^{(2)}_{i,t}=c_t+\gamma_t\bar b_{g,i,t}+u_{i,t},\qquad A^{\perp}_{i,t}=u_{i,t}.$$

前窗原A2也分别对同一组当前成长价值载荷回归，取自己的残差作为前窗得分。截面带截距OLS使所有行业得分与成长价值载荷线性正交，但**不保证选出的五只长仓组合风格暴露为零**，也不保证移除了非线性风格、行业身份及其他混杂。

## 四、如何交易与如何防止偷换问题

三组都使用原先的B20广度、70%切换线、20日低波及月末信号。高广度：当前与前一窗口得分均高于当时截面中位数，按当前得分从高到低取五只，不足从低波补齐，权重30/25/20/15/10%。低广度：同样的原五只低波各20%，不改任何目标。低广度月目标逐项相同已经验证；实际份额可能因之前累计财富不同而不同。

次月第一交易日收盘成交，1万元独立开始，100份取整，双边佣金万五/每笔最低5元，股票ETF印花税0。起点不是调仓日则等下一计划日，现金不计息，期末不强制清仓。每日分红、拆分和现金账本闭合；各窗口及每年分别独立重置本金，不继承之前仓位。月度目标与下一收盘交易之间仍有不可避免的执行延迟。

新候选入选过510230，核验其2020年8月14日1:5拆分、8月17日恢复交易；仅在研究进程中按真实份额处理，未改实盘源文件。基金公司确认的比例与行情复权因子跳变不同，不能用后者猜测份额。证据见[上交所公告](https://www.sse.com.cn/disclosure/fund/announcement/c/2020-08-05/510230_20200805_1.pdf)及additional_corporate_action.json。停牌持有日沿用最近市价估值，不伪造可成交价格；缺行情持有日记录数{GAPS}，详见held_price_gaps.csv。

## 五、原A只是风格吗？条件置换检验

每月将当前和前窗A作为配对整体随机换给其他行业，保留双窗关系、分支、可选池及五档权重，低广度完全不变。每种池分别做3000条随机路径，再增加“仅在当月成长价值Beta三分位组内换分数”的较严格对照。分组只用信号日Beta，不用未来收益；三分组只是粗略控制，并未精确匹配组合Beta、行业或其他风险。

为运行足够置换，此检验使用次月首收盘至下月首收盘的复权累计收益，月初目标权重、月内不再平衡、可交易份额视为连续；最后一个月仅到统一截止日。**没有整手与佣金，不是现金账户收益。** 上尾p=(1+随机路径不低于原A的次数)/(3000+1)，只刻画给定本次历史和置换设计下的相对位置，不是校正长期反复研究后的显著性。

{PERM}

两种池中，原A在成长风格分层置换中仍处于较高分位，提示它不仅是简单的成长价值Beta标签。但这不能排除剩余行业身份、其他风险、数据探索选择及少数特殊月份的贡献。3000次置换没有创造3000个独立市场历史。

## 六、真实扣费账户：所有窗口与失败年份

{WINDOWS}

2010档：{INSUFFICIENT}。完整逐年独立账户如下，2026年至11月13日：

{ANNUAL}

完整收益率、年化、波动、夏普、Alpha、Beta、最大回撤、峰谷与修复日、峰至谷/谷至修复/峰至修复交易日、未修复观察期、换手、调仓日数、订单和费用均在account_metrics.csv。Alpha与夏普使用当时可知的历史1年期中国国债利率，国债序列允许适当滞后；不是零无风险利率。基准为510300的日超额收益，Alpha为日截距×252，与行业A回归截距不是同一个概念。

## 七、改动收益究竟来自哪里？

以下是每月理想化毛组合“候选减原A”的逐行业权重替换贡献，使用同样事前估计三因子斜率分解。令\(\Delta w_i=w_i^{候选}-w_i^{原A}\)，则：

$$\Delta R=\sum_i\Delta w_iR_i=\sum_i\Delta w_i\bar b_{m,i}R_{300}+\sum_i\Delta w_i\bar b_{s,i}(R_{500}-R_{300})+\sum_i\Delta w_i\bar b_{g,i}(R_{成长}-R_{价值})+U.$$

{BRIDGE}

表中是各月简单收益差相加，**不是多年复利收益差，也不是扣费现金利润**；剩余U依然不是纯Alpha。逐行业、逐月细节见candidate_minus_original_sector_choices.csv及industry_choice_difference.csv。不能把新模型名字当作收益机制，要核对它究竟增加了哪种风险与哪些行业。

高广度目标组合的风格与市场载荷如下：

{EXPOSURE}

按完整自然月作配对，采用6月循环时间分块、5000次重采样，估计平均月毛收益差的不确定范围；11月不足整月剔除。区间未校正长期研究中的多重尝试，仅作为本轮误差量级，不是收益保证：

{CI}

## 八、如何使用这轮结果

不按某一段最高收益替换原A。候选至少应同时经得住动态池、固定行业池、不同窗口及2022—2023弱市检查。即使某个高广度A改写局部改善，也不能宣称解决低广度避险，因为那一分支没有改变。若两种净化都不能稳健改善，应保留原模型，并把下一步放在组合风险预算和信号可靠性，而不是继续无上限增加回归因子。

这轮模型复杂度增加得很有限：一个额外经济含义明确的风险因子，或一次截面正交。未根据回测挑强度、门槛或混合比例；所有候选及失败结果均保留。实际改动仍需真正后续数据验证，不把旧历史反复验证称样本外。

![风格控制模型、逐年现金账户与置换分布](A_style_controlled_selection.png)
'''
    text=text.replace('{COVER}',table(cover)).replace('{LONG}',str(int(f.long_n.min()))).replace('{SHORT}',str(int(f.short_n.min()))).replace('{GAPS}',str(checks['held_price_gaps'])).replace('{PERM}',table(perms,['actual_gross_return','random_median','random_q025','random_q975','actual_percentile'])).replace('{WINDOWS}',table(w,pct)).replace('{INSUFFICIENT}','共同可比行业历史与预热不足，未虚构账户').replace('{ANNUAL}',table(ann.reset_index(),RULES)).replace('{BRIDGE}',table(sums,['gross_difference','market_difference','spread_difference','growth_difference','residual_difference'])).replace('{EXPOSURE}',table(exsum)).replace('{CI}',table(ci,['mean_gross_difference','ci025','ci975']))
    (OUT/'A的风格控制与模型改良检验.md').write_text(text,encoding='utf-8')
    assert '{WINDOWS}' not in text and '{CI}' not in text
    print('REVIEW_READY',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
