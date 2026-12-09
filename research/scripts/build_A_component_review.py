"""Meaning of fitted average drift and recent deviation, with all frozen cash controls."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_A_component_accounts_results';PREV=ROOT/'research/results/research_A_economic_mechanism_results'
RULES=['A持续排序','当前截距排序','截距外偏离排序','提前20日截距排序']

def table(df,pct=()):
    z=df.copy()
    for c in pct:z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.2%}')
    for c in z.select_dtypes('float').columns:z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.3f}')
    return z.to_markdown(index=False)

def main():
    metrics=pd.read_csv(OUT/'account_metrics.csv');nav=pd.read_parquet(OUT/'account_nav.parquet');trades=pd.read_parquet(OUT/'account_trades.parquet');f=pd.read_parquet(OUT/'component_features.parquet');d=pd.read_csv(OUT/'component_rank_diagnostics.csv',parse_dates=['entry']);targets=pd.read_parquet(OUT/'targets.parquet');bud=pd.read_csv(OUT/'frozen_budgets.csv',parse_dates=['entry']);goldcodes=set(pd.read_csv(ROOT/'research/results/research_extended_price_history_results/extended_gold_signals.csv').code)
    ts=targets.assign(asset=np.where(targets.code.isin(goldcodes),'gold','stock')).groupby(['pool','rule','entry','asset']).weight.sum().unstack(fill_value=0).reset_index().merge(bud,on=['pool','entry'],validate='many_to_one');assert np.allclose(ts.stock,ts.stock_budget) and np.allclose(ts.gold,ts.gold_budget);assert targets.signal.lt(targets.entry).all();assert np.allclose(trades.fee,np.maximum(5.,trades.amount*.0005));assert (ts.stock+ts.gold).le(1+1e-10).all()
    # Fill the required drawdown duration from the same NAV including initial10000.
    for (pool,rule,account),g in nav.groupby(['pool','rule','account']):
        v=np.r_[10000,g.sort_values('date').value];dd=v/np.maximum.accumulate(v)-1;t=int(dd.argmin());p=int(np.flatnonzero(v[:t+1]==v[:t+1].max())[-1]);metrics.loc[metrics.pool.eq(pool)&metrics.rule.eq(rule)&metrics.account.eq(account),'peak_to_trough_trading_days']=t-p
    metrics.to_csv(OUT/'account_metrics.csv',index=False,encoding='utf-8-sig');good=metrics[metrics.coverage.eq('complete')];windows=good[good.account.isin(['连续2020起','近五年','近三年','近一年','六月起'])];windows.to_csv(OUT/'window_comparison.csv',index=False)
    annual=good[good.account.str.fullmatch(r'\d{4}')].pivot(index=['pool','account'],columns='rule',values='net_return');annual.to_csv(OUT/'annual_cash_accounts.csv')
    # Fixed eligibility gates show how the original A screen changes the H/D mix.
    gate=[]
    for (pool,entry),z in f.groupby(['pool','entry']):
        hr=z.H.rank(pct=True);dr=z.D.rank(pct=True);current=z.A20.gt(z.A20.median());persistent=current&z.priorA20.gt(z.priorA20.median())
        for group,mask in [('全部行业',pd.Series(True,index=z.index)),('当前A前半',current),('双窗口合格',persistent)]:gate.append(dict(pool=pool,entry=entry,group=group,count=int(mask.sum()),H_percentile=hr[mask].mean(),D_percentile=dr[mask].mean()))
    pd.DataFrame(gate).to_csv(OUT/'persistence_gate_rank_diagnostics.csv',index=False);gs=pd.DataFrame(gate).groupby(['pool','group']).agg(months=('entry','size'),mean_count=('count','mean'),mean_H_percentile=('H_percentile','mean'),mean_D_percentile=('D_percentile','mean')).reset_index();gs.to_csv(OUT/'gate_summary.csv',index=False)
    d['state']=np.where(d.breadth.ge(.7),'高广度','低广度');diag=d[d.forward_complete].groupby(['pool','state','factor']).agg(months=('entry','size'),current_fit_IC=('IC_current_fitted','mean'),current_heldout_IC=('IC_current_held_out','mean'),next_return_IC=('IC_forward','mean'),next_residual_IC=('IC_forward_residual','mean'),H_rank_stability=('rank_stability_H','mean')).reset_index();diag.to_csv(OUT/'component_IC_summary.csv',index=False)
    quadrants=[]
    for (pool,entry),z in f[f.forward_complete].groupby(['pool','entry']):
        z=z.copy();z['quadrant']=np.where(z.H.gt(z.H.median()),'H高','H低')+np.where(z.D.gt(z.D.median()),'D高','D低')
        for q,g in z.groupby('quadrant'):quadrants.append(dict(pool=pool,entry=entry,state='高广度' if z.breadth.iloc[0]>=.7 else '低广度',quadrant=q,industries=len(g),gross=g.forward_return.mean(),residual=g.forward_residual.mean()))
    q=pd.DataFrame(quadrants);q.to_csv(OUT/'quadrant_monthly.csv',index=False);qs=q.groupby(['pool','state','quadrant']).agg(months=('entry','size'),mean_gross=('gross','mean'),mean_residual=('residual','mean')).reset_index();qs.to_csv(OUT/'quadrant_summary.csv',index=False)
    rng=np.random.default_rng(20261125);uncertainty=[]
    for pool in f.pool.unique():
        for account in ['连续2020起','近五年']:
            w=nav[nav.pool.eq(pool)&nav.account.eq(account)].pivot(index='date',columns='rule',values='value').sort_index();month=w.groupby(w.index.to_period('M')).last();month=month[month.index<pd.Period('2026-11')];r=np.log(month/month.shift()).dropna();N=len(r);starts=rng.integers(0,N,size=(5000,int(np.ceil(N/6))));idx=((starts[:,:,None]+np.arange(6))%N).reshape(5000,-1)[:,:N]
            for rule in RULES[1:]:
                y=(r[rule]-r['A持续排序']).to_numpy();boot=y[idx].mean(axis=1);lo,hi=np.quantile(boot,[.025,.975]);uncertainty.append(dict(pool=pool,account=account,comparison=rule+' minus A',full_months=N,mean_monthly_log_relative=y.mean(),ci025=lo,ci975=hi,block_months=6,selection_adjusted=False))
    pd.DataFrame(uncertainty).to_csv(OUT/'paired_net_return_uncertainty.csv',index=False)
    qu=[]
    for pool in q.pool.unique():
        for outcome in ['gross','residual']:
            w=q[q.pool.eq(pool)].pivot(index='entry',columns='quadrant',values=outcome).sort_index();N=len(w);states=q[q.pool.eq(pool)].groupby('entry').state.first().reindex(w.index).to_numpy();starts=rng.integers(0,N,size=(5000,int(np.ceil(N/6))));ix=((starts[:,:,None]+np.arange(6))%N).reshape(5000,-1)[:,:N]
            for other in ['H高D低','H低D高']:
                y=(w['H高D高']-w[other]).to_numpy()
                for state in ['高广度','低广度']:
                    mask=(states==state)&np.isfinite(y);take=mask[ix];den=take.sum(axis=1);boot=np.sum(np.nan_to_num(y)[ix]*take,axis=1)[den>0]/den[den>0];lo,hi=np.quantile(boot,[.025,.975]);qu.append(dict(pool=pool,state=state,outcome=outcome,comparison='H高D高 minus '+other,paired_months=int(mask.sum()),mean=np.nanmean(y[mask]),ci025=lo,ci975=hi,selection_adjusted=False))
    pd.DataFrame(qu).to_csv(OUT/'quadrant_paired_uncertainty.csv',index=False)
    targetbeta=targets[~targets.code.isin(goldcodes)].merge(f[['pool','entry','code','beta_market','beta_size']],on=['pool','entry','code'],validate='many_to_one');targetbeta['market_exposure']=targetbeta.weight*targetbeta.beta_market;targetbeta['spread_exposure']=targetbeta.weight*targetbeta.beta_size;beta=targetbeta.groupby(['pool','rule','entry'])[['weight','market_exposure','spread_exposure']].sum().reset_index();beta.to_csv(OUT/'target_factor_exposures.csv',index=False)
    gaps=pd.read_csv(OUT/'held_price_gaps.csv');gapunique=gaps[['date','code']].drop_duplicates();gapunique.to_csv(OUT/'unique_held_quote_gaps.csv',index=False)
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False;fig,axs=plt.subplots(2,2,figsize=(15,10),layout='constrained');colors={'A持续排序':'#af722f','当前截距排序':'#477a9d','截距外偏离排序':'#68966b','提前20日截距排序':'#979797'}
    z=gs[gs.pool.eq('动态全行业')].set_index('group').reindex(['全部行业','当前A前半','双窗口合格']);z[['mean_H_percentile','mean_D_percentile']].mul(100).rename(columns={'mean_H_percentile':'截距H的行业分位','mean_D_percentile':'偏离D的行业分位'}).plot.bar(ax=axs[0,0],rot=0,color=['#477a9d','#68966b']);axs[0,0].set_title('共享截距的双窗口门槛，改变了最终资格');axs[0,0].set_ylabel('逐月等权平均分位（%）');axs[0,0].legend(fontsize=8)
    for rule,c in colors.items():
        z=nav[nav.pool.eq('动态全行业')&nav.rule.eq(rule)&nav.account.eq('连续2020起')].sort_values('date');axs[0,1].plot(z.date,z.value/10000,label=rule,color=c,lw=1.3);v=np.r_[10000,z.value];dd=v/np.maximum.accumulate(v)-1;axs[1,0].plot(z.date,dd[1:]*100,label=rule,color=c,lw=1)
    axs[0,1].set_title('动态行业池：相同资金预算的扣费净值');axs[0,1].set_ylabel('初始1万元');axs[0,1].legend(fontsize=8);axs[1,0].set_title('同一连续账户回撤（%），含初始本金')
    annual.loc['动态全行业',RULES].mul(100).plot.bar(ax=axs[1,1],color=[colors[r] for r in RULES],rot=0);axs[1,1].set_title('每年独立1万元，2026截至11月13日');axs[1,1].set_ylabel('扣费净收益（%）');axs[1,1].legend(fontsize=7);axs[1,1].axhline(0,c='gray',lw=.7)
    fig.suptitle('A=拟合平均水平H＋近期偏离D｜机制对照，非现行策略替换｜历史探索非新增样本外');fig.savefig(OUT/'A_component_accounts.png',dpi=150);plt.close(fig)
    summary=windows[['pool','rule','account','net_return','sharpe','beta','max_drawdown','fees']]
    coverage=f.groupby('pool').agg(ETF=('code','nunique'),distinct_index_keys=('canonical_index','nunique'),signal_months=('entry','nunique'),observations=('code','size'),first_signal=('signal','min'),last_signal=('signal','max')).reset_index();counts=f.groupby(['pool','entry']).category.nunique();coverage['min_industries']=coverage.pool.map(counts.groupby('pool').min());coverage['max_industries']=coverage.pool.map(counts.groupby('pool').max());idx=f.groupby(['pool','entry']).canonical_index.nunique();coverage['min_indexes']=coverage.pool.map(idx.groupby('pool').min());coverage['max_indexes']=coverage.pool.map(idx.groupby('pool').max());coverage.to_csv(OUT/'coverage_summary.csv',index=False)
    report=['# A中的拟合平均水平与近期偏离是否各自有价值','',
    '本轮将A拆成两个可操作的评分部分，用同样股票、黄金和现金目标预算做72个新增现金账户，并保留24个A对照账户。结果没有支持“占信号变化最多的近期偏离可以单独替换A”，也没有支持“截距IC较好就能全面替换A”。不同年份和池子仍有反转，不改实盘或看板。','',
    '## 两个部分究竟是什么意思','',
    r'\[H_{i,t}=20\bar a_{i,t},\qquad D_{i,t}=A_{i,t}-H_{i,t},\qquad A_{i,t}=H_{i,t}+D_{i,t}.\]','',
    r'\[\hat a_{i,L,t}=\bar r_{i,L,t}-\hat\beta_{m,i,L,t}\bar m_{L,t}-\hat\beta_{s,i,L,t}\bar s_{L,t},\qquad\bar a_{i,t}=\tfrac12(\hat a_{i,252,t}+\hat a_{i,60,t}).\]','',
    'r为行业ETF复权简单日收益，m为沪深300ETF日收益，s为中证500ETF减沪深300ETF的日收益；上横线是在相应拟合窗口的均值，252/60回归最少有效样本仍为200/50。H是这两个代理解释之外的拟合平均日回报水平乘20；D是最近20日A相对于该平均水平的超出或不足，包含上一轮的近期回归误差之和与复利差异，**不是单独的回归误差和**。这样保留原A的端点复利定义，不因少数停牌缺日而改变候选池。','',
    'H较高可以来自遗漏的行业风险、较长一段相对强势、模型偏差或抽样误差，不能直接叫企业质量、基本面价值或未来预期收益。D较高意味着近期强于这个拟合水平，不是H的数学导数，也不能直接叫基本面加速。两者都随滚动估计变化，互相关联，不是独立市场基。','',
    '信号回归沿用原策略的原始日收益定义，因此其截距与绩效表中采用无风险超额收益计算的Jensen Alpha不同，不能混用。绩效表的无风险利率仍使用滞后已知的中国1年国债历史收益率。','',
    '## 原规则可能已经在隐性筛选较慢的强势','',
    r'\[A^{current}_{i,t}=H_{i,t}+D^{current}_{i,t},\qquad A^{prior|t}_{i,t}=H_{i,t}+D^{prior|t}_{i,t}.\]','',
    '两个20日窗口共享同一个当前模型截距H。H高，会同时帮助两个评分越过各自行业中位数；只有当前D突然高，则可能被前窗挡住。这是持仓筛选的非线性结构：上一轮约78%的A数值变化来自近期偏离，不能推出最终持仓、风险或利润也有78%来自它。','',
    table(gs,['mean_H_percentile','mean_D_percentile']),'',
    '动态池当前A前半行业的H平均处于约65分位，双窗口合格者约76分位；D平均分位则由约75降至71。这个描述与“持续性门槛更偏向较高H”相容，但并非单独门槛的因果收益证明。池内分位用rank/n，全体平均略高于50%是有限样本排名定义所致。均值按信号月等权，不因后期行业多就自动获得更多权重。','',
    '## 三个冻结对照与旧A控制','',
    '当前截距排序：分数用H；截距外偏离排序：当前用D=A−H，前窗用priorA−H；提前20日截距排序：用H_pre=20×截至t−20交易日的平均拟合截距，最近20日未参与该次模型估计。三个均只与完整A持续排序对照，没有搜索组合权重、回看期或新广度门槛。','',
    '截距在同一拟合模型的两个窗口均为同一个数，所以其两次中位数检查数学上重复，相当于从截距前半行业按H取高分；提前20日截距也如此。这不是两次独立确认。偏离与A仍要求前后窗口都高于各自中位数。筛选结构的差别来自分量定义，因此账户结果不是“只删一项、其余持仓完全相同”的线性收益分摊。','',
    '所有模型不足五只均按原低波顺序补足，股票部分统一30/25/20/15/10%。当月股票总预算、黄金代表及权重、现金预算、交易日期完全冻结为上一轮广池趋势预算候选，固定11类池也不另算预算。当前对照在所有广度状态使用各自排序，**不是原S001整套策略重放**；原S001低广度本来选低波。相同资金预算不保证Beta、波动、换手或整手后的实际仓位相同。','',
    '## 真实现金账户结果','',table(summary,['net_return','max_drawdown']),'',
    '动态池近五年A50.85%、H28.74%、D8.30%、提前截距9.87%。但近一年H10.70%好于A6.67%；固定11类近五年A3.66%、H−3.64%、D−4.51%、提前截距1.51%。没有哪一项在全部时间和池子里都胜出。不能据少数窗口将截距或提前截距替换原A。','',
    '### 逐年独立账户','',table(annual.reset_index(),RULES),'',
    '年度账户各自从1万元零持仓开始，不是连续账户切片，也不能机械相乘复原长账户。2020年的高收益对连续结果影响很大，2022及2024等失败年份都保留。2010档因行业池/模型历史不足明确标注，2020连续结果不能冒充2010结果。','',
    '## 分数稳定不等于能预测下一期','',table(diag),'',
    'current_fit_IC是分数与当前A的排名相关，包含拟合关系；current_heldout_IC是分数与最近20日、用t−20模型Beta计算的剩余涨幅的关系；只有H_pre在计算该最近20日涨幅前就已固定。H、D和A都用到最近信息，对它们这列不能叫真正提前预测。next_return_IC/next_residual_IC才是相同下次持有期的后续排名关系。模型层面的预留20日不等于整个研究获得了新样本外。','',
    'H与提前20日H的行业排名相关约0.64—0.73，但两个模型的252/60日拟合窗大量重叠，这种稳定性部分是机械的，不是长期能力证明。较高平均IC也没有必然转化为更高净收益：选择边界、极端行情、目标预算、风险暴露、换手与整手都影响账户路径。','',
    '### 两个分量的组合，在不同广度下有什么不同','',table(qs,['mean_gross','mean_residual']),'',
    'H高/低和D高/低均按当期池内中位数分组，不代表绝对收益为正或负。每个分组先对行业等权算下一完整持有期涨幅，再对月份等权；未扣费、未乘股票预算，是描述性诊断，不是四个新策略。缺分组不补零，固定池高广度有两类仅23期；配对比较仅使用两类同时存在的月份。','',
    table(pd.DataFrame(qu)[lambda z:z.pool.eq('动态全行业')],['mean','ci025','ci975']),'',
    '动态池高广度H高D高组的下期毛均值约3.79%，H高D低约2.31%；低广度H高D高却约−0.63%，并不构成避风港。这与“平均相对水平和近期偏离的意义随市场状态变化”相容，但组间行业Beta和行业身份不同；6个月分块区间未校正多重探索，不能直接当成因果机制或交易信号。','',
    table(pd.DataFrame(uncertainty),['mean_monthly_log_relative','ci025','ci975']),'',
    '配对月度对数相对收益，统一删除首月和未完的2026年11月；6个月循环分块5000次。区间是平均月度差，不是总收益区间，未校正此前多次探索、池选择和本轮新假说。全部比较保留，不以某一个显著结果决定规则。','',
    '## 覆盖与执行核验','',table(coverage),'',
    '沿用1870目录、1848行情文件、673个可分类行业候选的历史资格审计；动态代表71只、逐期11—28类，固定2020初11类24只代表，83个信号、82个完整持有期。分类为静态行业/主题代理，并非真实历史官方分类或独立不重叠行业。主仓库冻结截止2026-11-13，没有声称更新到当前日期；更多旧数据和重复窗口不算新增独立样本外。','',
    f'新增72个账户、24个旧A控制。A控制在两个池的近一年窗口逐日重新执行并与旧档案完全一致后复用。标准每笔佣金万五最低5元、ETF印花税0、100份取整，闲置现金不计息，期末不虚构卖出。新控制持有日缺报价共{len(gaps)}行（重复账户计），涉及{len(gapunique)}个不同代码日期，已逐条保存并用此前价格暂估；实际交易均有真实正价格和成交量。','',
    '新涉及的512760在2020-09-09每份拆为2份，2020-09-10恢复交易，按发行人公告在首个复牌报价日调整研究账户份额；供应商adj_factor约2.095不能当法定份额比使用。此前核实的512690、512070和其他拆分亦保留。只补充研究进程字典，未覆盖原实盘档案。[国泰基金拆分结果公告](https://pdf.dfcfw.com/pdf/H2_AN202009101409976493_1.pdf)。','',
    '完整account_metrics.csv含净收益、自然日年化、日波动年化、使用历史国债收益率的夏普、基准超额收益回归的Alpha/Beta、最大回撤峰谷和修复/未修复观察时间、换手与调仓频率。初始1万元纳入回撤高点；新增峰至谷交易日数由同一净值计算。成交额换手、首建仓排除后的调仓次数、现金非负及逐日盈亏一致按原账本执行。每个模型的目标Beta暴露另表，不把原始截距当最终绩效Alpha。','',
    '## 对A含义的推进','',
    'A并不只是一次短期异常，也不是纯粹长期截距：它把模型内较慢的平均相对表现与近期偏离相加，再由两个共享慢项的窗口筛选。近期偏离单用表现较弱，而截距单用也没有全面改善，提示原规则的组合结构值得保留研究；尚不能证明两个部分构成可持续的独立溢价或理论最优搭配。','',
    '下一步解释应先关注：在什么行业和市场阶段，较好的历史相对水平会延续、而近期偏离会回吐；以及收益是否来自遗漏的行业/产业风险。无需立刻为H和D搜索最佳配比。原策略低广度问题仍主要涉及低波分支与市场风险预算，不能靠替换A一个分数解释全部弱市亏损。当前结果不触发实盘或看板修改。','',
    '![A分量账户与筛选机制](A_component_accounts.png)','',
    '[完整指标](account_metrics.csv) · [逐年账户](annual_cash_accounts.csv) · [配对区间](paired_net_return_uncertainty.csv) · [模型与后续排名](component_IC_summary.csv) · [目标风格暴露](target_factor_exposures.csv) · [停牌估值记录](held_price_gaps.csv) · [核验](checks.json)']
    (OUT/'A的平均水平与近期偏离账户检验.md').write_text('\n'.join(report),encoding='utf-8')
    checks=json.loads((OUT/'checks.json').read_text(encoding='utf-8'));checks.update(stock_and_gold_budgets_equal=True,fees_match_policy=True,signals_before_execution=True,no_leverage=True);(OUT/'checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8');print('REPORT',OUT/'A的平均水平与近期偏离账户检验.md');print('TOTAL_COMPLETE_ACCOUNTS',len(good))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
