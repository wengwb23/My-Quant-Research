"""Audited report of disjoint A components and weekly state-dependent execution."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from research_fast_slow_A import OUT,ROOT,STORE,EXT,END,BASE,LIVE,FULL,CAPITALS,DUAL,CONTROL,EXIT,TWO,BAND,RESIDUAL,RULES

def table(d):
    x=d.copy()
    pct=['net_return','cagr','volatility','alpha','max_drawdown','net_increment','versus_price_exit','versus_residual_exit','mean5','mean20','excess5','excess20','positive20','date_equal_mean20','spread','lower','upper']
    for c in pct:
        if c in x:x[c]=x[c].map(lambda a:'—' if pd.isna(a) else f'{a:.2%}')
    for c in x.select_dtypes('float'):x[c]=x[c].map(lambda a:'—' if pd.isna(a) else f'{a:.3f}')
    return x.rename(columns={'pool':'历史池','capital':'本金元','rule':'方案','account':'独立账户','fee_case':'费用情景','net_return':'净收益','cagr':'年化收益','volatility':'年化波动','sharpe':'夏普','alpha':'年化Alpha','beta':'Beta','max_drawdown':'最大回撤','turnover':'单边换手倍数','rebalance_days':'期间调仓日数','fees':'佣金元','net_increment':'相对月频增量','versus_price_exit':'相对价格退出增量','period':'信号区间','state':'状态','regime':'广度环境','mean5':'未来5日均收益','mean20':'未来20日均收益','excess20':'未来20日对大盘差','positive20':'未来20日上涨比例','date_equal_mean20':'日期等权20日均收益','spread':'快强减快弱收益差','lower':'条件下界','upper':'条件上界','slow':'中期状态','horizon':'前瞻交易日','block_weeks':'重采样块周数','paired_valid_weeks':'同周有效配对数'}).to_markdown(index=False)

def main():
    m=pd.read_csv(OUT/'account_metrics.csv');n=pd.read_parquet(OUT/'nav.parquet');tr=pd.read_parquet(OUT/'trades.parquet')
    tr['weekly_action']=pd.Series(np.where(tr.weekly_action.notna(),tr.weekly_action,tr.early_exit),index=tr.index).eq(True) if 'weekly_action' in tr else tr.early_exit.eq(True)
    tr['early_exit']=tr.weekly_action&tr.side.eq('sell')
    tr.to_parquet(OUT/'trades.parquet',index=False)
    good=m[m.coverage.eq('complete')].copy();keys=['pool','capital','account','fee_case']
    b=good[good.rule.eq(BASE)][keys+['net_return','final']].rename(columns={'net_return':'base_return','final':'base_final'})
    paired=good.merge(b,on=keys,validate='many_to_one');paired['net_increment']=paired.net_return-paired.base_return
    p=good[good.rule.eq(CONTROL)][keys+['net_return']].rename(columns={'net_return':'price_exit_return'})
    paired=paired.merge(p,on=keys,validate='many_to_one');paired['versus_price_exit']=paired.net_return-paired.price_exit_return
    p=good[good.rule.eq(RESIDUAL)][keys+['net_return']].rename(columns={'net_return':'residual_exit_return'})
    paired=paired.merge(p,on=keys,validate='many_to_one');paired['versus_residual_exit']=paired.net_return-paired.residual_exit_return
    paired.to_csv(OUT/'paired_comparisons.csv',index=False)
    checks=json.loads((OUT/'checks.json').read_text(encoding='utf-8'));verified=0
    for tags,g in n.groupby(keys+['rule']):
        row=good
        for k,v in zip(keys+['rule'],tags):row=row[row[k].eq(v)]
        assert len(row)==1 and np.isclose(g.value.iloc[-1],row.final.iloc[0],atol=1e-6)
        verified+=1
    checks['curve_final_accounts_verified']=verified
    # An unchanged all-cash start cannot be claimed as new industry opportunity capture.
    june=n[n.account.eq('2026六月起')]
    assert np.allclose(june.value,june.capital)
    checks['june_all_cash_paths_exact']=True
    act=pd.read_csv(OUT/'weekly_actions.csv',parse_dates=['signal','entry'])
    f=pd.read_parquet(OUT/'weekly_components.parquet')
    coverage=json.loads((OUT/'component_coverage.json').read_text(encoding='utf-8'))
    state=pd.read_csv(OUT/'component_state_summary.csv')
    intervals=pd.read_csv(OUT/'paired_block_intervals.csv')
    selected_state=pd.read_csv(OUT/'selected_component_state_summary.csv')
    selected_ci=pd.read_csv(OUT/'selected_paired_block_intervals.csv')
    sc=pd.read_csv(OUT/'selected_within_week_spreads.csv',parse_dates=['signal'])
    sc=sc[sc.regime.eq('全部')&sc.slow.eq('慢弱')&sc.horizon.eq(20)&sc.signal.dt.year.le(2025)&sc.spread.notna()].copy()
    sc['year']=sc.signal.dt.year
    yc=sc.groupby('year').spread.agg(['count','mean']).reset_index().rename(columns={'mean':'spread','count':'paired_valid_weeks'})
    yc=yc.set_index('year').reindex(range(2018,2026)).reset_index()
    yc['paired_valid_weeks']=yc.paired_valid_weeks.fillna(0).astype(int)
    yc['leave_this_year_out_spread']=yc.year.map(lambda y:sc.loc[sc.year.ne(y),'spread'].mean())
    yc.to_csv(OUT/'selected_slow_weak_year_checks.csv',index=False)
    core=paired[paired.pool.eq(LIVE)&paired.fee_case.eq('标准费用')&paired.account.isin(['2020至2025','2026年内','2026六月起'])]
    near=paired[paired.pool.eq(LIVE)&paired.fee_case.eq('标准费用')&paired.account.isin(['近5年','近3年','近1年'])]
    annual=paired[paired.account.str.match(r'^20\d\d独立$')&paired.fee_case.eq('标准费用')]
    annual.to_csv(OUT/'annual_independent_accounts.csv',index=False)
    old=paired[paired.pool.isin([LIVE,FULL])&paired.fee_case.eq('标准费用')&paired.account.eq('2020至2025')&paired.rule.isin([EXIT,TWO,BAND])]
    # Exact realized cash profit bridge; differences in later gold PnL can be wealth carry-over.
    bp=pd.read_parquet(DUAL/'detail_pnl.parquet',filters=[('rule','=',BASE),('execution','=','严格调仓')])
    bp=bp.groupby(keys+['code']).pnl.sum().reset_index()
    npnl=pd.read_csv(OUT/'asset_profit.csv');bridges=[]
    for tags,z in npnl[npnl.pool.isin([LIVE,FULL])&npnl.account.isin(['2020至2025','2026年内'])].groupby(keys+['rule']):
        info=dict(zip(keys+['rule'],tags));h=bp
        for k in keys:h=h[h[k].eq(info[k])]
        a=z[['code','pnl']].merge(h[['code','pnl']],on='code',how='outer',suffixes=('','_base')).fillna(0)
        a['increment_cny']=a.pnl-a.pnl_base
        r=paired
        for k,v in info.items():r=r[r[k].eq(v)]
        assert len(r)==1 and np.isclose(a.increment_cny.sum(),r.net_increment.iloc[0]*info['capital'],atol=1e-5)
        bridges.extend(a.assign(**info).to_dict('records'))
    bridge=pd.DataFrame(bridges);bridge.to_csv(OUT/'asset_profit_bridge.csv',index=False)
    checks['asset_profit_bridge_accounts_verified']=len(bridge.groupby(keys+['rule']))
    gold=pd.read_parquet(STORE/'catalog.parquet');gold=set(gold.loc[gold.name.str.contains('黄金ETF|上海金ETF',na=False),'ts_code'])
    bridge['asset']=np.where(bridge.code.isin(gold),'黄金（包含本金路径传导）','行业ETF')
    abr=bridge.groupby(keys+['rule','asset'])[['pnl','pnl_base','increment_cny']].sum().reset_index()
    abr.to_csv(OUT/'asset_class_bridge.csv',index=False)
    # Coverage of actual traded symbols is distinct from full observed industry samples.
    cat=pd.read_csv(EXT/'catalog_audit.csv');lookup=cat.drop_duplicates('ts_code').set_index('ts_code')
    cov=[]
    for pool,g in tr.groupby('pool'):
        cs=sorted(set(g.code));mtd=lookup.reindex(cs)
        cov.append(dict(pool=pool,traded_etfs=len(cs),index_keys=mtd.canonical_index.nunique(),known_categories=mtd.corrected_category.fillna(mtd.full_category).nunique(),unknown_index=int(mtd.canonical_index.isna().sum())))
    cov=pd.DataFrame(cov);cov.to_csv(OUT/'actual_traded_coverage.csv',index=False)
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    for drawdown,name in [(False,'fast_slow_nav'),(True,'fast_slow_drawdown')]:
        fig,axes=plt.subplots(2,2,figsize=(14,9),layout='constrained')
        for i,account in enumerate(['共同2020起连续','2026年内']):
            for j,capital in enumerate(CAPITALS):
                ax=axes[i,j]
                for rule in [BASE]+RULES+[RESIDUAL]:
                    g=n[n.pool.eq(LIVE)&n.capital.eq(capital)&n.account.eq(account)&n.fee_case.eq('标准费用')&n.rule.eq(rule)].sort_values('date')
                    v=np.r_[capital,g.value.to_numpy()]
                    y=(v/np.maximum.accumulate(v)-1)[1:] if drawdown else v[1:]/capital-1
                    ax.plot(g.date,y,label=rule,lw=1.2)
                ax.set_title(f'{capital/10000:g}万元｜{account}');ax.grid(alpha=.2);ax.legend(fontsize=7.5,loc='lower left' if drawdown else 'upper left')
                ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
                ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2) if i else mdates.YearLocator(2))
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m' if i else '%Y'))
        fig.suptitle(('逐日回撤' if drawdown else '实际扣费累计收益')+'｜月度A选行业，周度快慢分量管理\n截至2026-11-13，旧历史探索；低广度黄金现金分支保持原样')
        fig.savefig(OUT/(name+'.png'),dpi=160,bbox_inches='tight');plt.close(fig)
    # Visual state means are descriptions, not account returns or calibrated forecasts.
    fig,axes=plt.subplots(1,2,figsize=(13,4.5),layout='constrained')
    labels=['慢强快强','慢强快弱','慢弱快强','慢弱快弱']
    for ax,period in zip(axes,['历史截至2025','2026六月起']):
        z=state[state.period.eq(period)&state.regime.eq('全部')].set_index('state').reindex(labels)
        ax.bar(labels,z.mean20,color=['#4183c4','#e7a345','#87b990','#bd7373']);ax.axhline(0,color='black',lw=.8)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));ax.set_title(period+'｜未来20交易日平均毛收益');ax.grid(axis='y',alpha=.2)
    fig.suptitle('全行业事件描述：从次日收盘计未来收益，不是扣费策略表现')
    fig.savefig(OUT/'component_states.png',dpi=160);plt.close(fig)
    cols=['capital','rule','account','net_return','net_increment','max_drawdown','sharpe','turnover','rebalance_days','fees']
    math=r'''
设月度信号日为 \(T_k\)，当月冻结两项敏感度 \(b^m_{i,k},b^s_{i,k}\)。它们沿用原A的252/60交易日、带截距OLS斜率均值；市场为300ETF，第二项为500减300收益，仍是混合风格代理，并非纯Size。

复权收益、对数收益及当月冻结投影为

$$r_{i,d}=\frac{P_{i,d}}{P_{i,d-1}}-1,\qquad
\ell_{i,d}=\log(1+r_{i,d}),$$
$$u_{i,d}^{(k)}=\ell_{i,d}
-b^m_{i,k}\ell_{300,d}
-b^s_{i,k}\bigl(\ell_{500,d}-\ell_{300,d}\bigr).$$

没有再减回归截距，与原A保留相对漂移的意图一致。但斜率仍由原算术收益模型取得，因此这里是原A的**相关对数分量表达**，不是重新估计的对数最优投影，也不与原累计简单收益A恒等。

$$S_{i,t}=\sum_{d=t-19}^{t-5}u_{i,d}^{(k)},\qquad
F_{i,t}=\sum_{d=t-4}^{t}u_{i,d}^{(k)},$$
$$L_{i,t}^{(20)}=S_{i,t}+F_{i,t}=\sum_{d=t-19}^{t}u_{i,d}^{(k)}.$$

S含15个交易日，F含最近5日，互不重叠。这是L的严格分解；它不等于原A20的算术恒等分解。月度行业排序仍使用原A，完全没有被L替换。

$$q_{i,t}=\sqrt5\,\operatorname{sd}_{60}\!\left(u_{i,d}^{(k)}\right),
\qquad Z_{i,t}=F_{i,t}/q_{i,t}.$$

标准差使用截至信号收盘最近60日，至少50个有效日。q只是周度波动量级；有自相关、条件异方差和斜率误差时，不能把Z直接解释为正态检验统计量或显著性。未知端点不填零、不强行交易。

设H为本月该行业席位的持有状态。双向规则为

$$H_{i,t}^{*}=\begin{cases}
0,&H_{i,t^-}=1,\ S_{i,t}<0,\ F_{i,t}<-h q_{i,t},\\
1,&H_{i,t^-}=0,\ S_{i,t}>0,\ F_{i,t}>h q_{i,t},\\
H_{i,t^-},&\text{其余情形}.
\end{cases}$$

无缓冲取h=0，一波动缓冲取h=1。h=1是事前列出的对照，不是从微观结构推导的最优值，也没有按本轮收益选取；15=20−5、5对应交易周，60沿用既有观察尺度，均不保证最优。“快慢同弱周退出”只执行第一行，退出后等下月，不执行恢复买入。S与F窗口不重叠不代表统计独立，更不是已找到了市场的正交基。
'''
    report=[
        '# A的快慢结合：先理解状态，再检验松紧','',
        '研究日期2026-11-27，行情冻结至2026-11-13，保持与既有双本金试验共同样本；不是截至今天的新行情，不是新增样本外。没有改动实盘S001或每日看板。','',
        '本轮线索：把快信号作为退出的否决条件，比看到短期回撤就卖更有希望。实盘池2020—2025，快慢同弱退出净收益257.997%/277.829%，月频238.354%/260.531%；最大回撤11.48%/11.66%，原14.88%/14.85%。但2018起全目录全段只改善约4.22/4.82个百分点；2018/2019、2021/2022有反例，今年6月仍没有新行业入场。因此保留为候选，不称已解决弱市，不升级实盘。','',
        f'主两池旧2020—2025三项快慢管理×双本金共{len(old)}组，净收益高于月频基线{int(old.net_increment.gt(0).sum())}组，低于基线{int(old.net_increment.lt(0).sum())}组。各池及年度反例保留，不根据赢家挑公式。更快的执行是否有价值，要与信号本身是否有信息分开。','',
        '## 一、把快与慢拆成不重叠的信息','',math,'',
        '## 二、可交易的对照只改股票管理','',
        '原黄金现金基线月初正常建仓。仅在本月原本配置行业ETF时，周末检查这些已选行业；低广度黄金/现金完全不动。所有规则先保持月初首次买入不变，本轮测试的是提前退出及退出后的恢复买入，未测试延迟首次入场，也没有新行业月内补入。','',
        '价格对照：股票20日绝对收益≤0就退出，月内不恢复。快慢退出：中期与近期残差分量同时为负才退出。无缓冲双向：快慢同正允许恢复；一波动缓冲：快分量需越过±q才行动。符号冲突或处于缓冲区时保留实际仓位。','',
        '另补“仅残差20周退出”：当S+F<0时退出、月内不恢复。该控制是在观察初步收益后，为区分“残差坐标”与“快慢交互”而补充，非最初预注册，不用于调阈值。它和快慢退出使用相同β、相同对数坐标、相同20日总窗口；两者差别才更能说明分量一致性约束是否有价值。','',
        '信号为该交易周最后一交易日收盘，下一交易日收盘成交。恢复目标份额=向下取整至100份的（当时可交易净资产×本月原权重÷成交价），受现金和费用约束，其他实际份额不动；不借钱、不杠杆、不顺便重配其他席位。月初新配置覆盖旧状态。','',
        '## 三、全行业信号描述，不冒充扣费组合','',
        f'历史可观察行业代表{coverage["etfs"]}只ETF、{coverage["index_keys"]}个指数键、{coverage["industries"]}行业类、{coverage["weeks"]}周、{coverage["events"]}个行业周观察。{coverage["unknown_components"]}个分量未知；未来5/20日缺标签分别{coverage["forward5_missing"]}/{coverage["forward20_missing"]}个，保留缺失不填零。实际信号{coverage["signal_first"]}至{coverage["signal_last"]}，价格至11月13日。','',
        '下面按行业周事件等权的未来毛收益描述；未来收益从信号下一交易日收盘开始，再持有5/20个交易日。每周可观察行业数不同，另存日期等权结果，两种平均不能混同；这不是可交易账户，所以不虚构本金、夏普或净策略收益。','',
        table(state[state.period.isin(['历史截至2025','2026六月起'])&state.regime.eq('全部')][['period','state','events','valid20','mean5','mean20','excess20','positive20','date_equal_mean20']]),'',
        '同一周、同一慢状态内，比较快强组和快弱组的未来相对300收益，先在该周横截面平均，再做日期平均。这样减少共同市场时点混杂，但没有控制全部行业/风格差异，不是因果证明。4周/13周循环连续块、1999次重采样；按完整日历周排列，缺配对周保留缺失；两种块长度全部展示，不挑结果。','',
        table(intervals[intervals.period.isin(['历史截至2025','2026六月起'])&intervals.regime.eq('全部')][['period','slow','horizon','block_weeks','paired_valid_weeks','spread','lower','upper']]),'',
        '重采样是已实现信号事件的条件不确定性，不是新交易账本或未来概率保证。20日结果相邻周有持有重叠，2026六月后的有效周很少，13周块尤其只有少数独立段，不能据某个区间排除零就宣布稳定规律。全部高低广度、年度样本结果见component_state_summary.csv与paired_block_intervals.csv。','',
        '原月度A已选股票的条件样本（全目录池）另外列出，不能用全行业条件均值替代策略真实候选；这里按月初已知名单筛选，没有用未来持仓幸存与否筛选：','',
        table(selected_state[selected_state.period.eq('历史截至2025')&selected_state.regime.eq('全部')][['period','state','events','valid20','mean5','mean20','excess20','positive20']]),'',
        table(selected_ci[selected_ci.period.eq('历史截至2025')&selected_ci.regime.eq('全部')][['slow','horizon','block_weeks','paired_valid_weeks','spread','lower','upper']]),'',
        '月度A候选中“慢弱”组的20日快强减快弱，逐年描述与删除该年后的均值如下。删年是旧信号统计，不是重新执行现金账户；2022无有效同周配对，不能据此声称验证了2022。其他年份也常只有2—3周，不以条件区间代替跨年份稳定性：','',table(yc),'',
        '## 四、实盘归档池：双本金可交易结果','',table(core[cols]),'',
        '旧历史快慢退出相对两种退出对照：','',
        table(paired[paired.pool.isin([LIVE,FULL])&paired.fee_case.eq('标准费用')&paired.account.eq('2020至2025')&paired.rule.eq(EXIT)][['pool','capital','net_return','net_increment','versus_price_exit','versus_residual_exit']]),'',
        '## 五、近五、三、一年与年度独立账户','',table(near[cols]),'',
        table(annual[annual.pool.eq(LIVE)][cols]),'',
        '年度为当年重新空仓起步的账户，不是跨年连续账户的年度切片。所有原始年度/固定池/费用指标在account_metrics.csv；首次成交、回撤峰谷和修复期没有删去。','',
        '## 六、更广泛池、固定池与压力','',
        table(paired[paired.fee_case.eq('标准费用')&paired.account.eq('可得起点连续')][['pool']+cols]),'',
        table(paired[paired.fee_case.eq('标准费用')&paired.account.eq('2020至2025')][['pool']+cols]),'',
        '2018/2019更早年份的全目录独立账户，包含起始等待月度资格与弱市失败：','',
        table(annual[annual.pool.eq(FULL)&annual.account.isin(['2018独立','2019独立'])][cols]),'',
        table(paired[paired.pool.eq(LIVE)&paired.fee_case.ne('标准费用')][['capital','rule','account','fee_case','net_return','net_increment','sharpe','max_drawdown','fees']]),'',
        '每个可交易区间、逐年和压力场景均独立1万元/10万元实际执行，重算现金、100份整手、每笔费用；不是净值乘十。标准双边万五/每笔最低5元，ETF印花税0；双倍为万十/最低10；进一步压力将月度与周度订单推迟一日、买价加15bp/卖价减15bp，现金费用重算。到下个名义月度计划日，旧月周度指令失效；新月信号优先。现金无实际利息，期末不强制卖出。','',
        '夏普/Alpha使用历史当时已知中国1年国债；Beta与Alpha相对510300日超额收益OLS，Alpha为年化统计截距。指标口径沿用统一回测；初始本金纳入回撤高点，首次建仓费用计入净收益。股票/黄金混合组合的300基准Alpha不能直接解释为纯选行业能力。','',
        '## 七、收益变化来自哪里','',
        table(abr[abr.pool.eq(LIVE)&abr.fee_case.eq('标准费用')][['capital','rule','account','asset','pnl','pnl_base','increment_cny']]),'',
        '上表是逐资产扣费日损益的精确账本差，汇总与策略净收益差核对。黄金规则没有变化，但前期股票盈亏会改变后来买黄金的本金，因此黄金损益差包含资金路径传导；不能将它称作新增黄金择时贡献。asset_profit_bridge.csv保留逐代码明细；费用差和终值差也不能简单相减当作精确因果择时Alpha。','',
        '实盘池1万元旧2020—2025增量1964.36元中，黄金路径传导约312.30元；股票贡献有正有负。证券约+358.50、通信设备+337.20、金融科技+279.20元，而军工512660约−629.70元。并非所有退出都正确。全目录同阶段佣金约1184.12元，高于基线1130.86元，所以改善不能归因于省手续费。逐年独立实盘账户中，2020改善约6.05个百分点，2025改善2.47；2021少0.96，2022少1.58。账户按年度重置，年度差不能简单相加等于跨年差。','',
        '六月独立账户的全部候选都空仓0收益，因为低广度原分支没有允许股票新入场。本轮因此不能宣称解决了低广度机会捕捉。若要研究低广度中的持续行业机会，必须另建“允许入场”的受控实验；改持仓管理本身无法突破这个约束。','',
        '## 八、覆盖、限制及下一步','',
        f'目录{len(cat)}只，有报价文件{int(cat.quote_file.sum())}只，原行业研究候选{int(cat.research_candidate.sum())}只；观察层使用按历史可得性、流动性、指数和行业去重的完整月度代表。全目录池73代表/67指数键/28类/102月；原实盘归档68只/62原标识/28类/83月。固定2020/2021/2022初11/14/19类另列。','',
        table(cov),'',
        '实际交易数量与观察数量分开。逐月观察覆盖在monthly_component_coverage.csv；原始逐期池规模见[上轮共同覆盖](../research_multiscale_execution_results/inherited_monthly_coverage.csv)、[固定/扩展池覆盖](../research_risk_budget_broad_validation_results/monthly_coverage.csv)，排除原因见[目录资格审计](../research_extended_price_history_results/catalog_audit.csv)、[早期预热与不足期](../research_extended_price_history_results/monthly_coverage.csv)。2010请求仍保留数据不足，最早完整执行可得2018六月起，不伪装成2010完整回测。','',
        '本轮先冻结旧历史做同池比较，不新下载价格；已核对所需成交报价、正成交量、分红拆分、账本损益。14个未知观察来自4个ETF在已知拆分前的单日报价缺口，尚未独立核验停牌公告，保留为未知而不伪补；详见unknown_component_audit.csv。实际持仓复核2015个观察点均有有效分量。若出现不支持的执行报价，本轮断言失败，不用前值冒充成交。行业分类的静态快照、部分历史指数身份和退市更名档案仍有限；月内未每日重选全部ETF，未使用真实持仓穿透或分钟资金流。','',
        '快慢是描述信息时间尺度的坐标，不保证四个象限都有固定收益方向。一波动缓冲仅是测试过的启发式，不因“波动标准化”就变成理论最优。当前历史已经多轮探索，更多ETF、两个本金与多个池均不等于独立样本外。','',
        '理论参考：[Gârleanu与Pedersen，动态交易、信号衰减与交易成本](https://www.nber.org/papers/w15205)讨论了不同持续性的预测信号如何结合风险和成本管理交易。本轮没有估计该论文的最优控制模型，也没有从其理论推出h=1或把海外模型当作A股收益证据。','',
        '![快慢四状态的历史收益描述](component_states.png)','',
        '![双本金扣费收益](fast_slow_nav.png)','',
        '![双本金回撤](fast_slow_drawdown.png)','',
        '完整记录：protocol.json、checks.json、weekly_components.parquet、weekly_actions.csv、held_component_audit.csv、monthly_component_coverage.csv、component_state_summary.csv、within_week_spreads.csv、paired_block_intervals.csv、account_metrics.csv、paired_comparisons.csv、annual_independent_accounts.csv、asset_profit_bridge.csv、nav.parquet、trades.parquet。'
    ]
    (OUT/'A的快慢分量与周度松紧管理检验.md').write_text('\n'.join(report),encoding='utf-8')
    (OUT/'checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
    print('FASTSLOW_REVIEW_READY',flush=True)
    print(core[['capital','rule','account','net_return','net_increment','max_drawdown']].to_string(index=False),flush=True)

if __name__=='__main__':main()
