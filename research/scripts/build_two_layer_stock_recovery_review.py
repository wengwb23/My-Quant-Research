"""Explain two-layer allocation mechanics, false recovery costs and all failed account tests."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_two_layer_stock_recovery import RULES

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_two_layer_stock_recovery_results';STORE=ROOT/'data/etf_full_history_2010';PREV=ROOT/'research/results/research_gold_cash_robustness_results'
ORDER=['原低波','低广度空仓','黄金趋势20_60',*RULES]

def table(d,pct=()):
    z=d.copy()
    for c in pct:
        if c in z:z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.2%}')
    for c in z.select_dtypes('float'):z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.3f}')
    return z.to_markdown(index=False)

def main():
    m=pd.read_csv(OUT/'account_metrics.csv');n=pd.read_parquet(OUT/'account_nav.parquet');tr=pd.read_parquet(OUT/'account_trades.parquet');t=pd.read_parquet(OUT/'targets.parquet');signals=pd.read_csv(OUT/'observable_recovery_signals.csv',parse_dates=['month_entry','signal','execution']);checks=json.loads((OUT/'checks.json').read_text(encoding='utf-8'));base=pd.read_parquet(PREV/'targets.parquet');B=pd.read_csv(PREV/'dynamic_monthly_candidate_coverage.csv',parse_dates=['entry']).set_index('entry').breadth;end=pd.Timestamp('2026-11-13')
    for (pool,rule,account,fee),g in n.groupby(['pool','rule','account','fee_case']):
        v=np.r_[10000,g.sort_values('date').value];d=v/np.maximum.accumulate(v)-1;bottom=int(d.argmin());peak=int(np.flatnonzero(v[:bottom+1]==v[:bottom+1].max())[-1]);m.loc[m.pool.eq(pool)&m.rule.eq(rule)&m.account.eq(account)&m.fee_case.eq(fee),'peak_to_trough_trading_days']=bottom-peak
    m.to_csv(OUT/'account_metrics.csv',index=False)
    for fee,g in tr.groupby('fee_case'):
        minimum,rate=(5,.0005) if fee=='标准费用' else (10,.001);assert np.allclose(g.fee,np.maximum(minimum,g.amount*rate))
    assert not m.duplicated(['pool','rule','account','fee_case']).any();assert t.signal.lt(t.entry).all();assert t.groupby(['pool','rule','entry']).weight.sum().le(1+1e-10).all()
    # High-B prescribed allocations remain byte-for-value identical to the monthly original.
    for pool in t.pool.unique():
        high=set(B[B.ge(.7)].index);old=base[base.pool.eq(pool)&base.rule.eq('原低波')&base.entry.isin(high)][['entry','code','weight']].sort_values(['entry','code']).reset_index(drop=True)
        for rule in RULES:
            z=t[t.pool.eq(pool)&t.rule.eq(rule)&t.monthly_entry.isin(high)];assert z.entry.eq(z.monthly_entry).all();now=z[['entry','code','weight']].sort_values(['entry','code']).reset_index(drop=True);assert now.equals(old)
    codes=sorted(set(t.code)|set(base[base.rule.eq('黄金趋势20_60')].code));raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet',columns=['date','ts_code','adj_close']) for c in codes],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last');px=raw.pivot(index='date',columns='ts_code',values='adj_close');F=pd.read_parquet(ROOT/'research/results/research_H_external_risks_results/daily_factor_proxies.parquet');days=F.index
    intervals=[];state_rows=[]
    for (pool,rule),g in t.groupby(['pool','rule']):
        ee=sorted(g.entry.unique());state=[]
        for j,entry in enumerate(ee):
            entry=pd.Timestamp(entry);z=g[g.entry.eq(entry)];month=z.monthly_entry.iloc[0];high=B.at[month]>=.7;stock=bool(z.stock_recovery.iloc[0]) or high;state.append(dict(entry=entry,monthly_entry=month,stock_target=float(z.weight.sum()) if stock else 0.,gold_target=float(z.weight.sum()) if not stock else 0.,cash_target=1-float(z.weight.sum()),is_monthly=bool(z.is_monthly.iloc[0])))
            stop=pd.Timestamp(ee[j+1]) if j+1<len(ee) else end
            if stop<=entry:continue
            R=z.weight.to_numpy()@(px.loc[stop,z.code].to_numpy()/px.loc[entry,z.code].to_numpy()-1)
            defense=base[base.pool.eq(pool)&base.rule.eq('黄金趋势20_60')&base.entry.eq(month)];D=defense.weight.to_numpy()@(px.loc[stop,defense.code].to_numpy()/px.loc[entry,defense.code].to_numpy()-1)
            if not high and stock:intervals.append(dict(pool=pool,rule=rule,entry=entry,stop=stop,month=month,signal=z.signal.iloc[0],is_monthly=bool(z.is_monthly.iloc[0]),sessions=int(((days>entry)&(days<=stop)).sum()),stock_gross=R,defense_gross=D,difference=R-D,stock_codes=','.join(z.loc[z.weight.gt(0),'code'])))
        st=pd.DataFrame(state).sort_values('entry');dd=days[(days>=st.entry.min())&(days<=end)];state_rows.append(pd.merge_asof(pd.DataFrame({'date':dd}),st,left_on='date',right_on='entry').assign(pool=pool,rule=rule))
    intervals=pd.DataFrame(intervals);intervals.to_csv(OUT/'all_stock_recovery_holding_intervals.csv',index=False);states=pd.concat(state_rows);states.to_parquet(OUT/'planned_daily_asset_budgets.parquet',index=False)
    summary=[]
    for (pool,rule),g in intervals.groupby(['pool','rule']):
        for sample,mask in [('2019起可用历史',np.ones(len(g),bool)),('2020以后共同历史',g.entry.ge('2020-01-01').to_numpy()),('2026六月以后',g.entry.ge('2026-06-01').to_numpy())]:
            z=g.loc[mask];summary.append(dict(pool=pool,rule=rule,sample=sample,intervals=len(z),better_than_defense=int(z.difference.gt(0).sum()),worse_than_defense=int(z.difference.lt(0).sum()),mean_stock_gross=z.stock_gross.mean(),mean_defense_gross=z.defense_gross.mean(),mean_difference=z.difference.mean(),sum_simple_difference=z.difference.sum()))
    summary=pd.DataFrame(summary);summary.to_csv(OUT/'recovery_interval_summary.csv',index=False)
    exposure=states[states.date.ge('2020-01-01')].groupby(['pool','rule']).agg(days=('date','size'),mean_stock_target=('stock_target','mean'),mean_gold_target=('gold_target','mean'),mean_cash_target=('cash_target','mean')).reset_index();exposure.to_csv(OUT/'target_exposure_summary.csv',index=False)
    sig=signals[signals.breadth.lt(.7)&signals.diffusion_known];correlation=pd.DataFrame([dict(observations=len(sig),monthly_breadth_vs_diffusion5=sig.breadth.corr(sig.diffusion5),R30020_vs_diffusion5=sig.R300_20.corr(sig.diffusion5),unknown_diffusion_signals=int((~signals.diffusion_known).sum()))]);correlation.to_csv(OUT/'signal_dependence_audit.csv',index=False)
    # Gross pair diagnostic on the same calendar; positive means recovery layer beat gold/cash base.
    paired=[];rng=np.random.default_rng(20261125)
    # The actual same-calendar daily net returns include real costs; block by calendar month to preserve within-month dependence.
    for pool in ['动态全行业','2020初固定11类']:
        nn=n[n.pool.eq(pool)&n.account.eq('连续2020起')&n.fee_case.eq('标准费用')].pivot(index='date',columns='rule',values='value').sort_index();r=nn.pct_change(fill_method=None);mr=(1+r).groupby(r.index.to_period('M')).prod()-1;mr=mr.loc[mr.index<pd.Period('2026-11')];N=len(mr);starts=rng.integers(0,N,size=(5000,int(np.ceil(N/6))));ids=((starts[:,:,None]+np.arange(6))%N).reshape(5000,-1)[:,:N]
        for rule in RULES:
            delta=(mr[rule]-mr['黄金趋势20_60']).to_numpy();boot=delta[ids].mean(axis=1);lo,hi=np.quantile(boot,[.025,.975]);paired.append(dict(pool=pool,rule=rule,months=N,mean_net_month_difference=delta.mean(),ci025=lo,ci975=hi,continuous_account_slices=True,search_adjusted=False))
    paired=pd.DataFrame(paired);paired.to_csv(OUT/'paired_net_month_uncertainty.csv',index=False)
    good=m[m.coverage.eq('complete')];standard=good[good.fee_case.eq('标准费用')];windows=standard[standard.account.isin(['连续2019起','连续2020起','近五年','近三年','近一年','六月起'])];windows.to_csv(OUT/'window_comparison.csv',index=False);annual=standard[standard.account.str.fullmatch(r'\d{4}')].pivot(index=['pool','account'],columns='rule',values='net_return').reindex(columns=ORDER);annual.to_csv(OUT/'annual_independent_accounts.csv')
    shortlist=standard[standard.pool.eq('动态全行业')&standard.account.isin(['近五年','近三年','近一年','六月起','2022','2023','2024','2026'])].pivot(index='rule',columns='account',values='net_return').reindex(ORDER)
    # Exact June cash round trips: explain the apparent recent improvement without extrapolation.
    june=tr[tr.pool.eq('动态全行业')&tr.rule.eq('周频价格扩散双向')&tr.account.eq('六月起')&tr.fee_case.eq('标准费用')].sort_values(['date','code']).copy();q={};roundtrips=[];start=None;fees=0.;flow=0.
    june_nav=n[n.pool.eq('动态全行业')&n.rule.eq('周频价格扩散双向')&n.account.eq('六月起')&n.fee_case.eq('标准费用')].set_index('date').value
    for date,g in june.groupby('date'):
        if start is None:start=date
        fees+=g.fee.sum();flow+=g.loc[g.side.eq('sell'),'amount'].sum()-g.loc[g.side.eq('buy'),'amount'].sum()
        for row in g.itertuples():q[row.code]=q.get(row.code,0)+row.shares
        if all(v==0 for v in q.values()):
            prior=june_nav[june_nav.index<start].iloc[-1] if (june_nav.index<start).any() else 10000.;net=june_nav.at[date]-prior;roundtrips.append(dict(entry=start,exit=date,price_cash_difference=flow,fees=fees,net_profit=net,dividend_other=net-(flow-fees)));start=None;fees=0.;flow=0.
    roundtrips=pd.DataFrame(roundtrips);roundtrips.to_csv(OUT/'June_exact_cash_roundtrips.csv',index=False)
    sector=june.assign(net_cash_flow=np.where(june.side.eq('sell'),june.amount,-june.amount)-june.fee).groupby('code').agg(net_cash_flow=('net_cash_flow','sum'),fees=('fee','sum')).reset_index();cat=pd.read_parquet(STORE/'catalog.parquet').set_index('ts_code');sector['name']=sector.code.map(cat.name);sector.to_csv(OUT/'June_exact_code_cash_contributions.csv',index=False)
    assert np.isclose(roundtrips.net_profit.sum(),june_nav.iloc[-1]-10000,atol=1e-6)
    stress=good[good.fee_case.eq('双倍费用')&good.account.isin(['近五年','近三年','近一年','六月起'])];stress.to_csv(OUT/'double_fee_comparison.csv',index=False)
    # All observed low->high transition months; do not trade on these ex-post labels.
    oldevents=pd.read_csv(PREV/'all_low_to_high_transition_months.csv',parse_dates=['entry','stop']);rebound=[]
    for row in oldevents.itertuples():
        for rule in RULES:
            z=n[n.pool.eq(row.pool)&n.rule.eq(rule)&n.account.eq('连续2020起')&n.fee_case.eq('标准费用')].set_index('date').value
            if row.entry in z.index and row.stop in z.index:rebound.append(dict(pool=row.pool,rule=rule,entry=row.entry,stop=row.stop,recovery_account_return=z.at[row.stop]/z.at[row.entry]-1,original_gross=row.stock_gross,defense_gross=row.gross,not_same_gross_vs_net=True))
    pd.DataFrame(rebound).to_csv(OUT/'transition_month_account_diagnostic.csv',index=False)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False});fig,axes=plt.subplots(2,2,figsize=(16,11),layout='constrained');colors={'原低波':'#285e8f','黄金趋势20_60':'#ab732c','月频价格恢复':'#7a8e9e','周频价格恢复':'#5e9c83','周频价格扩散双向':'#985d9c','周频价格扩散单向':'#cb6d5f'}
    for ax,label in zip(axes[0],['连续2020起','六月起']):
        for rule,color in colors.items():
            z=n[n.pool.eq('动态全行业')&n.rule.eq(rule)&n.account.eq(label)&n.fee_case.eq('标准费用')].sort_values('date');ax.plot(z.date,z.value,label=rule,color=color,lw=1.2)
        ax.set(title='动态行业池：'+label,ylabel='独立账户净值（元）');ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.15)
    a=annual.loc['动态全行业'];xx=np.arange(len(a));rules=['原低波','黄金趋势20_60','周频价格扩散双向','周频价格扩散单向']
    for k,rule in enumerate(rules):axes[1,0].bar(xx+(k-1.5)*.19,a[rule]*100,.19,label=rule,color=colors[rule])
    axes[1,0].set(xticks=xx,xticklabels=a.index,title='每年独立1万元；2026截至11月13日',ylabel='净收益（%）');axes[1,0].legend(fontsize=8);axes[1,0].axhline(0,color='black',lw=.5)
    z=exposure[exposure.pool.eq('动态全行业')].set_index('rule').reindex(RULES);bottom=np.zeros(len(z))
    for c,label,color in [('mean_stock_target','股票','#285e8f'),('mean_gold_target','黄金','#b28c40'),('mean_cash_target','现金','#bbbbbb')]:axes[1,1].bar(np.arange(len(z)),z[c]*100,bottom=bottom,label=label,color=color);bottom+=z[c]*100
    axes[1,1].set(xticks=range(len(z)),xticklabels=['月频价格','周频价格','周频价格扩散双向','周频价格扩散单向'],ylabel='日均目标比例（%）',title='改变的是股票风险暴露，不是新的行业排序');axes[1,1].tick_params(axis='x',labelsize=9);axes[1,1].legend(fontsize=8)
    fig.suptitle('黄金防守＋股票恢复：固定月初股票篮子，检验周度进入与退出\n价格20日双宽基确认；扩散仅作入场确认；未改实盘，非新增样本外',fontsize=14);fig.savefig(OUT/'two_layer_stock_recovery.png',dpi=150);plt.close(fig)
    risk=standard[standard.pool.eq('动态全行业')&standard.account.eq('近五年')][['rule','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','turnover','rebalance_days','fees']].set_index('rule').reindex(ORDER).reset_index()
    sensitivity=pd.read_csv(OUT/'missing_pair_sensitivity_metrics.csv');sensitivity_comparison=sensitivity.merge(standard[standard.rule.eq('周频价格扩散双向')],on=['pool','account'],suffixes=('_available','_complete'))
    sensitivity_comparison[['pool','account','net_return_complete','net_return_available']].to_csv(OUT/'missing_pair_sensitivity_comparison.csv',index=False)
    text=r'''# 黄金负责防守，股票恢复单独判断：两层配置的首次验证

研究日期2026-11-25；行情冻结至2026-11-13。按照用户认可的方向实现研究候选，但没有据此修改实盘或看板。新增{NEW}个主实验现金账户，另做5个端点缺失敏感性账户，沿用上一轮控制组；所有规则与失败年份完整保存。

## 本轮结论

这套两层模型已实现，但尚未成为可直接替换的稳健升级。动态池周频价格扩散双向版，近五年110.38%、近三年66.32%、近一年15.06%、六月独立账户+4.20%；黄金/现金中心基线分别111.28%、64.65%、10.17%、0%。恢复模块在近期与部分反弹中增加收益，长期尚未明确超过不回补。

单纯周频宽基价格确认的六月表现−4.19%、近五年87.31%，加入扩散确认后改善；同样扩散入场但不退出的单向版六月+9.35%、近五年93.76%。因此不能只因六月单向赚得多就挑它：双向退出在较长历史中回收了一部分假反弹损失，但并非每段行情都更好。

**跨池与成本压力没有通过全面改善标准。** 固定11类双向版六月−3.08%，黄金/现金0%；近五年34.27%落后54.92%，近一年−6.30%落后−4.86%。动态近五年手续费从基线882元增至2128元、期间调仓39天增至75天；费用加倍后双向近五年76.12%，仍低于基线97.76%。不能把动态池今年几个行业的盈利推广为稳定市场规律。

恢复信号改变了股票风险暴露，动态近五年Beta从基线0.362升至0.431，最大回撤21.34%到21.49%、夏普0.861到0.845，未因规则复杂就自动降低风险。保留“价格＋扩散＋退出”的候选，暂不把它叠入实盘。

## 1. 与旧回补方案有什么区别

旧方案是原五只行业ETF各按20/60日趋势票数增加仓位，常见问题是2024找回反弹，却在2022和2026六月增加假恢复暴露、费用吞噬改善。本轮不把“检查更频繁”当作答案，而将股票恢复条件、确认和退出逐项拆开。

黄金模块保持月末20/60双正才黄金、否则现金；股票恢复模块单独观察沪深300与中证50020日方向、行业上涨范围是否扩大。股票仍是月初原低波五只各20%，不临时更换行业、不使用事后赢家；高广度原A完全不变。这里是价格与扩散代理，不是订单簿证据或所谓主力资金真实意图。

## 2. 样本与既有约定

起点目录1870只ETF、1848只有行情、673行业候选。动态历史代表71ETF/65历史指数键/28行业，2019—2026共95个月、2033行业时点，每期5—28行业；2019早期较小。2020后每期11—28行业。固定2020初11类对照24只历史ETF，不向2019回填。两池共用完整市场恢复观察池，固定池只改变持有的股票篮子，因此不视为两份独立市场历史。

黄金仍覆盖16只黄金/上海金ETF按历史20日成交额选代表，保持上一轮逐月代表与趋势判断。白银没有加入本轮。上市/退市、流动性与回归资格沿用既有审计，未补逐期成分权重，历史分类及指数变更不完美的限制仍在。无新增样本外；2010不足、固定池2019尚未定义均在指标表保留。

本金1万元、100份、双边万五/最低5元、股票ETF印花税零，现金不计息；双倍费用为千一/最低10元，实际重算订单与现金。窗口开始空仓，等下一次月初配置后才允许当月周度转换，不继承起点之前的恢复状态；每年独立账户与跨年连续账户分开。

## 3. 可编程的信号

信号日t的两个宽基20日累计复权收益为：

$$R_{300,t}^{20}=P_{300,t}/P_{300,t-20}-1,\qquad R_{500,t}^{20}=P_{500,t}/P_{500,t-20}-1.$$

定义价格确认：

$$C_t=\mathbf1[R_{300,t}^{20}>0]\mathbf1[R_{500,t}^{20}>0].$$

令本月月初已知的完整行业代表集合为\(\mathcal U_m\)，整月固定该集合，避免新品加入与代表替换制造假扩散。定义过去5个交易日上涨行业比例的变化：

$$D_{5,t}=\frac1{N_m}\sum_{i\in\mathcal U_m}\left(\mathbf1[R_{i,t}^{20}>0]-\mathbf1[R_{i,t-5}^{20}>0]\right).$$

两次收益都用同一行业代表的真实复权端点，要求全部成对有效；缺失不记作0，D未知时不产生新的确认入场。D是广度变化，和B同源，不能包装成与广度独立的新坐标。它可能更早反映扩散，也可能只是价格反弹的重复表达。

另审计6个D未知信号：2个在高广度不使用本模块，其他涉及2021年5月、9月个别ETF拆分停牌。有3个信号若仅使用当时可观察的配对行业，D会为正，可能更早入场；不能隐瞒这项数据处理收益。允许不完整配对的敏感性版本，动态2021独立收益从主版+2.44%变为−1.07%，连续2020起从207.31%变196.70%；完整比较如下。所有2021年11月13日以后目标逐项相同，所以近五年/三年/一年及六月独立账户结果不受这项差异影响。

{MISSING}

## 4. 四个候选逐个拆解

| 规则 | 低广度月如何决定股票/防守 |
|---|---|
| 月频价格恢复 | 仅月末检查C；C=1则下月买原低波五只，否则黄金/现金 |
| 周频价格恢复 | 月末及每个完整交易周末检查C；C=1股票，否则回到该月防守资产 |
| 周频价格扩散双向 | 防守→股票要求C=1且D5>0；已持股票后只要C=1继续持有，C=0退出；不因D轻微回落频繁退出 |
| 周频价格扩散单向 | 入场与双向相同，但入场后拿到月末，不因C失效而退出；用于检验退出模块的作用 |

高广度B≥0.7全部保持原A五档，月内不触发这些规则。黄金/现金防守状态及黄金代表均以本月原信号固定，周度退出后回到该月防守资产；本轮不同时改变黄金的判断频率。每月新信号重新确定篮子与状态。

周末只指交易日历中该周最后交易日，信号收盘后形成，下一个交易日收盘成交；不是同收盘价立即交易。状态不变则不产生周度被动再平衡。转换涉及的新旧目标都必须有真实报价和正成交，否则整组延后逐日重试；新计划覆盖旧未执行计划。本轮延后尝试{DEFER}次，详见execution_deferrals.csv。不能用没有报价的旧收盘假装成交，也未模拟涨跌停封单与盘口冲击。

20日、5日及每周是继承观察尺度与一个交易周的定义，0具有方向含义；条件组合和双向退出是明确设计选择，不是理论推导的收益最优解。这轮没有据结果另搜索门槛和窗口。

## 5. 同池扣费结果

动态行业池净收益，2026年尚未结束：

{SHORT}

近五年完整风险与交易指标：

{RISK}

不能只看多赚多少，也要看股票Beta、回撤、换手与费用增加多少。股票暴露更多导致反弹收益较高，并不自动意味着提高风险调整后的预测能力。

## 6. 所有年份、固定池与双倍费用

{ANNUAL}

双倍费用：

{STRESS}

连续2019起、近5/3/1年、六月、2019—2026逐年独立1万元账户均保留；固定池2019不可用不伪造。完整Alpha、Beta、夏普、波动、年化、最大回撤及修复日期和交易日数、换手率、实际调仓日数/费用均在account_metrics.csv。国债无风险利率按当时可得1年期历史收益率，现金实际不计息，基准为510300日超额收益。零波动现金窗口夏普不可计算。

## 7. 恢复后究竟是继续涨，还是假反弹？

今年六月独立动态双向账户的420.10元净盈利来自三次短股票往返，而不是黄金：

{JUNE}

净盈利已扣150元费用。银行、白酒两类代码净现金贡献分别185.20、193.90元，合计379.10元，解释了大部分本段净盈利；房地产与证券等存在负贡献。逐代码结果见June_exact_code_cash_contributions.csv，不能把这几次行情直接当成因子稳定有效的证据。固定11类在相同市场恢复信号下亏损，也说明选择哪个股票篮子仍然重要。

以下按每段实际计划股票配置区间，比较同一时段原固定股票篮子与未回补时的月初黄金/现金毛收益。区间结束于下一次转换或月初重置，所有新旧仓价格均按下一交易收盘处理：

{INTERVAL}

这些是理想化分段毛收益，不计整手及佣金；区间长度不同、相邻事件相关，“差为正”只是事后判断这次回补较好，不能提前作为标签。加总简单差不是多年复利或人民币利润。all_stock_recovery_holding_intervals.csv保留全部区间，能看到2022与2026六月的假恢复损失。

## 8. 模块是否提供稳定增量？

以2020连续现金账户的实际日净收益合成完整自然月，再和同池黄金20/60防守候选作配对；6月时间分块、5000次重采样，2026年11月不足整月剔除：

{PAIRED}

这里是连续账户月切片，包含此前现金与份额路径，不等于每月重置1万元；区间未校正长期研究与本轮多候选尝试。不能从一段收益好就替换实盘。

信号依赖检查：

{CORR}

观测为周/月信号，不是独立样本；B在整月固定、D5每周变化，相关数值取决于这个定义。即使相关低，也不代表与所有风险独立或有额外预测力。

## 9. 怎样使用结果

这轮真正检验的是：相同股票篮子、相同高广度A，新增恢复判断与退出后，找回的反弹能否覆盖假恢复、费用和增加的市场风险。旧方案的失败没有被抹去，本轮新方案也必须保留失败年份与弱市。

优先比较月频与周频价格规则来判断频率本身，再比较周频价格与扩散确认来判断确认价值，最后比较扩散单/双向来判断退出价值；不能只挑最后表现最好的一行解释机制。待跨池、跨年和弱市证据成立，再讨论是否替换原规则；当前不改实盘与看板。

![两层配置与恢复回补对照](two_layer_stock_recovery.png)
'''
    cols=['pool','rule','account','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','turnover','rebalance_days','fees'];pct=['net_return','cagr','volatility','alpha','max_drawdown']
    text=text.replace('{NEW}',str(checks['new_accounts'])).replace('{DEFER}',str(checks['deferred_attempts'])).replace('{SHORT}',table(shortlist.reset_index(),list(shortlist.columns))).replace('{RISK}',table(risk,pct)).replace('{ANNUAL}',table(annual.reset_index(),ORDER)).replace('{STRESS}',table(stress[cols],pct)).replace('{INTERVAL}',table(summary,['mean_stock_gross','mean_defense_gross','mean_difference','sum_simple_difference'])).replace('{PAIRED}',table(paired,['mean_net_month_difference','ci025','ci975'])).replace('{CORR}',table(correlation)).replace('{JUNE}',table(roundtrips)).replace('{MISSING}',table(sensitivity_comparison[['pool','account','net_return_complete','net_return_available']],['net_return_complete','net_return_available']))
    (OUT/'黄金防守与股票恢复两层配置检验.md').write_text(text,encoding='utf-8');assert '{SHORT}' not in text
    checks['high_breadth_targets_identical']=True;checks['fee_schedules_verified']=True;checks['no_duplicate_accounts']=True;(OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print('TWO_LAYER_REVIEW_READY',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
