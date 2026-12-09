"""Broad-asset coverage, failure years, silver premium audit and fixed-rule defensive accounts."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_low_breadth_metals_cash_results';STORE=ROOT/'data/etf_full_history_2010';SD=ROOT/'data/silver_defense_20261113'
RULES=['原低波','低广度空仓','低广度黄金','低广度白银','黄金趋势否则现金','白银趋势否则现金','低波黄金各半']

def table(d,pct=()):
    z=d.copy()
    for c in pct:
        if c in z:z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.2%}')
    for c in z.select_dtypes('float'):z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.3f}')
    return z.to_markdown(index=False)

def main():
    m=pd.read_csv(OUT/'account_metrics.csv');n=pd.read_parquet(OUT/'account_nav.parquet');tr=pd.read_parquet(OUT/'account_trades.parquet');t=pd.read_parquet(OUT/'targets.parquet');s=pd.read_csv(OUT/'asset_signals.csv',parse_dates=['entry','signal']);inv=pd.read_csv(OUT/'gold_universe_inventory.csv');checks=json.loads((OUT/'checks.json').read_text(encoding='utf-8'));f=pd.read_parquet(ROOT/'research/results/research_A_style_controlled_selection_results/features.parquet')
    assert np.allclose(tr.fee,np.maximum(5,tr.amount*.0005));assert t.signal.lt(t.entry).all()
    for (pool,rule,account),g in n.groupby(['pool','rule','account']):
        v=np.r_[10000,g.sort_values('date').value];dd=v/np.maximum.accumulate(v)-1;bottom=int(dd.argmin());peak=int(np.flatnonzero(v[:bottom+1]==v[:bottom+1].max())[-1]);m.loc[m.pool.eq(pool)&m.rule.eq(rule)&m.account.eq(account),'peak_to_trough_trading_days']=bottom-peak
    m.to_csv(OUT/'account_metrics.csv',index=False)
    cs=sorted(set(t.code)|set(inv.code)|{'510300.SH','510500.SH'})
    silver=pd.read_parquet(SD/'fund_daily.parquet').merge(pd.read_parquet(SD/'fund_adj.parquet')[['date','adj_factor']],on='date',validate='one_to_one');silver['adj_close']=silver.close*silver.adj_factor
    raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet') for c in cs if c!='161226.SZ']+[silver],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last');cal=pd.read_parquet(STORE/'trade_calendar.parquet');days=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open.astype(int).eq(1),'cal_date'])).sort_values();days=days[(days>='2010-01-01')&(days<='2026-11-13')];px=raw.pivot(index='date',columns='ts_code',values='adj_close').reindex(days)
    # Sensitivity to the two silver halts: no resulting low-B trend decision changes.
    marks=px.ffill();sens=[]
    for row in s[s.asset.eq('silver')].itertuples():
        i=days.get_loc(row.signal);r20=marks.iloc[i][row.code]/marks.iloc[i-20][row.code]-1;r60=marks.iloc[i][row.code]/marks.iloc[i-60][row.code]-1;vote=bool(r20>0 and r60>0);sens.append(dict(entry=row.entry,signal=row.signal,breadth=row.breadth,complete_endpoint_trend=row.trend,complete_endpoints=row.trend_known,asof_return20=r20,asof_return60=r60,asof_trend=vote,lowB_decision_changed=bool(row.breadth<.7 and vote!=row.trend)))
    sens=pd.DataFrame(sens);assert not sens.lowB_decision_changed.any();sens.to_csv(OUT/'silver_missing_endpoint_sensitivity.csv',index=False)
    monthly=[]
    for pool,g in f.groupby('pool'):
        ee=sorted(g.entry.unique())
        for j,entry in enumerate(ee):
            z=g[g.entry.eq(entry)];stop=pd.Timestamp(ee[j+1]) if j+1<len(ee) else pd.Timestamp('2026-11-13');a=s[s.entry.eq(entry)].set_index('asset');gold=a.at['gold','code'];G=px.at[stop,gold]/px.at[entry,gold]-1;S=px.at[stop,'161226.SZ']/px.at[entry,'161226.SZ']-1
            b=t[t.pool.eq(pool)&t.rule.eq('原低波')&t.entry.eq(entry)];R=float(b.weight.to_numpy()@(px.loc[stop,b.code].to_numpy()/px.loc[entry,b.code].to_numpy()-1));high=z.breadth.iloc[0]>=.7
            rr={'原低波':R,'低广度空仓':0.,'低广度黄金':G,'低广度白银':S,'黄金趋势否则现金':G if a.at['gold','trend'] else 0.,'白银趋势否则现金':S if a.at['silver','trend'] else 0.,'低波黄金各半':.5*R+.5*G}
            for rule in RULES:monthly.append(dict(pool=pool,entry=entry,stop=stop,rule=rule,breadth=z.breadth.iloc[0],low_breadth=not high,gross_return=R if high else rr[rule],difference=0. if high else rr[rule]-R))
    monthly=pd.DataFrame(monthly);monthly.to_csv(OUT/'monthly_gross_replacement_returns.csv',index=False)
    rng=np.random.default_rng(20261125);ci=[];depend=[]
    for pool,g in monthly[monthly.entry.dt.to_period('M').ne(pd.Period('2026-11'))].groupby('pool'):
        w=g.pivot(index='entry',columns='rule',values='gross_return').sort_index();low=g.groupby('entry').low_breadth.first().reindex(w.index).to_numpy();N=len(w);start=rng.integers(0,N,size=(5000,int(np.ceil(N/6))));ids=((start[:,:,None]+np.arange(6))%N).reshape(5000,-1)[:,:N]
        for rule in RULES[1:]:
            d=(w[rule]-w['原低波']).to_numpy();mask=low[ids];den=mask.sum(axis=1);boot=(d[ids]*mask).sum(axis=1)[den>0]/den[den>0];lo,hi=np.quantile(boot,[.025,.975]);ci.append(dict(pool=pool,rule=rule,low_months=int(low.sum()),mean_low_month_gross_difference=d[low].mean(),ci025=lo,ci975=hi,search_adjusted=False))
            for sample,keep in [('全部完整月份',np.ones(N,bool)),('2020至2024',w.index.year<=2024),('剔除2025',w.index.year!=2025)]:depend.append(dict(pool=pool,rule=rule,sample=sample,months=int(keep.sum()),candidate_gross=np.prod(1+w[rule].to_numpy()[keep])-1,original_gross=np.prod(1+w['原低波'].to_numpy()[keep])-1,mean_low_difference=d[keep&low].mean()))
    ci=pd.DataFrame(ci);ci.to_csv(OUT/'paired_low_month_uncertainty.csv',index=False);depend=pd.DataFrame(depend);depend.to_csv(OUT/'year_dependence_gross_diagnostic.csv',index=False)
    pnl=pd.read_parquet(OUT/'continuous_holding_PnL.parquet');bridges=[]
    for (pool,rule),g in pnl.groupby(['pool','rule']):
        fees=tr[tr.pool.eq(pool)&tr.rule.eq(rule)&tr.account.eq('连续2020起')].groupby(['date','code']).fee.sum();g=g.copy();g['fee']=pd.MultiIndex.from_frame(g[['date','code']]).map(fees).fillna(0.).to_numpy();g['gross']=g.pnl+g.fee;g['asset']=np.where(g.code.eq('161226.SZ'),'silver',np.where(g.code.isin(inv.code),'gold','stock'));parts=g.groupby('asset').gross.sum();net=g.pnl.sum();assert np.isclose(parts.sum()-g.fee.sum(),net);bridges.append(dict(pool=pool,rule=rule,stock_gross=parts.get('stock',0.),gold_gross=parts.get('gold',0.),silver_gross=parts.get('silver',0.),fees=g.fee.sum(),net_pnl=net))
    bridges=pd.DataFrame(bridges);bridges.to_csv(OUT/'continuous_actual_pnl_bridge.csv',index=False)
    # Older asset history is useful context, not an early executable strategy backtest.
    hist=px[['518880.SH','161226.SZ']].loc['2015-08-17':];assetyears=[]
    for year,z in hist.groupby(hist.index.year):
        prior=hist.loc[hist.index<z.index[0]].tail(1)
        for code in z:
            first=prior[code].iloc[0] if len(prior) else z[code].iloc[0];last=z[code].dropna().iloc[-1];assetyears.append(dict(year=year,code=code,start=str(z.index[0].date()),end=str(z.index[-1].date()),return_=last/first-1,partial=bool(year in [2015,2026])))
    pd.DataFrame(assetyears).to_csv(OUT/'gold_silver_annual_asset_returns_2015.csv',index=False)
    # Monthly quote price vs NAV factorisation, not point-in-time signal input.
    prem=pd.read_parquet(OUT/'silver_price_and_NAV_diagnostic.parquet');monthlyprem=[]
    for row in s[s.asset.eq('silver')].itertuples():
        following=s.loc[s.entry.gt(row.entry),'entry'];stop=following.min() if len(following) else pd.Timestamp('2026-11-13');a=prem[prem.date.eq(row.entry)];b=prem[prem.date.eq(stop)]
        if len(a) and len(b) and a.unit_nav.notna().all() and b.unit_nav.notna().all():
            a=a.iloc[0];b=b.iloc[0];R=b.close/a.close-1;N=b.unit_nav/a.unit_nav-1;Q=(1+b.same_date_premium)/(1+a.same_date_premium)-1;assert np.isclose(1+R,(1+N)*(1+Q));monthlyprem.append(dict(entry=row.entry,stop=stop,breadth=row.breadth,price_return=R,NAV_return=N,premium_ratio_change=Q,entry_premium=a.same_date_premium,exit_premium=b.same_date_premium))
    pd.DataFrame(monthlyprem).to_csv(OUT/'silver_NAV_and_premium_monthly_bridge.csv',index=False)
    good=m[m.coverage.eq('complete')];windows=good[good.account.isin(['连续2020起','近五年','近三年','近一年','六月起'])];windows.to_csv(OUT/'window_comparison.csv',index=False);annual=good[good.account.str.fullmatch(r'\d{4}')].pivot(index=['pool','account'],columns='rule',values='net_return').reindex(columns=RULES);annual.to_csv(OUT/'annual_independent_accounts.csv')
    shortlist=m[m.pool.eq('动态全行业')&m.account.isin(['2022','2023','2026','六月起','近五年','近三年','近一年'])].pivot(index='rule',columns='account',values='net_return').reindex(RULES)
    coverage=f.groupby('pool').agg(ETF=('code','nunique'),indices=('canonical_index','nunique'),industries=('category','nunique'),signals=('entry','nunique'),observations=('code','size')).reset_index();coverage.to_csv(OUT/'coverage_summary.csv',index=False)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False});colors=['#1f5b8f','#555555','#d8a42b','#94a5ba','#ad6b28','#805ba1','#41917c'];fig,axes=plt.subplots(2,2,figsize=(16,11),layout='constrained')
    for ax,account in zip(axes[0],['连续2020起','六月起']):
        for rule,color in zip(RULES,colors):
            z=n[n.pool.eq('动态全行业')&n.rule.eq(rule)&n.account.eq(account)].sort_values('date');ax.plot(z.date,z.value,label=rule,color=color,lw=1.3)
        ax.set(title='动态行业池：'+account,ylabel='独立账户净值（元）');ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.15)
    a=annual.loc['动态全行业'];xx=np.arange(len(a));four=['原低波','低广度空仓','黄金趋势否则现金','白银趋势否则现金']
    for k,rule in enumerate(four):axes[1,0].bar(xx+(k-1.5)*.19,a[rule]*100,.19,label=rule,color=colors[RULES.index(rule)])
    axes[1,0].set(xticks=xx,xticklabels=a.index,title='逐年独立1万元；2026年未结束',ylabel='扣费净收益（%）');axes[1,0].legend(fontsize=8);axes[1,0].axhline(0,color='black',lw=.5)
    pr=prem[prem.date.ge('2015-08-17')];axes[1,1].plot(pr.date,pr.same_date_premium*100,color='#805ba1',lw=1);axes[1,1].axhline(0,color='black',lw=.5);axes[1,1].set(title='白银LOF场内溢价：事后同日净值诊断',ylabel='收盘价格 / 同日单位净值 − 1（%）');axes[1,1].grid(alpha=.15)
    fig.suptitle('低广度分支：低波、黄金、白银与现金\n高广度A、月度执行与费用不变；行情冻结至2026-11-13，未改实盘',fontsize=15);fig.savefig(OUT/'low_breadth_metals_cash.png',dpi=150);plt.close(fig)
    risk=good[good.pool.eq('动态全行业')&good.account.eq('近五年')][['rule','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','turnover','rebalance_days','fees']].set_index('rule').reindex(RULES).reset_index()
    text=r'''# 低广度应当持有什么：黄金、白银、现金的独立分支检验

研究日期2026-11-25；行情冻结至2026-11-13。原实盘与每日看板不变，以下均为候选。这里“低”指B20<70%的**低市场广度**，不是市场实际波动率低；原策略在该状态才使用低波行业排序。

## 本轮结论

**不能把低广度简单等同于买贵金属。** 今年6月独立1万元账户：原低波−4.45%、黄金−13.95%、白银−32.79%，两种贵金属趋势过滤与空仓均为0%。黄金、白银本身也会进入下降行情。买黄金矿企股票并不能替代持有黄金，本轮将两者分开。

值得继续研究的是“黄金自身趋势不过关时保留现金”，以及空仓这个简单基准。白银趋势版历史收益很高，但2025年独立账户+118.72%、2023年−15.77%，不能只看总收益；白银常持版近五年最大回撤约56.40%，没有表现出稳定避风港属性。不据此把白银策略上实盘。

本轮168个可支持的扣费账户、两个行业池、七个规则，另保留14个2010历史不足记录。新增历史没有变成新样本外，不能将这次赢家直接叫作已验证改良。

剔除2025后的理想化月毛收益诊断中，动态池白银趋势版累计约49.16%，原低波约121.11%；黄金趋势版约119.76%，接近原低波。两种池的全部六个替换方案，平均低广度月毛收益改善的95%时间分块区间均跨零。当前更像“有希望的风险与成本改良”，并未确立稳定的资产择时优势。

## 1. 数据与覆盖

起始ETF目录1,870只、1,848只有行情、673只行业分类候选。行业历史资格、行业代表及广度沿用上一轮全目录分类纠正研究：

{COVER}

每个池83个月信号，2020-01-02至2026-11-02，24高广度、59低广度。动态每期11—28行业，固定11类每期11类。逐期池规模沿用../research_A_style_controlled_selection_results/monthly_coverage.csv；ETF数量不是独立行业行情次数。

防御资产审查全部16只黄金/上海金ETF，排除黄金矿企股票ETF、联接、海外股票及其他非黄金产品；历史每期满足上市、尚未退市且前20个交易日都有正成交报价的产品才可选。合格黄金产品数4—16，以已知20日平均成交额最高者为代表，代码破同分；83次信号中518880共82次、159934共1次。它们大多追踪同类黄金风险，不能把16只产品视为16份独立证据。完整产品及基准见gold_universe_inventory.csv。

白银新增161226.SZ，2015-08-17上市，2728条场内日线、2730条复权因子、2748条净值数据，未见分红及份额拆分。**它是白银期货LOF，不是现货白银ETF。** 账户仅能交易ETF的既有约束下，它属于单列研究对照；账户实际能否买LOF尚未确认，不默认为实盘标的。其期货投资、展期、费用、折溢价都可能影响收益。[基金产品资料](https://www.ubssdic.com/upload/20260612/161226_2026-06-12_%E5%9B%BD%E6%8A%95%E7%91%9E%E9%93%B6%E7%99%BD%E9%93%B6%E6%9C%9F%E8%B4%A7%E8%AF%81%E5%88%B8%E6%8A%95%E8%B5%84%E5%9F%BA%E9%87%91%EF%BC%88LOF%EF%BC%89%EF%BC%88%E5%9B%BD%E6%8A%95%E7%91%9E%E9%93%B6%E7%99%BD%E9%93%B6%E6%9C%9F%E8%B4%A7%EF%BC%88LOF%EF%BC%89A%EF%BC%89%E5%9F%BA%E9%87%91%E4%BA%A7%E5%93%81%E8%B5%84%E6%96%99%E6%A6%82%E8%A6%81.pdf)

更早2015年起的黄金/白银资产逐年表现见gold_silver_annual_asset_returns_2015.csv，首年和2026年为部分年份。这是资产背景资料，不是2015年起完整同定义行业策略回测。2010档没有同时可得的黄金ETF、白银LOF及完整行业预热，不用后来产品或现货价格冒充可交易历史。

## 2. 冻结的七个规则

高广度B≥0.7：所有版本完全保留原双因子A持续筛选、五行业与30/25/20/15/10%配权。低广度B<0.7：

| 规则 | 低广度目标 |
|---|---|
| 原低波 | 原五只低波ETF，各20% |
| 低广度空仓 | 100%现金 |
| 低广度黄金 | 100%历史当时最活跃合格黄金ETF |
| 低广度白银 | 100%白银期货LOF |
| 黄金趋势否则现金 | 黄金R20、R60均大于0则100%黄金，否则现金 |
| 白银趋势否则现金 | 白银R20、R60均大于0则100%白银，否则现金 |
| 低波黄金各半 | 原低波五只各10%，黄金50% |

信号在月末收盘形成，次月首个交易日收盘执行，月内不追涨换仓。每个窗口与每个年份都从1万元独立开始，100份取整；双边佣金万五，每笔最低5元，ETF/所测场内基金不计股票印花税，现金实际收益0，期末不强制卖出。空仓目标会卖出原仓，不是跳过本月调仓继续拿旧仓。

20、60日是此前研究的两种趋势尺度；“大于0”是绝对价格方向的自然边界，但“两个都为正才持有”是设计选择，不是理论推出的最优规则。本轮没有搜索趋势天数、广度门槛、止损线或贵金属配比，50/50也是透明的分散对照而非优化权重。

## 3. 数学定义

令t为信号日，P为复权收盘价，a为黄金或白银：

$$R^{(h)}_{a,t}=P_{a,t}/P_{a,t-h}-1,\quad h\in\{20,60\},\qquad T_{a,t}=\mathbf1[R^{(20)}_{a,t}>0]\mathbf1[R^{(60)}_{a,t}>0].$$

黄金趋势规则为：

$$w_{黄金,t}=\mathbf1[B_t<0.7]T_{黄金,t},\quad w_{现金,t}=\mathbf1[B_t<0.7](1-T_{黄金,t}).$$

在B≥0.7时另按原A权重配置股票ETF；上式描述低广度分支，不能将低广度的黄金权重与高广度股票权重同时相加。白银趋势规则同理。

信号端点缺真实报价则趋势记为未知、该过滤版先持现金。白银有2026-01-22、01-30两个无报价日，造成01-30信号端点及02-27回看起点缺失。另用每个端点之前最近已知报价重算作敏感性检查：所有低广度持仓决定完全一致，因此本轮改善不是依靠“缺数据便空仓”碰巧躲过下跌。高广度月份不使用贵金属趋势作配置。

全部实际交易日均有真实报价和正成交量；停牌持有日只能沿用最近已知市价估值，不能虚构交易。缺报价持有记录{GAPS}条包含不同账户重复，不能视作独立缺失事件；具体代码日见held_price_gaps.csv，停牌可能影响日波动与回撤路径精度。公司行为全部核验，原低波所有窗口逐日净值复现上一轮结果。

本轮实际持仓缺报价仅对应512070在2021-09-10的拆分停牌。白银上述两个无报价日，账户正处高广度股票分支、未持白银，所以没有用其停牌估值制造本次避险收益。

## 4. 最关心的窗口

本轮基线为全目录分类纠正研究池，不与原720池收益混比。以下为动态行业池净收益；2026年截至11月13日：

{SHORT}

今年6月以后，两种趋势版与空仓都不买入，收益0、无手续费，并不意味着它们持续找到了赚钱资产，只意味着避开了这段风险；现金未计利息，也有未来反弹时错过收益的代价。

## 5. 近五年的风险与成本

{RISK}

白银常持的波动与回撤显著高于黄金；相同100%资金权重不是相同风险预算，不能凭白银高收益认定同风险下优胜。近五年空仓版仍保留高广度股票风险，因此其最大回撤并非零。

减少低广度五行业换仓，也能节省最低5元手续费。完整现金记账的收益来源：

{BRIDGE}

这里股票/黄金/白银列是实际现金账本毛盈亏，扣最后的费用后等于净盈亏；资产收益和股数随此前财富变化，费用减少也会影响后续可买份额。因此这是一条精确记账桥，不是“单独减少手续费”的因果反事实。

例如动态2020连续账户，低广度空仓比原低波多赚740.30元，但费用少1,985元、毛盈亏反而少1,244.70元。至少这段历史不能把空仓的净收益改善直接解释成更强预测能力，小账户最低佣金是重要原因。黄金常持版的净收益改善也不能全部算作直接黄金利润：其黄金毛盈亏仅322.50元，较多差异出现在随后高广度股票仓位，反映先前保存本金、费用与复利路径的共同作用。

## 6. 每年与固定池：不能让2025掩盖失败

{ANNUAL}

固定11类结果保留在表中，用于约束依赖扩容新品的结论。白银趋势版2025高收益与2023失效都应同时看；黄金常持版2026下跌也不能省略。趋势规则会滞后，月内突然反转仍可能承受损失，来回转向也可能被反复止在高低点之间。

为检查2025依赖，还提供2020—2024与剔除2025的月度毛收益诊断：

{DEPEND}

这张表用次月首收盘至下月首收盘的复权收益、理想化目标权重，剔除2026年11月不足整月的观察；不含佣金与整手。“剔除2025”只是重看历史月收益组合，不是删除2025后重新交易的现金账户，更不是独立样本外。

## 7. 低广度替换效果的不确定性

配对比较同月候选减原低波毛收益，按6月时间块、5000次循环重采样，保留完整月份，再汇总低广度观察：

{CI}

这是本轮固定设计下的误差范围，没有校正长期重复试验及本轮七个规则的多重比较；跨零不能说必然无效，不跨零也不能直接宣称找到永久避险规律。黄金、白银共同受贵金属行情影响，增加产品不会增加相同数量独立行情。

## 8. 白银溢价为什么必须单独看

价格p与同日单位净值N满足p=N(1+π)，因此：

$$1+R_{场内价格}=\frac{N_{终}}{N_{初}}\frac{1+\pi_{终}}{1+\pi_{初}}=(1+R_{净值})(1+R_{溢价比例变化}).$$

白银期货上涨不保证场内价格同幅上涨；溢价回落可以抵消净值收益。基金管理人亦明确提示溢价及停复牌风险：[基金公司风险公告](https://www.ubssdic.com/etlupload/20260201/202602011769932834305.pdf)。本轮银价策略按真实场内价格结算，不按基金净值买卖。silver_NAV_and_premium_monthly_bridge.csv保留逐月净值与溢价恒等式；同日净值可能事后公布或修订，仅用于事后诊断，从未作为本次交易信号。未设置看起来效果好的溢价门槛。

## 9. 如何推进

先保留原实盘。下一阶段应优先比较黄金趋势版与现金，固定当前规则，检查更早共同历史、危机后的反弹损失、不同趋势尺度的小幅扰动及真正新增行情。对白银先考虑波动与溢价风险约束，不能直接用100%白银替代防守。

本轮展示的是“降低不适合承担的风险”的可能途径，并未证明低广度时总能找到上涨资产。空仓是有意义的机会成本基准，不应为了始终持有某种资产而忽略它。

完整account_metrics.csv含收益率、年化、波动、夏普、Alpha、Beta、最大回撤、峰谷和修复日期/交易日数、未修复观察、换手、调仓频率及费用。评价无风险利率使用当时可知的中国1年期国债收益率，不是零；现金实际不计息。基准统一为510300日超额收益。全程零波动现金账户的夏普标不可计算，不能把不计息现金说成跑赢无风险资产。2010请求历史不足仍在指标表保留。

![低广度贵金属与现金对照](low_breadth_metals_cash.png)
'''
    text=text.replace('{COVER}',table(coverage)).replace('{GAPS}',str(checks['held_price_gap_records'])).replace('{SHORT}',table(shortlist.reset_index(),list(shortlist.columns))).replace('{RISK}',table(risk,['net_return','cagr','volatility','alpha','max_drawdown'])).replace('{BRIDGE}',table(bridges)).replace('{ANNUAL}',table(annual.reset_index(),RULES)).replace('{DEPEND}',table(depend,['candidate_gross','original_gross','mean_low_difference'])).replace('{CI}',table(ci,['mean_low_month_gross_difference','ci025','ci975']))
    (OUT/'低广度的黄金白银与空仓检验.md').write_text(text,encoding='utf-8');assert '{SHORT}' not in text
    print('METALS_CASH_REVIEW_READY',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
