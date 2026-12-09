"""Report opportunity costs and a predeclared local sensitivity grid; do not select a winner."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research_gold_cash_robustness import GRID,CONTROLS,name

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_gold_cash_robustness_results';STORE=ROOT/'data/etf_full_history_2010'

def table(d,pct=()):
    z=d.copy()
    for c in pct:
        if c in z:z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.2%}')
    for c in z.select_dtypes('float'):z[c]=z[c].map(lambda v:'—' if pd.isna(v) else f'{v:.3f}')
    return z.to_markdown(index=False)

def main():
    m=pd.read_csv(OUT/'account_metrics.csv');n=pd.read_parquet(OUT/'account_nav.parquet');tr=pd.read_parquet(OUT/'account_trades.parquet');t=pd.read_parquet(OUT/'targets.parquet');signals=pd.read_csv(OUT/'gold_grid_signals.csv',parse_dates=['entry','signal']);cv=pd.read_csv(OUT/'dynamic_monthly_candidate_coverage.csv',parse_dates=['entry']);checks=json.loads((OUT/'checks.json').read_text(encoding='utf-8'));end=pd.Timestamp('2026-11-13');center=name(20,60)
    for (pool,rule,account,fee),g in n.groupby(['pool','rule','account','fee_case']):
        v=np.r_[10000,g.sort_values('date').value];dd=v/np.maximum.accumulate(v)-1;bottom=int(dd.argmin());peak=int(np.flatnonzero(v[:bottom+1]==v[:bottom+1].max())[-1]);m.loc[m.pool.eq(pool)&m.rule.eq(rule)&m.account.eq(account)&m.fee_case.eq(fee),'peak_to_trough_trading_days']=bottom-peak
    m.to_csv(OUT/'account_metrics.csv',index=False)
    for fee,g in tr.groupby('fee_case'):
        minimum,rate=(5,.0005) if fee=='标准费用' else (10,.001);assert np.allclose(g.fee,np.maximum(minimum,g.amount*rate))
    codes=sorted(t.code.unique());raw=pd.concat([pd.read_parquet(STORE/f'daily/{c}.parquet',columns=['date','ts_code','adj_close']) for c in codes],ignore_index=True).drop_duplicates(['date','ts_code'],keep='last');px=raw.pivot(index='date',columns='ts_code',values='adj_close');B=cv.set_index('entry').breadth;monthly=[]
    for pool,z in t.groupby('pool'):
        ee=sorted(z.entry.unique())
        for j,entry in enumerate(ee):
            entry=pd.Timestamp(entry)
            stop=pd.Timestamp(ee[j+1]) if j+1<len(ee) else end;nextB=B.at[stop] if stop in B.index else np.nan;stock=z[z.rule.eq('原低波')&z.entry.eq(entry)];stockret=stock.weight.to_numpy()@(px.loc[stop,stock.code].to_numpy()/px.loc[entry,stock.code].to_numpy()-1);marketret=px.at[stop,'510300.SH']/px.at[entry,'510300.SH']-1
            for rule,g in z[z.entry.eq(entry)].groupby('rule'):
                gross=g.weight.to_numpy()@(px.loc[stop,g.code].to_numpy()/px.loc[entry,g.code].to_numpy()-1);cash=bool(g.weight.sum()<1e-10)
                monthly.append(dict(pool=pool,entry=entry,stop=stop,rule=rule,breadth=B.at[entry],next_breadth=nextB,low=B.at[entry]<.7,cash=cash,gross=gross,stock_gross=stockret,market_gross=marketret,difference=gross-stockret,low_to_high=bool(B.at[entry]<.7 and nextB>=.7),full_month=bool(entry.to_period('M')!=end.to_period('M'))))
    monthly=pd.DataFrame(monthly);monthly.to_csv(OUT/'monthly_gross_paths.csv',index=False)
    x=monthly[monthly.rule.eq(center)&monthly.low&monthly.full_month];events=[]
    for pool,g in x.groupby('pool'):
        for sample,keep in [('全部可用历史',np.ones(len(g),bool)),('共同2020以后',g.entry.ge('2020-01-01').to_numpy())]:
            q=g.loc[keep]
            labels={'所有低广度月':np.ones(len(q),bool),'空仓且原低波上涨':q.cash&q.stock_gross.gt(0),'空仓且原低波下跌':q.cash&q.stock_gross.lt(0),'大盘上涨的低广度月':q.market_gross.gt(0),'低广度转高广度前一持有月':q.low_to_high,'持有黄金':~q.cash}
            for label,mask in labels.items():
                h=q.loc[mask];events.append(dict(pool=pool,sample=sample,event=label,months=len(h),mean_original_gross=h.stock_gross.mean(),mean_candidate_gross=h.gross.mean(),mean_difference=h.difference.mean(),sum_simple_difference=h.difference.sum(),outperform_months=int(h.difference.gt(0).sum())))
    events=pd.DataFrame(events);events.to_csv(OUT/'rebound_opportunity_cost_summary.csv',index=False)
    x.assign(missed_stock_rise=np.where(x.cash&x.stock_gross.gt(0),x.stock_gross,0.),avoided_stock_loss=np.where(x.cash&x.stock_gross.lt(0),-x.stock_gross,0.)).to_csv(OUT/'all_low_breadth_opportunity_events.csv',index=False)
    x[x.low_to_high].to_csv(OUT/'all_low_to_high_transition_months.csv',index=False)
    transition_sensitivity=[]
    for pool,g in x[x.low_to_high&x.entry.ge('2020-01-01')].groupby('pool'):
        for label,h in [('全部转强事件',g),('剔除2024九月事件',g[~g.entry.eq(pd.Timestamp('2024-09-02'))])]:
            transition_sensitivity.append(dict(pool=pool,sample=label,events=len(h),mean_original_gross=h.stock_gross.mean(),mean_candidate_gross=h.gross.mean(),mean_difference=h.difference.mean(),candidate_wins=int(h.difference.gt(0).sum())))
    pd.DataFrame(transition_sensitivity).to_csv(OUT/'transition_event_sensitivity.csv',index=False)
    common=monthly[monthly.entry.ge('2020-01-01')&monthly.full_month];rng=np.random.default_rng(20261125);paired=[]
    for pool,g in common.groupby('pool'):
        w=g.pivot(index='entry',columns='rule',values='gross').sort_index();low=g.groupby('entry').low.first().reindex(w.index).to_numpy();N=len(w);starts=rng.integers(0,N,size=(5000,int(np.ceil(N/6))));ids=((starts[:,:,None]+np.arange(6))%N).reshape(5000,-1)[:,:N]
        for benchmark in ['原低波','低广度空仓','低广度黄金']:
            a=(w[center]-w[benchmark]).to_numpy();mask=low[ids];den=mask.sum(axis=1);boot=(a[ids]*mask).sum(axis=1)[den>0]/den[den>0];lo,hi=np.quantile(boot,[.025,.975]);paired.append(dict(pool=pool,benchmark=benchmark,low_months=int(low.sum()),mean_low_gross_difference=a[low].mean(),ci025=lo,ci975=hi,search_adjusted=False))
    paired=pd.DataFrame(paired);paired.to_csv(OUT/'paired_center_rule_uncertainty.csv',index=False)
    valid=m[m.coverage.eq('complete')];standard=valid[valid.fee_case.eq('标准费用')];grid=standard[standard.rule.str.startswith('黄金趋势')].copy();grid[['short','long']]=grid.rule.str.replace('黄金趋势','').str.split('_',expand=True).astype(int)
    overview=[]
    for (pool,account),g in grid.groupby(['pool','account']):
        controls=standard[standard.pool.eq(pool)&standard.account.eq(account)].set_index('rule');base=controls.loc['原低波','net_return'];cash=controls.loc['低广度空仓','net_return'];c=g[g.rule.eq(center)].iloc[0]
        overview.append(dict(pool=pool,account=account,settings=len(g),net_min=g.net_return.min(),net_max=g.net_return.max(),net_median=g.net_return.median(),center_return=c.net_return,original_return=base,cash_return=cash,settings_beat_original=int(g.net_return.gt(base).sum()),settings_beat_cash=int(g.net_return.gt(cash).sum()),best_drawdown=g.max_drawdown.max(),worst_drawdown=g.max_drawdown.min()))
    overview=pd.DataFrame(overview);overview.to_csv(OUT/'grid_summary.csv',index=False);grid.to_csv(OUT/'grid_all_metrics.csv',index=False)
    stress=valid[valid.fee_case.eq('双倍费用')];stress.to_csv(OUT/'double_fee_accounts.csv',index=False)
    oldnav=pd.read_parquet(ROOT/'research/results/research_low_breadth_metals_cash_results/account_nav.parquet')
    for pool in ['动态全行业','2020初固定11类']:
        for label in ['近五年','近三年','近一年','六月起']:
            a=n[n.pool.eq(pool)&n.rule.eq(center)&n.account.eq(label)&n.fee_case.eq('标准费用')].sort_values('date');old=oldnav[oldnav.pool.eq(pool)&oldnav.rule.eq('黄金趋势否则现金')&oldnav.account.eq(label)].sort_values('date');assert np.allclose(a.value,old.value,atol=1e-6)
    # Uniqueness audit prevents duplicated account copies from inflating the grid.
    assert not m.duplicated(['pool','rule','account','fee_case']).any()
    # Earliest complete dynamic cash-account history, never a backfilled fixed cohort.
    earlier=standard[standard.account.isin(['2019','连续2019起'])];earlier.to_csv(OUT/'earlier_dynamic_accounts.csv',index=False)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False});fig,axes=plt.subplots(2,2,figsize=(15,10),layout='constrained')
    for ax,label in zip(axes[0],['近五年','近一年']):
        z=grid[grid.pool.eq('动态全行业')&grid.account.eq(label)].pivot(index='short',columns='long',values='net_return').reindex(index=[15,20,25],columns=[40,60,80]);a=ax.imshow(z*100,cmap='YlGnBu',aspect='auto')
        for i in range(3):
            for j in range(3):ax.text(j,i,f'{z.iloc[i,j]:.1%}',ha='center',va='center',color='white' if z.iloc[i,j]>(z.max().max()+z.min().min())/2 else 'black')
        ax.set(xticks=range(3),xticklabels=[40,60,80],yticks=range(3),yticklabels=[15,20,25],xlabel='长趋势窗口（交易日）',ylabel='短趋势窗口（交易日）',title='动态池'+label+'：扣费净收益');fig.colorbar(a,ax=ax,label='百分比')
    for rule,color in [('原低波','#2a6294'),('低广度空仓','#777777'),('低广度黄金','#d2a027'),(center,'#985e29')]:
        z=n[n.pool.eq('动态全行业')&n.rule.eq(rule)&n.account.eq('连续2019起')&n.fee_case.eq('标准费用')].sort_values('date');axes[1,0].plot(z.date,z.value,label=rule,color=color)
    axes[1,0].set(title='完整动态池延伸至2019；独立1万元',ylabel='净值（元）');axes[1,0].legend(fontsize=8);axes[1,0].grid(alpha=.15)
    e=events[events.pool.eq('动态全行业')&events['sample'].eq('共同2020以后')&events.event.isin(['空仓且原低波上涨','空仓且原低波下跌','低广度转高广度前一持有月'])];xx=np.arange(len(e));axes[1,1].bar(xx-.18,e.mean_original_gross*100,.36,label='原低波',color='#2a6294');axes[1,1].bar(xx+.18,e.mean_candidate_gross*100,.36,label='黄金20/60，否则现金',color='#985e29');axes[1,1].set(xticks=xx,xticklabels=['空仓时原低波涨','空仓时原低波跌','低转高前一持有月'],ylabel='事后事件内平均月毛收益（%）',title='收益保护与错过反弹的代价');axes[1,1].legend(fontsize=8);axes[1,1].axhline(0,color='black',lw=.5)
    fig.suptitle('黄金趋势与现金：相邻参数、反弹代价、2019扩展与真实费用压力\n高广度A不变；行情冻结至2026-11-13；非新样本外，未改实盘',fontsize=14);fig.savefig(OUT/'gold_cash_robustness.png',dpi=150);plt.close(fig)
    key=overview[overview.account.isin(['连续2019起','连续2020起','近五年','近三年','近一年','六月起'])];c20=standard[standard.rule.eq(center)&standard.account.isin(['连续2019起','近五年','近三年','近一年','六月起'])];stressview=stress[stress.account.isin(['近五年','近三年','近一年','六月起'])];annual=standard[standard.rule.isin(['原低波','低广度空仓',center])&standard.account.str.fullmatch(r'\d{4}')].pivot(index=['pool','account'],columns='rule',values='net_return')
    candidate_count=int(checks['new_accounts']);text=r'''# 黄金趋势不过关就持现金：稳健性与反弹代价

研究日期2026-11-25，价格冻结至2026-11-13。本轮不改实盘与看板；只检验上一轮黄金20/60趋势候选，没有选择参数冠军。高广度的原双因子A持续筛选与30/25/20/15/10%权重不变。

## 本轮重点发现

1. **不是只有20/60一个点有效，但也不是跨行情都稳定。** 动态池九组参数近五年净收益96.26%—155.88%，全部高于原低波53.17%及低广度空仓77.31%；近三年只有5/9组超过原策略，近一年只有3/9组超过原策略、2/9组超过现金。固定11类近五年也为9/9领先，近一年同样仅3/9领先原策略。不能因长窗口呈一片正收益，就说短窗选择已经稳健。

2. **反弹损失是实质性代价。** 共同2020以后，12个低转高前一持有月，原低波平均毛收益5.54%、中心候选1.07%，候选仅1次领先；平均少4.47个百分点。2024-09-02—10-08原低波毛收益约24.77%，候选黄金约4.06%，少20.71个百分点。该月对平均差贡献较大，但剔除后其余11次平均仍少约2.99个百分点。完整事件清单保留，不能将12次当成同质独立试验。这是不同风险预算带来的机会成本，不单凭这个差额判定防御方案无用。

3. **空仓本身没有显示强的股票择时能力。** 中心候选空仓的29个完整低广度月里，13个月原低波上涨、平均3.66%；16个月下跌、平均−2.84%。错过上涨与规避下跌的简单收益幅度合计分别约47.63与45.48个百分点，接近抵消；这些合计不是累计复利收益或实际账户金额。

4. **费用压力没有消灭长窗优势，但也没有解决近期问题。** 双倍费用下，动态近五年中心97.76%、原低波18.35%、现金65.64%；近一年中心8.58%、原低波7.75%、现金19.79%。费用差会改变相对排名，不能将全部净收益改善叫作新增择时Alpha。

5. **延长历史后仍有早期机会成本。** 2019独立账户中心19.94%，原策略30.26%；2019起连续中心281.33%，原策略233.00%。2019行业池早期只有少量行业，该段只能作额外压力而非完整全市场证明。

因此继续保留20/60候选，不更换成九组最高者。机制上，黄金趋势只判断黄金自身方向，不能判断股票是否正在修复；低广度期间完全用它取代股票，会系统性付出一部分反弹代价。下一步的股票恢复识别应独立验证，不能用“调短黄金窗口”代替这个问题。相对于原低波、现金与常持黄金的中心月毛收益改善区间仍全部跨零，未确立稳定新增预测能力。

## 1. 本轮究竟新增了什么

- 在原20/60附近预先固定9组：短窗15/20/25交易日，长窗40/60/80交易日；只有两窗累计收益都大于0才在低广度持黄金，否则现金。没有改变B20<0.7的切换条件。
- 补入动态分类纠正池2019年完整12个月，形成2019-01-02—2026-11-13的95个调仓时点；固定2020初11类不回填2019。2010请求档保留不足记录，不能声称已验证2010至今。
- 双边佣金从万五/最低5元同时加倍为千一/最低10元，实际重算现金、整手和订单，而不是从旧收益里减一笔估计费用。
- 单列空仓错过上涨、空仓避免下跌、以及广度由低转高前的持有月，明确收益保护的代价。事件标签只用于事后评价，不用于信号。

本轮新增{NEW}个现金账户，另复用96个已核验标准费用账户。统一1万元、100份、月末信号、次月首个交易日收盘、股票ETF零印花税、现金不计息、期末不强制清仓。历史国债无风险利率用于评价，不把现金实际收益设为国债收益。完整账户指标见account_metrics.csv。

## 2. 覆盖与可比性

起点目录1870只ETF、1848只有行情、673只行业候选，采用既有历史上市/退市资格与过去流动性选代表。动态候选实际71只ETF、65历史指数键、28行业、95个月、2033个行业时点，逐期5—28行业；逐月ETF/指数键/行业数、B在dynamic_monthly_candidate_coverage.csv。2019早期行业池很小，不能将该段直接推广为全市场证据；共同2020以后每期11—28行业。固定2020初11类沿用上一轮每期11类、24只历史代表ETF。黄金仍审查全部16只黄金/上海金ETF，每期合格4—16只，过去20日平均成交额最高者为代表，不混入黄金矿企股票。本轮没有加入白银，也未补成分股持仓数据。

2019扩展只使用当时已可得的信号、ETF和报价，不把2020确定的固定行业类别用于2019。目录分类、指数变更和退市产品历史仍不可能视为完美的逐期成分数据库，相关限制不能因多了数据而消失。多产品、重叠回看窗口与重复回测不是独立证据。

## 3. 公式与执行

设信号日t的黄金代表为g(t)，复权收盘价P，短长窗分别a、b：

$$T_{a,b,t}=\mathbf1\left[\frac{P_{g(t),t}}{P_{g(t),t-a}}-1>0\right]\mathbf1\left[\frac{P_{g(t),t}}{P_{g(t),t-b}}-1>0\right].$$

$$w_{黄金,t}=\mathbf1[B_t<0.7]T_{a,b,t},\qquad w_{现金,t}=\mathbf1[B_t<0.7](1-T_{a,b,t}).$$

高广度另按原A买股票ETF；月内不再调整趋势。20/60是继承的候选，不是从本轮九组中重新挑选。0是绝对收益方向边界，但“两窗同时为正”仍属需要验证的规则设计。所有信号早于成交；真实成交报价、公司行为及日净盈亏闭合已检查。

## 4. 参数附近是平台，还是只在一个点有效？

{GRID}

每行最小/最大/中位数是同一池、同一窗口、九组参数的描述，不可据此选最高值上实盘。“优于原低波/现金”的组数也不是九个独立统计检验。近五年、近三年、近一年必须同时看，尤其不能用长窗口好看来掩盖近期失效。

20/60中心规则的完整指标：

{CENTER}

2010不足及2019固定池未定义记录仍在指标表中。年度独立账户、现金基准与中心规则：

{ANNUAL}

## 5. 空仓错过了什么？

以每月首个交易日收盘至下月首个交易日收盘计算复权毛收益，最后一个不足整月的2026年11月剔除。对每个低广度持有月，记录原低波组合R低波与黄金趋势组合R候选，比较ΔR=R候选−R低波。这里是理想化目标权重，不计整手与佣金，不是实际账户金额。

{EVENTS}

上述事件并不互斥。低转高事件是“月初低广度，而下个信号达到高广度”的前一持有月；只有事后才知道是转强，不能把这张表转成提前知道反弹的交易规则。空仓且原低波上涨表示付出机会成本，空仓且其下跌表示避免损失；不能只展示后一类。

所有事件都保留在all_low_breadth_opportunity_events.csv；低转高每次具体日期与表现见all_low_to_high_transition_months.csv，可回溯个别行情是否支配平均值。小样本事件均值不是可保证的反弹收益。

## 6. 黄金过滤相对于现金、常持黄金有额外价值吗？

共同2020以后完整月，采用6个月循环时间分块、5000次重采样，估计中心规则在低广度月的平均毛收益差：

{PAIRED}

区间若跨0，现有数据不能区分正负期望差；并不等于数学上证明无效。区间未校正长期多次尝试，不能将历史反复探索称为新样本外。即使净收益改善，也可能包含减少最低佣金、风险与复利路径变化，而不全是新增择时信息。

## 7. 双倍费用之后

{STRESS}

高广度仍有股票换仓，因此候选也会受费用影响。双倍费用仅测试费用压力，不等于已经覆盖买卖价差、冲击成本、涨跌停封单或次日开盘执行误差。每笔费率、最低收费、现金取整重新检查，原实盘源文件没有修改。

## 8. 更早2019：额外行情，不冒充新样本外

{EARLY}

2019独立账户仅这一年；连续2019起为跨年持仓账户，不能把后者的年度切片当作每年重置的收益。更早ETF行业池不连续的月份没有用现金填成可运行历史。继续保留此前2015起贵金属资产背景资料，但它不等于完整行业策略回测。

## 9. 研究决策

继续冻结中心20/60规则，不根据九宫格切换到最好看的参数。不把降低回撤等同于提高所有年份收益，也不要求低广度下必须持有某种资产。下一步若检验反弹回补，应先固定只依赖当时信息的规则、对照增加换手与假反弹损失，不能拿事后低转高标签当信号。原策略与黄金候选都保留，真正后续行情单列，不改实盘或每日看板。

报告所有收益率、年化、波动、夏普、Jensen Alpha/Beta、最大回撤及峰谷/修复时间、换手与调仓日数。零波动现金窗口夏普不可计算；现金仍有相对于非零国债利率的机会成本。

![黄金现金稳健性与反弹代价](gold_cash_robustness.png)
'''
    cols=['pool','rule','account','net_return','cagr','volatility','sharpe','alpha','beta','max_drawdown','turnover','rebalance_days','fees'];pct=['net_return','cagr','volatility','alpha','max_drawdown'];kcols=['pool','account','settings','net_min','net_max','center_return','original_return','cash_return','settings_beat_original','settings_beat_cash']
    text=text.replace('{NEW}',str(candidate_count)).replace('{GRID}',table(key[kcols],['net_min','net_max','center_return','original_return','cash_return'])).replace('{CENTER}',table(c20[cols],pct)).replace('{ANNUAL}',table(annual.reset_index(),[x for x in annual.columns])).replace('{EVENTS}',table(events,['mean_original_gross','mean_candidate_gross','mean_difference','sum_simple_difference'])).replace('{PAIRED}',table(paired,['mean_low_gross_difference','ci025','ci975'])).replace('{STRESS}',table(stressview[cols],pct)).replace('{EARLY}',table(earlier[cols],pct))
    (OUT/'黄金现金的参数稳定性与反弹代价.md').write_text(text,encoding='utf-8');assert '{GRID}' not in text
    checks['center_rule_daily_NAV_reproduced']=True;checks['no_duplicate_accounts']=True;checks['fee_schedules_verified']=True;(OUT/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print('GOLD_CASH_REVIEW_READY',flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
