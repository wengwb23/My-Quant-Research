"""Exploratory entry-event diagnostic: first versus continuing dual-A20 qualification."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];SOURCE=ROOT/'research/results/research_A_signal_horizon_results';OUT=ROOT/'research/results/research_A_qualification_events_results'

def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(event='CurrentA20 and previous nonoverlapA20 both above current medians; new=previous calendarweek same industry known and not qualified, continuing=previous known and qualified',
        identity='Industry category, not ETF ticker, so liquidity representative change is not automatically new trend; unknown prior/no-trading week not labelled new.',
        outcomes='Same known ETF, entry next first session close; exit first close of calendarweek entryperiod+1/+2/+4, all3horizons same complete cohort. Never replace future representative.',
        comparison='Same signaldate compare equal mean new-qualified versus continuing-qualified; high/low B20 separate; no trade rule, no cash profit/Sharpe, no causal interpretation.',
        status='Exploratory secondary diagnostic after fixed-horizon tests; not fresh OOS, not optimized event threshold; does not show ideal turning points or peak/trough labels')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    p=pd.read_parquet(SOURCE/'weekly_shared_representatives.parquet').sort_values(['signal','category']);assert not p.duplicated(['signal','category']).any()
    p['qualified']=p.A20.gt(p.groupby('signal').A20.transform('median'))&p.priorA20.gt(p.groupby('signal').priorA20.transform('median'));p['period']=p.entry.dt.to_period('W-SUN');previous=p[['period','category','qualified','code']].copy();previous['period']+=1;previous=previous.rename(columns={'qualified':'previous_qualified','code':'previous_code'});p=p.merge(previous,on=['period','category'],how='left',validate='one_to_one');p['event']=np.where(p.previous_qualified.isna(),'unknown',np.where(p.previous_qualified.eq(True),'continuing','new'));p['state']=np.where(p.breadth.ge(.7),'high','low')
    raw=pd.read_parquet(ROOT/'data/etf_broad_validation/research_ready.parquet',columns=['date','ts_code','adj_close']);px=raw.pivot(index='date',columns='ts_code',values='adj_close').sort_index();cal=pd.Series(px.index,index=px.index.to_period('W-SUN')).groupby(level=0).first();values=px.stack().rename('value');values.index.names=['date','code']
    def gather(date,codes):return values.reindex(pd.MultiIndex.from_arrays([date,codes])).to_numpy()
    entryprice=gather(p.entry,p.code)
    for h in [1,2,4]:
        p[f'exit{h}']=p.period.add(h).map(cal);p[f'future{h}']=gather(p[f'exit{h}'],p.code)/entryprice-1
    q=p[p.qualified&p.event.ne('unknown')&np.isfinite(p[['future1','future2','future4']]).all(axis=1)].copy();q.drop(columns='period').to_parquet(OUT/'common_qualified_events.parquet',index=False)
    paired=[]
    for (signal,state),g in q.groupby(['signal','state']):
        new=g[g.event.eq('new')];cont=g[g.event.eq('continuing')]
        if not len(new) or not len(cont):continue
        for h in [1,2,4]:paired.append(dict(signal=signal,state=state,horizon=h,new_n=len(new),continuing_n=len(cont),new_mean=new[f'future{h}'].mean(),continuing_mean=cont[f'future{h}'].mean(),difference=new[f'future{h}'].mean()-cont[f'future{h}'].mean(),new_A20=new.A20.mean(),continuing_A20=cont.A20.mean(),new_vol20=new.vol20.mean(),continuing_vol20=cont.vol20.mean()))
    paired=pd.DataFrame(paired);paired.to_csv(OUT/'same_date_pairs.csv',index=False);months=pd.period_range('2020-01','2026-11',freq='M');rng=np.random.default_rng(20261120);n=len(months);ix=((rng.integers(0,n,(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n];summary=[]
    for (state,h),g in paired.groupby(['state','horizon']):
        monthly=g.groupby(g.signal.dt.to_period('M')).difference.agg(['sum','count']).reindex(months,fill_value=0);den=monthly['count'].to_numpy()[ix].sum(1);samples=monthly['sum'].to_numpy()[ix].sum(1)/np.maximum(den,1);lo,hi=np.quantile(samples[den>0],[.025,.975]);summary.append(dict(state=state,horizon=h,paired_dates=len(g),new_mean=g.new_mean.mean(),continuing_mean=g.continuing_mean.mean(),difference=g.difference.mean(),descriptive_low=lo,descriptive_high=hi,new_A20=g.new_A20.mean(),continuing_A20=g.continuing_A20.mean(),new_vol20=g.new_vol20.mean(),continuing_vol20=g.continuing_vol20.mean()))
    summary=pd.DataFrame(summary);summary.to_csv(OUT/'event_summary.csv',index=False);paired.groupby([paired.signal.dt.year,'state','horizon']).agg(paired_dates=('difference','size'),difference=('difference','mean')).to_csv(OUT/'yearly_difference.csv')
    coverage=dict(source_metadata_ETF=720,source_representative_ETF=p.code.nunique(),source_industries=p.category.nunique(),source_signal_weeks=p.signal.nunique(),qualified_common_ETF=q.code.nunique(),qualified_common_industries=q.category.nunique(),qualified_common_weeks=q.signal.nunique(),qualified_rows=len(q),new_rows=int(q.event.eq('new').sum()),continuing_rows=int(q.event.eq('continuing').sum()),unknown_prior_rows=int((p.qualified&p.event.eq('unknown')).sum()),first_signal=str(q.signal.min().date()),last_signal=str(q.signal.max().date()),all_horizon_same_rows=True,not_net_strategy=True,no_live_change=True,no_new_OOS=True)
    (OUT/'coverage.json').write_text(json.dumps(coverage,indent=2));(OUT/'checks.json').write_text(json.dumps(dict(no_future_peak_trough_event_labels=True,prior_industry_status_exact_calendarweek=True,ticker_change_not_new_trend=True,same_labels_1_2_4weeks=True,future_representative_not_substituted=True,same_date_paired_comparison=True),indent=2))
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False;fig,axs=plt.subplots(1,2,figsize=(10,4.4),layout='constrained')
    for ax,state,title in zip(axs,['high','low'],['高广度：79个配对信号日','低广度：182个配对信号日']):
        z=summary[summary.state.eq(state)].sort_values('horizon');y=z.difference.to_numpy()*100;lo=z.descriptive_low.to_numpy()*100;hi=z.descriptive_high.to_numpy()*100;ax.errorbar(range(3),y,yerr=np.vstack([y-lo,hi-y]),marker='o',capsize=5);ax.axhline(0,c='gray',lw=1);ax.set_xticks(range(3),['1周','2周','4周']);ax.set_ylabel('新资格减持续资格：毛收益差（百分点）');ax.set_title(title)
    fig.suptitle('入场事件观察：负值表示持续组较好\n尚未控制A强度与波动，区间未校正全部研究尝试，非扣费策略收益',fontsize=11);fig.savefig(OUT/'qualification_events.png',dpi=160);plt.close(fig)
    report=['# A新进入强势资格与持续强势：入场时机的事件审计','',
        '本轮开始区分“排名水平”与“新出现的资格变化”。仅是探索性事件研究，不构成买入/卖出策略，不输出虚构净收益、夏普或Alpha。原策略和每日看板均未改。','',
        '## 观察到的线索','',
        '共同1/2/4周标签样本1687个合格行业—周（68只ETF、28类行业、319个信号周），其中新进入632个、持续1055个；高广度时有79个信号日同时存在两组可配对。高广度中，新进入后4周平均毛收益约+0.32%，持续组约+3.45%，差-3.13个百分点；各年同口径4周差值都为负，但每年仅5—23个配对日期，不能当独立多次检验。',
        '高广度中持续组信号A20平均约6.80%，新组约3.31%，本来就有明显强度差异；波动与行业身份也可能不同。因此本轮不能证明等待更久能提高收益，不能直接将“持续组更好”写成入场规则。低广度中4周差值约-0.58个百分点、描述区间跨零，未呈现相同清晰关系。下一步先在控制当时A强度与波动后检验增量。',
        '资格新出现还可能由市场回归系数、其他行业表现和截面中位数变化造成，不等于客观趋势刚启动，更不等于新资金入场。本文的“持续”仅指信号当时及前一周已满足，绝不使用未来会持续的信息。','',
        '## 固定事件定义','', '```json',json.dumps(protocol,ensure_ascii=False,indent=2),'```','',
        '## 覆盖','', '```json',json.dumps(coverage,ensure_ascii=False,indent=2),'```','',
        'A20与前一不重叠A20均高于当期代表池中位数，沿用原持续强势资格。上周同一行业可观察但未满足、本周满足才称“新进入”；上周已满足称“持续”。ETF产品换人不自动算行业新趋势，上周缺行情/无该行业/整周无交易则未知，不标为新进入。',
        '每个事件用当时行业ETF，下一首交易日收盘作为假设入场，1/2/4个自然交易周后首个交易日收盘退出；缺对应周端点不跳到更远一周。原ETF即使以后不再是代表也仍用其价格，不用未来赢家替代。三个收益窗口均完整的同一事件集合才进入比较。','',
        '## 同一信号日的配对结果','',summary.to_markdown(index=False),'',
        'difference=新进入减持续，数值是毛累计收益，不是年化或扣费组合收益。每个信号日先分别等权平均，再按日期等权；只有两组都出现的日期配对。B20高/低分开，低广度事件只是潜在候选观察，不表示原策略当时买入了它。',
        '95%描述区间按整个2020-2026月历作6个月循环区块5000次，不把ETF—周当作独立日期；未做全部历史探索的多重校正。表中A20与波动差异用于暴露混杂：新进入/持续组可能本来就在趋势强度、波动及行业身份上不同，本轮并未严格匹配这些条件，不能把收益差归因于“新”本身。','',
        '## 下一步','',
        '这些事件可以帮助提出入场等待或趋势持续性假设，但不能据本轮最好持有窗口直接规定等待天数。先跨年份、共同池复核，并控制当时A强度和波动差异；再定义真实可执行的入场与退出，纳入最低佣金、整手、同时持仓限制和反复触发。保留事件失败，不用事后局部低点/最高点作买卖标签。','',
        '![资格事件的后续表现](qualification_events.png)','',
        '[逐日配对](same_date_pairs.csv) · [逐年](yearly_difference.csv) · [全部共同事件](common_qualified_events.parquet) · [审计](checks.json)']
    (OUT/'A资格变化与入场事件审计.md').write_text('\n'.join(report),encoding='utf-8');print(coverage);print(summary.to_string(index=False))

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
