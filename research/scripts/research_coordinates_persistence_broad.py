"""Broad-universe exact-calendar-week coordinate persistence versus price prediction."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/research_coordinates_persistence_broad_results'

def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(universe='Same1870catalogscreen;354effectiveETF/112benchmarktextgroups/20industry;10plus20coordinates. No new threshold search.',
        match='Exact next W-FRI calendar week. Primary sector-equal panel aggregates lagged-liquidity benchmarktext representatives. Auxiliary benchmark uses signal-date representative and follows same ETFcode into nextweek, not a future chosen representative. No filling holidays or missing features.',
        metrics='Weekly crosssection rankcorr(currentcoordinate,futurecoordinate); relative-sign persistence minus sameweek marginal-rate independence baseline; rankcorr with nextweek firstopen-lastclose return; upper minus lower third gross return using fixed rankcut, descriptive only.',
        inference='5000 circular6calendar-month shared blocks; yearly and leave-one-industry sensitivity. Reused oldhistory, not newOOS. No whole-research multiple correction; no costs/account or livechanges.',
        caveat='H rolling20-session reference overlaps acrossweeks, so state memory is partly measurement structure, not causal flow or return evidence. Coordinate sample requires future feature availability; full current-only future-return comparison also reported.')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    p=pd.read_parquet(ROOT/'research/results/research_coordinate_market_reference_results/absolute_relative_panel.parquet')
    p['ordinal']=p.period.map(lambda x:pd.Period(x,'W-FRI').ordinal)
    assert (p.entry>p.signal).all() and (p.exit>=p.entry).all()
    reps=p.sort_values(['signal','key','liquidity','code'],ascending=[True,True,False,True]).drop_duplicates(['signal','key'])
    agg={x:(x,'median' if x.startswith('P') else 'first') for x in ['P','D','H','P_relative','D_relative','H_relative']}
    sector=reps.groupby(['signal','period','ordinal','sector']).agg(**agg,next_return=('next_return','mean')).reset_index()
    frames=[]; coverage=[]
    for scope,cur,identity,future in [('sector_equal',sector,['sector'],sector),('benchmark_same_code',reps,['code'],p)]:
        cols=identity+['ordinal','signal','P','D','H','P_relative','D_relative','H_relative']
        nxt=future[cols].copy();nxt.ordinal-=1;nxt=nxt.rename(columns={x:'future_'+x for x in cols if x not in identity+['ordinal']})
        assert not nxt.duplicated(identity+['ordinal']).any()
        z=cur.merge(nxt,on=identity+['ordinal'],validate='one_to_one')
        assert (z.future_signal.map(lambda x:pd.Period(x,'W-FRI').ordinal)-z.ordinal==1).all()
        assert (z.future_signal>z.signal).all()
        z['scope']=scope;frames.append(z)
        coverage.append(dict(scope=scope,current_rows=len(cur),matched_rows=len(z),current_weeks=cur.signal.nunique(),matched_weeks=z.signal.nunique(),products=z.code.nunique() if 'code' in z else None,industries=z.sector.nunique(),first_signal=str(z.signal.min().date()),last_signal=str(z.signal.max().date()),last_future_signal=str(z.future_signal.max().date())))
    paired=pd.concat(frames,ignore_index=True);paired.to_parquet(OUT/'adjacent_week_panel.parquet',index=False)
    rows=[];fullrows=[]
    def metrics(g,axis):
        x=g[axis]; y=g['future_'+axis]; a=g[axis+'_relative'].gt(0);b=g['future_'+axis+'_relative'].gt(0)
        q=x.rank(pct=True);lo=q<=1/3;hi=q>2/3
        return dict(state_rank_IC=x.corr(y,method='spearman'),relative_same_sign=(a==b).mean(),independent_same_sign=a.mean()*b.mean()+(1-a.mean())*(1-b.mean()),sign_excess=(a==b).mean()-(a.mean()*b.mean()+(1-a.mean())*(1-b.mean())),return_IC=x.corr(g.next_return,method='spearman'),upper_lower_return=g.loc[hi,'next_return'].mean()-g.loc[lo,'next_return'].mean())
    for (scope,signal),g in paired.groupby(['scope','signal']):
        if len(g)<6:continue
        for axis in ['P','D','H']:rows.append(dict(scope=scope,signal=signal,axis=axis,n=len(g),**metrics(g,axis)))
    for scope,g in [('sector_equal',sector),('benchmark_same_code',reps)]:
        for signal,z in g.groupby('signal'):
            if len(z)<6:continue
            for axis in ['P','D','H']:fullrows.append(dict(scope=scope,signal=signal,axis=axis,n=len(z),return_IC=z[axis].corr(z.next_return,method='spearman')))
    r=pd.DataFrame(rows);r.to_csv(OUT/'weekly_metrics.csv',index=False);pd.DataFrame(fullrows).to_csv(OUT/'full_current_return_IC.csv',index=False)
    cal=pd.period_range(p.signal.min(),p.signal.max(),freq='M').astype(str);n=len(cal);rng=np.random.default_rng(2026111904)
    ids=((rng.integers(n,size=(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
    def ci(g,col):
        t=g.assign(month=g.signal.dt.to_period('M').astype(str)).groupby('month')[col].agg(['sum','count']).reindex(cal,fill_value=0)
        den=t['count'].to_numpy()[ids].sum(1);v=np.divide(t['sum'].to_numpy()[ids].sum(1),den,out=np.full(5000,np.nan),where=den>0)
        return np.nanquantile(v,[.025,.975])
    summaries=[]
    for (scope,axis),g in r.groupby(['scope','axis']):
        for metric in ['state_rank_IC','relative_same_sign','independent_same_sign','sign_excess','return_IC','upper_lower_return']:
            lo,hi=ci(g,metric);summaries.append(dict(scope=scope,axis=axis,metric=metric,weeks=g[metric].notna().sum(),mean=g[metric].mean(),ci_low=lo,ci_high=hi))
    s=pd.DataFrame(summaries);s.to_csv(OUT/'summary.csv',index=False)
    fullsummary=[]
    for (scope,axis),g in pd.DataFrame(fullrows).groupby(['scope','axis']):
        lo,hi=ci(g,'return_IC');fullsummary.append(dict(scope=scope,axis=axis,weeks=len(g),mean=g.return_IC.mean(),ci_low=lo,ci_high=hi))
    fs=pd.DataFrame(fullsummary);fs.to_csv(OUT/'full_current_summary.csv',index=False)
    r.assign(year=r.signal.dt.year).groupby(['scope','axis','year']).agg(weeks=('signal','size'),state_rank_IC=('state_rank_IC','mean'),sign_excess=('sign_excess','mean'),return_IC=('return_IC','mean'),upper_lower_return=('upper_lower_return','mean')).to_csv(OUT/'yearly.csv')
    coverage=pd.DataFrame(coverage);coverage.to_csv(OUT/'coverage.csv',index=False)
    paired.groupby(['scope',paired.signal.dt.year]).agg(rows=('signal','size'),weeks=('signal','nunique'),industries=('sector','nunique')).to_csv(OUT/'coverage_yearly.csv')
    loo=[]
    primary=paired[paired.scope.eq('sector_equal')]
    for excluded in sorted(primary.sector.unique()):
        weekly=[]
        for signal,g in primary[primary.sector.ne(excluded)].groupby('signal'):
            if len(g)<6:continue
            for axis in ['P','D','H']:weekly.append(dict(axis=axis,**metrics(g,axis)))
        for axis,g in pd.DataFrame(weekly).groupby('axis'):loo.append(dict(excluded=excluded,axis=axis,state_rank_IC=g.state_rank_IC.mean(),sign_excess=g.sign_excess.mean(),return_IC=g.return_IC.mean()))
    pd.DataFrame(loo).to_csv(OUT/'leave_one_industry.csv',index=False)
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axs=plt.subplots(1,3,figsize=(13,4.4),layout='constrained')
    for ax,metric,title in zip(axs,['state_rank_IC','sign_excess','return_IC'],['下一周坐标排名是否延续','相对状态同号率：超出基准部分','与下一周价格收益的排名相关']):
        v=s[(s.scope=='sector_equal')&(s.metric==metric)].set_index('axis').loc[['P','D','H']]
        ax.errorbar(np.arange(3),v['mean'],yerr=[v['mean']-v.ci_low,v.ci_high-v['mean']],fmt='o',capsize=5,color='#357ea0');ax.axhline(0,c='gray',lw=1);ax.set_xticks(range(3),['P 价格','D 扩散','H 热度']);ax.set_title(title,fontsize=11)
    fig.suptitle('同一行业、严格相邻周：状态持续 ≠ 收益持续\n行业等权；95%区间使用6日历月区块；旧历史探索，未作多重校正',fontsize=12)
    fig.savefig(OUT/'persistence_vs_returns.png',dpi=165);plt.close(fig)
    audit=json.loads((ROOT/'research/results/research_coordinates_broad_universe_results/coverage_summary.json').read_text(encoding='utf-8'))
    lines=['# 三坐标的持续性：状态记忆与收益信息分开检验','',
        '## 固定问题与样本','',
        '不挑最佳状态路径、不优化窗口或阈值。使用前轮10%+20%制度坐标与相同广泛ETF池。逐行业匹配严格相邻自然周，空周、节假日导致的不足4交易日周、缺失特征均不跨越填补。',
        '', '全目录覆盖与排除沿用如下审计；每周ETF先满足至少61条历史报价等既有条件，基准文本代表按信号前流动性选取，行业特征是历史行业归属代理，并非实际ETF持仓。','', '```json',json.dumps(audit,ensure_ascii=False,indent=2),'```','',
        coverage.to_string(index=False),'',
        '主检验按行业等权：每周先取基准文本代表，再汇总行业。辅助检验跟踪当周代表的同一ETF代码至下周，即使下周流动性代表更换，也不换成未来选出的代表。文本组不是已核实独立指数代码；行业汇总的产品组成仍会变化。','',
        '## 指标含义','',
        '- state_rank_IC：当周与下一周相同坐标的截面Spearman相关。高值表示相对排名有记忆，不表示收益有延续。',
        '- relative_same_sign：减去各周市场参照后，同一行业两周正负状态相同的比例。',
        '- independent_same_sign：保持两周正状态比例不变、假设跨周独立时，同号概率 a*b+(1-a)*(1-b)。避免把多数行业都在同侧误认为记忆。',
        '- sign_excess：实际同号率减上述基准；是同周横截面的描述基准，未剥离行业固定特征。',
        '- return_IC：当周坐标与下周首日开盘至末日收盘收益的截面排名相关。',
        '- upper_lower_return：当周坐标上三分之一与下三分之一ETF/行业下一周平均毛收益之差。仅诊断，非可执行多空账户。','',
        '## 结果','',s.to_string(index=False),'',
        '## 主要发现与样本选择复核','',
        '行业等权下，H跨周排名相关0.475（95%区间0.442—0.506），相对市场同号率68.4%，独立比例基准50.2%，超出18.2个百分点。2022—2026各年H排名相关0.441—0.498，剔除任一行业后0.466—0.485。说明热度有状态记忆；行业固定特性和滚动基准重叠仍未完全排除。',
        'H与下周收益的相关为-0.025（区间-0.077—0.025），辅助文本代表为+0.010（区间-0.035—0.054）；不能将热度延续解释成赚钱延续。',
        'P、D的跨周排名相关分别约-0.036、-0.046；相对同号率均约49%，未高于比例基准。它们不支持简单的周度持续性假设。匹配子样本的负向收益信息只是探索结果，不直接生成反向策略。',
        '全部193个当周有效周的收益信息如下，不额外要求下周坐标存在。相比169周相邻匹配，区间可能不同；不能只展示更显著的子样本。','',fs.to_string(index=False),'',
        '![状态记忆与收益信息](persistence_vs_returns.png)','',
        '## 解释边界','',
        'H使用的此前20交易日均值在相邻周有重叠，交易热度的记忆部分来自测量结构，也可能来自持续活跃时期；不能据此认定资金在持续买入。P/D只描述末两日价格与周内参与变化，跨周不共用同一日的涨跌结果。',
        '持续性样本要求下周特征存在，因此含后续可观察性选择；另存全部当周有效样本的收益IC，不能把缺少下周特征者当成零。旧底层样本本身也要求下周收益可观察，退市/缺失和历史行业版本偏差仍存在。',
        '置信区间5000次6日历月循环区块重采样；按年份和逐一剔除行业另存。没有整条研究路径的多重校正，无新增真正样本外，不以本轮最好结果修改规则。',
        '纯坐标诊断未模拟费用、整手、资金账户、换手及调仓，故不报告账户年化、夏普、alpha/beta或回撤；实盘和每日看板不变。','',
        '[逐周](weekly_metrics.csv) · [逐年](yearly.csv) · [逐期覆盖](coverage_yearly.csv) · [留一行业](leave_one_industry.csv) · [全部当周样本收益信息](full_current_return_IC.csv)']
    (OUT/'三坐标的持续性检验.md').write_text('\n'.join(lines),encoding='utf-8')
    (OUT/'checks.json').write_text(json.dumps(dict(exact_adjacent_calendar_weeks=True,same_code_followup_verified=True,entry_after_signal=True,no_live_change=True,paired_rows=len(paired)),indent=2))
    print(coverage.to_string(index=False));print(s[s.metric.isin(['state_rank_IC','sign_excess','return_IC'])].to_string(index=False))

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
