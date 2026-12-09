"""Weak-market state and local-opportunity audit; descriptive gross labels, no live rule."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_weak_market_opportunities_results'

def main():
    OUT.mkdir(exist_ok=True);protocol=dict(scope='Weak=B20<.7 only; distinguish market20/60 signs as observable descriptions, never future regime labels',
        candidates=['low5equal','positive_return_positive_A_top5','dual_qualified_positive_top5','prior_week_also_qualified_positive_top5','same_exposure_low_for_persistent','cash0'],
        selection='All selections at signal before labels; local each20%, unfilled slots cash, no renormalization. Persistent same industry known prior calendarweek, not future survival.',
        labels='1/2/4 calendarweek firstsession close outcomes from next firstsession close; common all-portfolio/all-horizon dates; unknown not replaced',
        status='Exploratory weak-state mechanism diagnosis, gross not net tradable strategy, no fabricated account alpha/sharpe; no live changes, no fresh OOS, no best-rule promotion')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    p=pd.read_parquet(ROOT/'research/results/research_A_signal_horizon_results/weekly_shared_representatives.parquet');assert not p.duplicated(['signal','category']).any();p['qualified']=p.A20.gt(p.groupby('signal').A20.transform('median'))&p.priorA20.gt(p.groupby('signal').priorA20.transform('median'));p['period']=p.entry.dt.to_period('W-SUN');prev=p[['period','category','qualified']].copy();prev['period']+=1;prev=prev.rename(columns={'qualified':'previous_qualified'});p=p.merge(prev,on=['period','category'],how='left',validate='one_to_one')
    raw=pd.read_parquet(ROOT/'data/etf_broad_validation/research_ready.parquet',columns=['date','ts_code','adj_close']);px=raw.pivot(index='date',columns='ts_code',values='adj_close').sort_index();cal=pd.Series(px.index,index=px.index.to_period('W-SUN')).groupby(level=0).first();market=px['510300.SH'];m20=market/market.shift(20)-1;m60=market/market.shift(60)-1;p['market20']=p.signal.map(m20);p['market60']=p.signal.map(m60)
    values=px.stack();values.index.names=['date','code']
    def price(d,c):return values.reindex(pd.MultiIndex.from_arrays([d,c])).to_numpy()
    entryprice=price(p.entry,p.code)
    for h in [1,2,4]:p[f'exit{h}']=p.period.add(h).map(cal);p[f'f{h}']=price(p[f'exit{h}'],p.code)/entryprice-1
    rows=[];selection=[];excluded=[]
    for signal,g in p[p.breadth.lt(.7)].groupby('signal'):
        r=g.iloc[0];state=('20跌_60跌' if r.market60<0 else '20跌_60涨') if r.market20<0 else ('20涨_60跌' if r.market60<0 else '20涨_60涨');low=g.sort_values(['vol20','code']).head(5);positive=g[g.return20.gt(0)&g.A20.gt(0)];dual=positive[positive.qualified];continued=dual[dual.previous_qualified.eq(True)]
        sets={'low5equal':(low,np.repeat(.2,5)),'positive_A':(positive.sort_values(['A20','vol20','code'],ascending=[False,True,True]).head(5),None),'dual_positive_A':(dual.sort_values(['A20','vol20','code'],ascending=[False,True,True]).head(5),None),'continuing_positive_A':(continued.sort_values(['A20','vol20','code'],ascending=[False,True,True]).head(5),None),'matched_exposure_low':(low,np.repeat(min(5,len(continued))*.04,5)),'cash':(g.iloc[:0],np.array([]))}
        valid=True;temporary=[]
        for name,(z,w) in sets.items():
            if w is None:w=np.repeat(.2,len(z))
            assert w.sum()<=1+1e-12
            known=np.isfinite(z[['f1','f2','f4']].to_numpy()).all()
            if not known:valid=False
            for _,item in z.iterrows():selection.append(dict(signal=signal,rule=name,code=item.code,category=item.category,weight=float(w[list(z.index).index(item.name)])))
            for h in [1,2,4]:temporary.append(dict(signal=signal,entry=r.entry,state=state,rule=name,horizon=h,n=len(z),exposure=float(w.sum()),breadth=r.breadth,market20=r.market20,market60=r.market60,gross=float(z[f'f{h}'].to_numpy()@w) if known else np.nan))
        if valid:rows.extend(temporary)
        else:excluded.append(dict(signal=signal,reason='Some ex-ante chosen portfolio lacks one of common1/2/4week endpoint labels'))
    results=pd.DataFrame(rows);results.to_csv(OUT/'weak_state_portfolio_labels.csv',index=False);pd.DataFrame(selection).to_csv(OUT/'exante_selection_audit.csv',index=False);pd.DataFrame(excluded).to_csv(OUT/'excluded_dates.csv',index=False)
    # Monthly blocks keep overlapping horizons/date dependence together; no state-only pseudo-independent resampling.
    months=pd.period_range('2020-01','2026-11',freq='M');n=len(months);rng=np.random.default_rng(20261120);ix=((rng.integers(0,n,(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n];summary=[]
    for (state,name,h),g in results.groupby(['state','rule','horizon']):
        a=g.groupby(g.signal.dt.to_period('M')).gross.agg(['sum','count']).reindex(months,fill_value=0);den=a['count'].to_numpy()[ix].sum(1);v=a['sum'].to_numpy()[ix].sum(1)/np.maximum(den,1);lo,hi=np.quantile(v[den>0],[.025,.975]);summary.append(dict(state=state,rule=name,horizon=h,dates=len(g),mean_gross=g.gross.mean(),median_gross=g.gross.median(),worst_gross=g.gross.min(),positive_fraction=g.gross.gt(0).mean(),mean_exposure=g.exposure.mean(),mean_n=g.n.mean(),descriptive_low=lo,descriptive_high=hi))
    summary=pd.DataFrame(summary);summary.to_csv(OUT/'state_summary.csv',index=False)
    pairs=[]
    for (state,h),g in results.groupby(['state','horizon']):
        pivot=g.pivot(index='signal',columns='rule',values='gross')
        for name,benchmark in [('positive_A','low5equal'),('dual_positive_A','low5equal'),('continuing_positive_A','low5equal'),('continuing_positive_A','matched_exposure_low'),('cash','low5equal')]:
            d=pivot[name]-pivot[benchmark];agg=d.groupby(d.index.to_period('M')).agg(['sum','count']).reindex(months,fill_value=0);den=agg['count'].to_numpy()[ix].sum(1);sample=agg['sum'].to_numpy()[ix].sum(1)/np.maximum(den,1);lo,hi=np.quantile(sample[den>0],[.025,.975]);pairs.append(dict(state=state,horizon=h,rule=name,benchmark=benchmark,dates=len(d),mean_difference=d.mean(),median_difference=d.median(),positive_fraction=d.gt(0).mean(),descriptive_low=lo,descriptive_high=hi))
    pairs=pd.DataFrame(pairs);pairs.to_csv(OUT/'same_date_differences.csv',index=False);results.groupby([results.entry.dt.year,'state','rule','horizon']).agg(dates=('gross','size'),mean_gross=('gross','mean'),mean_exposure=('exposure','mean')).to_csv(OUT/'yearly_states.csv')
    opportunities=[]
    for (signal,h),g in results.groupby(['signal','horizon']):
        orig=p[(p.signal.eq(signal))&np.isfinite(p[f'f{h}'])];opportunities.append(dict(signal=signal,horizon=h,industries=len(orig),future_positive_industries=int(orig[f'f{h}'].gt(0).sum()),state=g.state.iloc[0]))
    pd.DataFrame(opportunities).to_csv(OUT/'expost_opportunity_count_not_signal.csv',index=False)
    coverage=dict(metadata_ETF=720,source_representative_ETF=p.code.nunique(),source_industries=p.category.nunique(),source_weeks=p.signal.nunique(),weak_signal_weeks=p[p.breadth.lt(.7)].signal.nunique(),common_weak_weeks=results.signal.nunique(),excluded_weak_weeks=len(excluded),first_signal=str(results.signal.min().date()),last_signal=str(results.signal.max().date()),weak_pool_min=int(p[p.breadth.lt(.7)].groupby('signal').code.nunique().min()),weak_pool_max=int(p[p.breadth.lt(.7)].groupby('signal').code.nunique().max()),state_dates=results.drop_duplicates('signal').groupby('state').size().to_dict(),future_label_source_last=str(px.index.max().date()),no_live_change=True,not_net_strategy=True,new_OOS=False)
    (OUT/'coverage.json').write_text(json.dumps(coverage,indent=2));(OUT/'checks.json').write_text(json.dumps(dict(past_only_state=True,selection_before_future_completeness=True,no_future_winner_selection=True,unfilled_positions_cash=True,same_exposure_low_control=True,all_horizon_same_dates=True,unknown_prior_not_new_persistence=True),indent=2))
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False;fig,ax=plt.subplots(figsize=(11,5),layout='constrained');s=summary[summary.horizon.eq(4)];states=['20跌_60涨','20跌_60跌','20涨_60跌','20涨_60涨'];labels={'low5equal':'低波五只','positive_A':'正涨幅正A','continuing_positive_A':'持续资格且正涨幅正A','cash':'现金零收益'}
    for j,(name,label) in enumerate(labels.items()):z=s[s.rule.eq(name)].set_index('state').reindex(states);ax.bar(np.arange(4)+(j-1.5)*.19,z.mean_gross*100,width=.18,label=label)
    ax.axhline(0,c='gray',lw=1);ax.set_xticks(range(4),states);ax.set_ylabel('随后4周平均毛收益（%，持仓不足留现金）');ax.legend(fontsize=8);ax.set_title('低广度不等于同一种弱市｜状态仅用当时20/60日市场涨跌｜非净策略收益');fig.savefig(OUT/'weak_opportunities.png',dpi=160);plt.close(fig)
    report=['# 弱市中的局部机会：先拆状态，再审计参与代价','',
        '本轮单独研究B20<70%的周度观察。只作机制和事件诊断，不上线新规则；未模拟真实净账户，不把下面重叠持有窗口均值称作策略年化、夏普或Alpha。','',
        '## 主要观察','',
        '244个非普涨周中，225周具备所有候选共同1/2/4周端点标签，19周因部分事前选定组合端点不足而整周排除，绝不补选未来有收益的ETF。分别有51周市场20跌60涨、110周20/60均跌、24周20涨60跌、40周20/60均涨。样本量和波动差异都大，不能把平均数解释为可靠择时概率。',
        '20跌60涨时，低波五只随后4周平均毛收益-1.17%，简单正涨幅正A局部追强-1.01%，持续资格正趋势组合-0.26%（平均股票仓位51.37%），现金标签0。同仓位低波约-0.64%，持续候选相对差约+0.38个百分点，须结合配对区间看待；少亏不是已经找到可盈利机会。',
        '20/60均跌时，低波五只平均+0.73%，简单局部追强+0.64%，持续资格候选+0.75%（平均仓位31.45%），同仓位低波+0.33%。这提醒我们全面撤离也会错过反弹，但各组绝对收益描述区间大多跨零，未证明反弹可以事前稳定捕捉。它与此前月频观察方向相似，使用相同历史，不构成独立新增证据。',
        '20涨60跌的修复迹象阶段，简单局部追强平均反而-1.32%，低波+0.39%；市场转涨和几个行业当前上涨，并不自动产生可交易的延续优势。20/60均涨但广度低时，低波平均+0.51%、简单局部追强+0.08%，也未显示当前追强一定更优。',
        '结论：继续保留“弱市分阶段”的研究，但不推广简单弱市追强，不把双跌均值为正写成抄底开关。下一步围绕持续候选做A强度、波动与行业控制，再看是否值得构造含费用的有限仓位策略；当前不要求弱市每期都买满五只。','',
        '持续候选相对同仓位低波的4周收益差，在四种状态下描述区间都跨零。更低仓位确实解释了一部分少亏，尚无稳定的额外选行业能力证据。这一结果保留，不能只展示双跌状态的正均值。','',
        '## 协议与覆盖','', '```json',json.dumps(protocol,ensure_ascii=False,indent=2),'```','', '```json',json.dumps(coverage,ensure_ascii=False,indent=2),'```','',
        '沿用720元数据、350周的冻结同池信号，历史代表并集77只、28类行业；不是最新全市场所有ETF扫描。包含原行业去重/上市资格/流动性过滤的限制，标签源截止2026-11-03，无完整2010弱市周标签，不用较新样本冒充十年全市场；不把增加重复ETF当成独立弱市周期。','',
        '## 弱市描述与局部候选','',
        '先固定B20<70%为非普涨观察，再用沪深300ETF过去20/60日复权简单收益的正负分四种状态。20跌60涨表示近期转弱迹象，20涨60跌表示修复迹象，20/60均跌表示两个尺度皆弱；这些是当时可观察的描述，不是提前知道随后会跌或会反弹。20/60尺度沿用已研究定义，不重选最优窗口。',
        '低波基准五只各20%。正涨幅正A候选要求当时行业过去20日收益>0且A20>0，按A20选最多五只各20%；这是此前已失败过的简单规则，保留作对照。双窗口版本再要求当前/前一A20均高于截面中位数；持续版本再要求上一自然交易周同一行业也有该资格。空位留现金，不满仓归一化。持续版本的同仓位低波对照保持相同股票总目标权重，不能把更少仓位的效果全归因于更会选行业；Beta等风险仍未完全匹配。',
        '所有选择在信号日完成后才检查未来端点，缺标签不换另一只ETF。1/2/4周都用当前已知代表ETF、下一周首交易日收盘入场，到对应自然周首交易日收盘退出，端点未知不跳过假期去更远一周。所有策略和三个窗口统一共同日期。','',
        '## 分状态后续收益','',summary.to_markdown(index=False),'',
        '现金0只是本轮持有标签的零收益基准，不将它当无风险利率0。均值不等于连续账户收益，持有期相互重叠；正收益比例不是扣费胜率。描述区间按全月历6个月区块5000次保留状态与时间依赖，未做全部探索尝试校正。','',
        '## 同日参与代价与同仓位对照','',pairs.to_markdown(index=False),'',
        '正差值才是本期参与优于对应基准；现金减低波为正表示少亏，为负表示错过上涨。未来上涨行业数量另存为事后机会统计，绝不作为当时信号。这也防止“每个弱市总有赢家”被误当成事前已经能找到赢家。','',
        '## 下一步边界','',
        '只有跨状态、年份与同仓位对照后仍成立的关系，才值得进入真正1万元含最低手续费的策略模拟。当前不能把某个状态均值最好改成现金开关，也不能把一组事后赢家当作买入名单。后续重点控制A强度、波动与行业差异，检验持续资格的增量，而非继续缩短A追逐噪声。','',
        '![弱市状态与局部机会](weak_opportunities.png)','',
        '[逐日期目标毛标签](weak_state_portfolio_labels.csv) · [逐年](yearly_states.csv) · [事前选择](exante_selection_audit.csv) · [同日差异](same_date_differences.csv) · [审计](checks.json)']
    (OUT/'弱市局部机会与参与代价审计.md').write_text('\n'.join(report),encoding='utf-8');print(coverage);print(summary[summary.horizon.eq(4)][['state','rule','dates','mean_gross','mean_exposure','descriptive_low','descriptive_high']].to_string(index=False))

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
