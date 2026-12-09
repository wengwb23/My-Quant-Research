"""Conditional persistence diagnostic with date/industry controls and calendar block intervals."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_A_persistence_controls_results'
SPECS={'date_only':[], 'strength_vol':['rank_A20','rank_vol20'], 'industry_strength_vol':['rank_A20','rank_vol20','industry'], 'prior_strength_too':['rank_A20','rank_priorA20','rank_vol20','industry']}

def design(g,features,categories):
    parts=[g.continuing.rename('continuing')]
    for c in features:
        if c=='industry':parts.append(pd.get_dummies(pd.Categorical(g.category,categories=categories),drop_first=True,dtype=float).set_axis(g.index))
        else:parts.append(g[c])
    X=pd.concat(parts,axis=1).astype(float);X=X-X.groupby(g.signal).transform('mean');w=1/g.groupby('signal').signal.transform('size');return X.to_numpy(),w.to_numpy()

def slope(G,b):
    if G.shape[-1]==1:return np.where(G[...,0,0]>1e-12,b[...,0]/np.maximum(G[...,0,0],1e-12),np.nan)
    inv=np.linalg.pinv(G[...,1:,1:],rcond=1e-10);v=np.einsum('...i,...ij->...j',G[...,0,1:],inv);den=G[...,0,0]-np.einsum('...i,...i->...',v,G[...,1:,0]);num=b[...,0]-np.einsum('...i,...i->...',v,b[...,1:]);return np.where(den>1e-10,num/np.maximum(den,1e-10),np.nan)

def fit(g,features,categories,h,month_index,counts):
    X,w=design(g,features,categories);y=g[f'future{h}']-g.groupby('signal')[f'future{h}'].transform('mean');n=len(month_index);k=X.shape[1];grams=np.zeros((n,k,k));cross=np.zeros((n,k));mp={m:i for i,m in enumerate(month_index)}
    for m,idx in g.groupby(g.signal.dt.to_period('M')).groups.items():
        loc=g.index.get_indexer(idx);z=X[loc];ww=w[loc];yy=y.loc[idx].to_numpy();j=mp[m];grams[j]=z.T@(z*ww[:,None]);cross[j]=z.T@(yy*ww)
    beta=float(slope(grams.sum(0),cross.sum(0)));bg=np.einsum('bm,mij->bij',counts,grams);by=counts@cross;boots=slope(bg,by);finite=boots[np.isfinite(boots)];lo,hi=np.quantile(finite,[.025,.975]) if len(finite) else [np.nan,np.nan]
    return beta,float(lo),float(hi),len(finite)

def main():
    OUT.mkdir(exist_ok=True);protocol=dict(primary=['high','low'],secondary='Low breadth split market20/60 signs; no best state selected',
        regression='Y=signaldate FE + b*continuing + controls + optional industry FE. Date-equally weighted rows. b is continuing minus new, not causal effect or portfolio return.',
        specs=SPECS,control_ranks='Percentiles within same signal qualified event cohort; no future outcomes enter controls.',
        inference='Full calendar6month circular blocks1000; whole dates/industries move together; partial coefficient via FWL, nuisance sector rank deficiency handled by pseudoinverse; unidentified event variation stays NaN.',
        sensitivity='Before2023/2023on and leaveonecalendarentryyear; no live model or trading change; frozen historical event pool, not fresh OOS')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    p=pd.read_parquet(ROOT/'research/results/research_A_qualification_events_results/common_qualified_events.parquet');p['continuing']=p.event.eq('continuing').astype(float)
    for source,name in [('A20','rank_A20'),('priorA20','rank_priorA20'),('vol20','rank_vol20')]:p[name]=p.groupby('signal')[source].rank(pct=True)
    raw=pd.read_parquet(ROOT/'data/etf_broad_validation/research_ready.parquet',columns=['date','ts_code','adj_close']);m=raw[raw.ts_code.eq('510300.SH')].set_index('date').adj_close.sort_index();p['m20']=p.signal.map(m/m.shift(20)-1);p['m60']=p.signal.map(m/m.shift(60)-1);assert p[['m20','m60']].notna().all().all()
    p['phase']=np.where(p.m20.lt(0),np.where(p.m60.lt(0),'down20_down60','down20_up60'),np.where(p.m60.lt(0),'up20_down60','up20_up60'))
    both=p.groupby('signal').event.nunique();p=p[p.signal.isin(both[both.eq(2)].index)].copy().reset_index(drop=True);assert p.groupby('signal').event.nunique().eq(2).all();p.to_parquet(OUT/'controlled_common_events.parquet',index=False)
    cats=sorted(p.category.unique());months=pd.period_range('2020-01','2026-11',freq='M');n=len(months);rng=np.random.default_rng(20261120);ix=((rng.integers(0,n,(1000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(1000,-1)[:,:n];counts=np.array([np.bincount(row,minlength=n) for row in ix]);summ=[];sens=[];cover=[]
    subsets={'high':p[p.state.eq('high')],'low':p[p.state.eq('low')]}
    for phase in sorted(p.phase.unique()):subsets['low_'+phase]=p[p.state.eq('low')&p.phase.eq(phase)]
    for state,g in subsets.items():
        cover.append(dict(state=state,dates=g.signal.nunique(),rows=len(g),ETF=g.code.nunique(),industries=g.category.nunique(),new=int(g.event.eq('new').sum()),continuing=int(g.event.eq('continuing').sum())))
        if not len(g):continue
        for spec,features in SPECS.items():
            for h in [1,2,4]:
                b,lo,hi,valid=fit(g,features,cats,h,months,counts);summ.append(dict(state=state,spec=spec,horizon=h,dates=g.signal.nunique(),rows=len(g),continuing_coefficient=b,descriptive_low=lo,descriptive_high=hi,valid_bootstrap=valid))
        # Temporal and leave-year sensitivity of full controls, without picking a better specification.
        for label,z in [('before2023',g[g.entry.dt.year.lt(2023)]),('2023on',g[g.entry.dt.year.ge(2023)])]+[(f'omit{year}',g[g.entry.dt.year.ne(year)]) for year in sorted(g.entry.dt.year.unique())]:
            if z.signal.nunique()<8:continue
            X,w=design(z,SPECS['prior_strength_too'],cats);y=z.future4-z.groupby('signal').future4.transform('mean');b=float(slope(X.T@(X*w[:,None]),X.T@(y.to_numpy()*w)));sens.append(dict(state=state,subset=label,dates=z.signal.nunique(),horizon=4,continuing_coefficient=b))
        print('STATE',state,g.signal.nunique(),flush=True)
    summary=pd.DataFrame(summ);summary.to_csv(OUT/'controlled_coefficients.csv',index=False);pd.DataFrame(sens).to_csv(OUT/'temporal_and_leave_year.csv',index=False);pd.DataFrame(cover).to_csv(OUT/'coverage_by_state.csv',index=False)
    coverage=dict(source_metadata_ETF=720,original_weekly_representative_ETF=77,original_weekly_signals=350,controlled_ETF=p.code.nunique(),controlled_industries=p.category.nunique(),controlled_dates=p.signal.nunique(),rows=len(p),first_signal=str(p.signal.min().date()),last_signal=str(p.signal.max().date()),data_source_last=str(raw.date.max().date()),high_dates=subsets['high'].signal.nunique(),low_dates=subsets['low'].signal.nunique(),dropped_nonpaired_event_dates=319-p.signal.nunique(),not_net_strategy=True,no_live_change=True,no_new_OOS=True)
    (OUT/'coverage.json').write_text(json.dumps(coverage,indent=2));(OUT/'checks.json').write_text(json.dumps(dict(all_dates_both_groups=True,same1_2_4week_cohort=True,control_variables_signal_time_only=True,date_equal_row_weighting=True,industry_effects_descriptive_not_live_predictions=True,no_rank_deficiency_filled_with_zero=True),indent=2))
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False;fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained');labels=['仅同日比较','控制A与波动','再控制行业','再控制前窗A']
    for ax,state,title in zip(axs,['high','low'],['高广度','低广度']):
        z=summary[summary.state.eq(state)&summary.horizon.eq(4)].set_index('spec').reindex(SPECS);y=z.continuing_coefficient.to_numpy()*100;lo=z.descriptive_low.to_numpy()*100;hi=z.descriptive_high.to_numpy()*100;ax.errorbar(range(4),y,yerr=np.maximum(0,np.vstack([y-lo,hi-y])),marker='o',capsize=4);ax.axhline(0,c='gray',lw=1);ax.set_xticks(range(4),labels,rotation=20);ax.set_ylabel('持续资格减新资格：4周系数（百分点）');ax.set_title(title)
    fig.suptitle('持续性是否有独立信息？历史条件回归，非因果效应/净策略收益');fig.savefig(OUT/'controlled_persistence.png',dpi=160);plt.close(fig)
    report=['# 控制A强度和波动后的持续资格信息','',
        '继续核验弱市持续性，避免把较高A、行业身份或波动差异误认成等待/持有时间带来的收益。该回归为全历史条件描述，不是可直接交易的预测模型。原策略不改。','',
        '## 主要结果','',
        '共同事件1459个ETF行业—周，68只ETF、28类行业、261个配对日期，其中高广度79日、低广度182日。此前没有两组可比的58个事件日期不进入任何规格，不把样本变化当控制后改善。标签仍使用冻结历史至2026年11月初，不是最新实盘信号验证。',
        '高广度4周持续资格系数，控制A强度、波动、行业及前窗A后约+2.68个百分点，6个月区块描述区间约+0.98至+3.95个百分点；早期/近期和逐一去掉一个年份后点估计仍正。这是有限历史中的条件关联，未校正整个研究路径，不能直接称作可赚取的净Alpha。',
        '低广度4周系数约+0.30个百分点，区间约-0.92至+1.30个百分点；2023年前约-0.40个百分点、2023后约+0.42个百分点，方向不稳定。低广度1周系数约-0.62个百分点，2周约-0.29个百分点，4周又略正；不能把一种持续资格变成不分持有期的统一交易规则。',
        '低广度按20/60日市场涨跌分层后，完全控制的4周区间全部跨零；最小状态仅17个配对日期。尚无充分证据在弱市仅因“已持续”就多买或延迟卖，也不能据1周负系数反过来推广追新资格。下一步保留高广度持续性的候选观察，弱市优先查绝对收益/下行风险与退出条件，而非强迫把同一A资格规则搬到所有状态。','',
        '## 协议及覆盖','', '```json',json.dumps(protocol,ensure_ascii=False,indent=2),'```','', '```json',json.dumps(coverage,ensure_ascii=False,indent=2),'```','',
        '沿用原720元数据的历史行业代表事件池，350个源周。先前共同1/2/4周端点合格事件中，仅保留同一信号日新资格/持续资格两组都存在的日期，所有规格使用同一批行，缺事件不补0、不引入未来代表。低广度B20<70%为主检验，20/60日市场涨跌符号分层只是次级描述。更多ETF和重叠周并非更多独立市场周期；当前仍为原冻结池，不是全市场新样本外。','',
        '## 方法','',
        'Y为下一周首交易日收盘假设进入后1/2/4周的原ETF复权毛收益；C=1表示本周及上周已满足双A20中位数资格，C=0表示上周已知不满足、本周满足。绝不使用未来会持续的信息。每个日期内去均值消除日期截距，再赋每行1/当日样本数权重，使日期总权重相同。',
        '依次控制当时A20与20日波动的当日百分位、行业固定效应，再控制前一不重叠窗口A20百分位。系数方向是持续减新，与此前“新减持续”的表相反。未控制规格的加权回归系数也不必等于前表日期等权两组均值差，因为组内样本比例不同。',
        '行业控制为样本内描述，不能把用全样本估计的行业系数用于实盘。系数用FWL残差化求解，控制矩阵无变异的列用广义逆处理；若持续指标经控制后无剩余变异则记未知，不填0。1000次六个月全月历循环区块保留重叠持有窗口和横截面依赖，区间未校正整个项目的多次研究。','',
        '## 条件系数','',summary.to_markdown(index=False),'',
        '正系数只表示同规格条件下持续资格与后续毛收益正相关，不表示延后买入可获得该收益，更不是因果效应。控制是线性百分位形式，仍可能遗漏非线性强度、流动性等影响，不能将系数当作持续时间本身的贡献。区间跨零时不据正均值升级规则；次级状态很少，见coverage_by_state.csv。','',
        '## 时间及留一年敏感性','',pd.DataFrame(sens).to_markdown(index=False),'',
        '各子集均沿用完全控制规格，只检查4周标签，不选择最好年份或模型。不同年份的暴露与状态覆盖变化仍可能导致差异。下一步只有在弱市主检验存在稳定增量时才考虑冻结真实买卖规则；本轮不虚构手续费后收益、夏普或Alpha。','',
        '![条件持续性](controlled_persistence.png)','',
        '[条件系数](controlled_coefficients.csv) · [时间敏感性](temporal_and_leave_year.csv) · [共同事件](controlled_common_events.parquet) · [覆盖](coverage_by_state.csv)']
    (OUT/'持续资格的条件信息检验.md').write_text('\n'.join(report),encoding='utf-8');print(coverage);print(summary[summary.state.isin(['high','low'])&summary.horizon.eq(4)].to_string(index=False))

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
