"""Common-panel heat memory diagnostics, including chronological sector centering."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/research_heat_memory_mechanism_results'

def main():
    f=pd.read_parquet(OUT/'sector_features.parquet').sort_values(['sector','signal']);f['ordinal']=f.period.map(lambda q:pd.Period(q,'W-FRI').ordinal)
    measures=['H','L','G','Hc','Lc','Gc']
    for sector,g in f.groupby('sector'):
        for row in g.itertuples():
            past=g[g.signal.lt(row.signal)&g.signal.ge(row.signal-pd.Timedelta(weeks=52))]
            for col in ['H','L','G']:
                f.loc[row.Index,col+'c']=getattr(row,col)-past[col].mean() if past[col].notna().sum()>=26 else np.nan
    reps=pd.read_parquet(ROOT/'research/results/research_coordinates_broad_universe_results/benchmark_text_representatives.parquet')
    returns=reps.groupby(['signal','sector']).next_return.mean().rename('next_return').reset_index();f=f.merge(returns,on=['signal','sector'],validate='one_to_one')
    lag=f[['sector','ordinal','signal']+measures].copy();lag.ordinal+=1;lag=lag.rename(columns={x:'lag_'+x for x in ['signal']+measures})
    z=f.merge(lag,on=['sector','ordinal'],validate='one_to_one').dropna(subset=measures+['lag_'+x for x in measures]);z=z.groupby('signal').filter(lambda x:len(x)>=6)
    assert (z.signal>z.lag_signal).all()
    z.to_parquet(OUT/'common_panel.parquet',index=False)
    rows=[]
    for signal,g in z.groupby('signal'):
        for m in measures:rows.append(dict(signal=signal,measure=m,n=len(g),memory_IC=g[m].corr(g['lag_'+m],method='spearman'),return_IC=g[m].corr(g.next_return,method='spearman')))
    r=pd.DataFrame(rows);r.to_csv(OUT/'weekly_metrics.csv',index=False)
    cal=pd.period_range(f.signal.min(),f.signal.max(),freq='M').astype(str);n=len(cal);rng=np.random.default_rng(2026111907)
    ids=((rng.integers(n,size=(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
    def ci(g,col):
        t=g.assign(month=g.signal.dt.to_period('M').astype(str)).groupby('month')[col].agg(['sum','count']).reindex(cal,fill_value=0);den=t['count'].to_numpy()[ids].sum(1)
        v=np.divide(t['sum'].to_numpy()[ids].sum(1),den,out=np.full(5000,np.nan),where=den>0);return np.nanquantile(v,[.025,.975])
    rows=[]
    for measure,g in r.groupby('measure'):
        for metric in ['memory_IC','return_IC']:
            lo,hi=ci(g,metric);rows.append(dict(measure=measure,metric=metric,weeks=len(g),mean=g[metric].mean(),ci_low=lo,ci_high=hi))
    s=pd.DataFrame(rows);s.to_csv(OUT/'summary.csv',index=False)
    changes=[]
    for a,b in [('Hc','H'),('Lc','L'),('Gc','G'),('G','H')]:
        for metric in ['memory_IC','return_IC']:
            x=r[r.measure.eq(a)].set_index('signal')[metric]-r[r.measure.eq(b)].set_index('signal')[metric];g=x.rename('difference').reset_index();lo,hi=ci(g,'difference');changes.append(dict(comparison=a+'-'+b,metric=metric,difference=x.mean(),ci_low=lo,ci_high=hi))
    pd.DataFrame(changes).to_csv(OUT/'paired_changes.csv',index=False)
    r.assign(year=r.signal.dt.year).groupby(['measure','year']).agg(weeks=('signal','size'),memory_IC=('memory_IC','mean'),return_IC=('return_IC','mean')).to_csv(OUT/'yearly.csv')
    null=pd.read_parquet(OUT/'synthetic_heat.parquet');null['ordinal']=null.signal.map(lambda q:pd.Period(q,'W-FRI').ordinal)
    previous=null[['simulation','sector','ordinal','H_null']].copy();previous.ordinal+=1;previous=previous.rename(columns={'H_null':'lag_H_null'})
    null=null.merge(previous,on=['simulation','sector','ordinal'],validate='one_to_one').merge(z[['signal','sector']],on=['signal','sector'],validate='many_to_one')
    assert null[['H_null','lag_H_null']].notna().all().all()
    nullmetrics=[]
    for (sim,signal),g in null.groupby(['simulation','signal']):nullmetrics.append(dict(simulation=sim,signal=signal,memory_IC=g.H_null.corr(g.lag_H_null,method='spearman')))
    nm=pd.DataFrame(nullmetrics);nm.to_csv(OUT/'null_weekly_metrics.csv',index=False);ns=nm.groupby('simulation').memory_IC.mean();ns.to_csv(OUT/'null_simulation_summary.csv')
    actual=float(s[(s.measure=='H')&(s.metric=='memory_IC')]['mean'].iloc[0]);reference=dict(simulations=len(ns),actual_H_memory=actual,null_median=float(ns.median()),null_p05=float(ns.quantile(.05)),null_p95=float(ns.quantile(.95)),reference_fraction_below_actual=float(ns.lt(actual).mean()))
    (OUT/'null_reference.json').write_text(json.dumps(reference,indent=2))
    loo=[]
    for excluded in z.sector.unique():
        for measure in measures:
            vals=[g[measure].corr(g['lag_'+measure],method='spearman') for _,g in z[z.sector.ne(excluded)].groupby('signal') if len(g)>=6]
            loo.append(dict(excluded=excluded,measure=measure,memory_IC=np.nanmean(vals)))
    pd.DataFrame(loo).to_csv(OUT/'leave_one_industry.csv',index=False)
    coverage=dict(source_ETFs=354,source_text_groups=112,source_industries=20,common_industries=z.sector.nunique(),common_weeks=z.signal.nunique(),common_rows=len(z),first_signal=str(z.signal.min().date()),last_signal=str(z.signal.max().date()),quote_cutoff='2026-11-13',minimum_prior_observations=26)
    (OUT/'coverage.json').write_text(json.dumps(coverage,indent=2));z.groupby(z.signal.dt.year).agg(rows=('sector','size'),weeks=('signal','nunique'),sectors=('sector','nunique')).to_csv(OUT/'coverage_yearly.csv')
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axs=plt.subplots(1,3,figsize=(13,4.4),layout='constrained')
    for ax,metric,title in zip(axs[:2],['memory_IC','return_IC'],['相邻周排名的持续性','与随后一周收益的排名相关']):
        q=s[s.metric.eq(metric)].set_index('measure').loc[measures];ax.errorbar(range(6),q['mean'],yerr=[q['mean']-q.ci_low,q.ci_high-q['mean']],fmt='o',capsize=4);ax.axhline(0,c='gray',lw=1);ax.set_xticks(range(6),measures);ax.set_title(title,fontsize=11)
    axs[2].hist(ns,bins=15,color='#9cb9ce');axs[2].axvline(actual,color='#b44d40',label='真实H');axs[2].set_title('打乱日序后H持续性的100次参照',fontsize=10);axs[2].legend();axs[2].set_xlabel('平均跨周排名相关')
    fig.suptitle('H：异常换手；L：换手水平；G：周环比；c：减去本行业此前一年均值\n同一行业—周样本；区间为6日历月区块95%区间；旧历史诊断',fontsize=11)
    fig.savefig(OUT/'heat_memory_mechanism.png',dpi=165);plt.close(fig)
    lines=['# H的记忆来自哪里：水平、周环比与时间顺序','',
        '## 公式与共同样本','',
        '对当周相同普通同行股票，令w_j,t为本周日换手率均值，b_j,t为周前20交易日均值，v_j,t为上一自然周同股票日换手均值。原H=median_j log(w/b)；L=median_j log(w)；G=median_j log(w/v)。G要求上周至少4交易日、行情换手完整，至少5股、有效覆盖80%。股票集合按当前周规则确定，行业归属及真实10%/20%制度、非收盘涨停筛选沿用原定义。',
        '行业去均值版本Hc/Lc/Gc：当前值减去该行业此前52自然周有效观测均值，至少26条，不含当前或未来。它是历史水平控制，不保证剥离所有行业特性。六种测量必须在完全相同行业—周和严格相邻周同时有效。',
        'L是换手水平，容易受行业、公司固有交易特征影响；G是周环比，不使用20日基准，但相邻G共用中间周，天然可能产生负相关，因此不能将H与G差异全归因于H造假。','', '```json',json.dumps(coverage,ensure_ascii=False,indent=2),'```','',
        '全目录1870项的筛选和排除沿用[广泛池审计](../research_coordinates_broad_universe_results/三坐标扩池检验.md)，源池354ETF/112基准文本组/20行业；每周按当时事前流动性取代表并行业等权。实际指标来源是股票同行，行业ETF共同暴露不计作新增独立观察；未在本轮声称全市场ETF适用。','',
        '## 同样本结果','',s.to_string(index=False),'',
        '## 如何解释','',
        '1. 原始换手水平L的跨周排名相关约0.948，减行业过去一年均值后降到0.743，说明行业慢速水平差异很重要；这种去均值不是因果意义的固定效应分解。',
        '2. H从0.481变为去历史水平后的0.478，配对差值区间跨零；逐一剔除行业后仍约0.470—0.490。H的记忆不像L那样主要受行业固定活跃水平左右。',
        '3. 周环比G约-0.098，不能解释成热度普遍反转：G是变化率，相邻变化率共用中间周。它与H的相对历史活跃状态不是同一个对象。',
        '4. H与下周收益相关约-0.015，去行业历史水平后约-0.033，两者区间均跨零。Lc的负向收益关系仅在本探索中擦边，未通过全路径多重校正，不能据此创造新策略。','',
        '## 日序打乱参照','',json.dumps(reference,ensure_ascii=False,indent=2),'',
        '每年加载含前一年四季度热身期的数据，在每个日历季度内同步打乱全市场每日换手率行，100次；对原真实股票集合重新计算每周均值及滚动20日基准。保持同日股票间共变、个股在季度内的分布、慢速季度状态和共享滚动分母，但破坏日序，不补缺失。合成参照可使用当时未来行，仅作为统计诊断，绝不能交易或训练预测。',
        '这不是严格因果分解：季度内打乱也改变趋势、日历季节性，原价格决定的股票筛选仍保留，季度间仍有慢速变化。真实H超过参照不等于发现资金意图；不能用两相关的比值算出“多少收益/记忆来自真实资金”。100次范围是参照分布，不是真实估计的置信区间或正式p值。','',
        '本轮真实H的0.481高于100次打乱参照（中位0.096，5%—95%范围0.049—0.133）。因此只靠本参照保留的结构不足以复制真实记忆，日序信息值得保留；尚未完全区分活跃事件、投资者关注、季节性与其他慢变机制。合成样本逐组最小股票有效覆盖约89%，未用0补缺失；真实与合成股票有效子集不完全一致，这也是参照的限制。',
        '观察解释上，将H称为“相对近期常态的交易活跃状态”更准确，不称为资金流入、主力意图或升温加速度。下一步若解释机制，应看新一周的活跃是否超出已知状态可预期部分，先做时间推进检验，再讨论收益；不因本轮结果更换实盘。','',
        '![热度持续性的来源](heat_memory_mechanism.png)','',
        '不把描述记忆等同收益预测。原始H重建逐行业周与前轮逐值校验。归属及目录历史版本、退市/收益可观察性偏差仍在；所有结果使用反复研究的旧历史，区间无全研究路径多重校正。',
        '纯测量诊断没有费用、整手资金账户、换手调仓和可执行收益，不报告账户年化、夏普、alpha/beta与回撤。实盘规则及看板不改。','',
        '[同样本统计](summary.csv) · [逐年](yearly.csv) · [配对差值](paired_changes.csv) · [留一行业](leave_one_industry.csv) · [合成参照覆盖](null_coverage.csv)']
    (OUT/'H的持续性来源检验.md').write_text('\n'.join(lines),encoding='utf-8')
    checks=json.loads((OUT/'checks.json').read_text());checks.update(common_sample_all_measures=True,exact_adjacent_week_lags=True,centering_uses_only_past=True,null_common_sample_complete=True);(OUT/'checks.json').write_text(json.dumps(checks,indent=2))
    print(json.dumps(coverage));print(s.to_string(index=False));print(reference)

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
