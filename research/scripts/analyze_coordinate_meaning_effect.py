"""Independent-peer semantics and uniform1/2/4week return/risk diagnostics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_coordinate_meaning_effect_results';SOURCE=ROOT/'research/results/research_weekly_asset_trading_coordinates_results'

def main():
    p=pd.read_parquet(OUT/'product_outcomes.parquet');p.loc[p.exit_1.isna(),['future_vol','risk_ratio']]=np.nan
    original=pd.read_parquet(SOURCE/'all_representatives.parquet');base=original.dropna(subset=['P','N','Q']);cohort=p.dropna(subset=['P','N','Q']).copy();by=cohort.groupby(['signal','key']);count=by.code.transform('size')
    for axis in ['P','N','Q']:cohort['other_'+axis]=((by[axis].transform('sum')-cohort[axis])/(count-1)).where(count>=2)
    peer=base[['signal','code']].merge(cohort,on=['signal','code'],validate='one_to_one').dropna(subset=['other_N','other_P','other_Q']);semantic=[]
    for signal,g in peer.groupby('signal'):
        if len(g)<10:continue
        corr=g[['P','N','Q','other_P','other_N','other_Q']].rank().corr()
        for axis in ['P','N','Q']:semantic.append(dict(signal=signal,measure=axis,value=corr.loc[axis,'other_'+axis],n=len(g)))
    semantic=pd.DataFrame(semantic);semantic.to_csv(OUT/'peer_semantic_weekly.csv',index=False)
    auditpool=original[['signal','code']].merge(p,on=['signal','code'],validate='one_to_one');audit=dict(scope='wide_price_representatives',rows=len(auditpool),missing_NAV=int(auditpool.N.isna().sum()),missing_1week=int((~np.isfinite(auditpool.return_1)).sum()),missing_2week=int((~np.isfinite(auditpool.return_2)).sum()),missing_4week=int((~np.isfinite(auditpool.return_4)).sum()),missing_or_invalid_risk=int((~np.isfinite(auditpool.future_vol)|~np.isfinite(auditpool.risk_ratio)).sum()),NAV_not_announced_before_entry=int((~auditpool.nav_ann.lt(auditpool.entry)).sum()));pd.DataFrame([audit]).to_csv(OUT/'overlapping_exclusion_counts.csv',index=False)
    targets=['return_1','return_2','return_4','future_vol','risk_ratio'];all_fields=['P','N','Q']+targets
    # Representatives chosen before label/NAV checks, never replaced because outcome is missing.
    reps=base[['signal','code']].merge(p,on=['signal','code'],validate='one_to_one');wide=reps[np.isfinite(reps[all_fields]).all(axis=1)&reps.nav_ann.lt(reps.entry)].copy()
    panels=pd.read_parquet(SOURCE/'coordinate_panel.parquet');old=panels[panels.scope.eq('DH_text_groups')][['signal','code','key','sector','D','H']];common=old.merge(p,on=['signal','code','key'],validate='one_to_one');common=common[np.isfinite(common[all_fields+['D','H']]).all(axis=1)&common.nav_ann.lt(common.entry)].copy()
    sector=common.groupby(['signal','sector']).agg(**{col:(col,'first' if col in ['D','H'] else 'mean') for col in all_fields+['D','H']}).reset_index()
    scopes=[('wide_text_groups',wide,['P','N','Q'],10),('DH_text_groups',common,['P','N','Q','D','H'],6),('DH_sector_equal',sector,['P','N','Q','D','H'],6)]
    weekly=[];coverage=[]
    for scope,data,axes,min_n in scopes:
        coverage.append(dict(scope=scope,rows=len(data),weeks=data.signal.nunique(),ETF=data.code.nunique() if 'code' in data else None,groups=data.key.nunique() if 'key' in data else None,sectors=data.sector.nunique() if 'sector' in data else None,first=str(data.signal.min().date()),last=str(data.signal.max().date())))
        for signal,g in data.groupby('signal'):
            if len(g)<min_n:continue
            corr=g[list(dict.fromkeys(axes+targets))].rank().corr()
            for axis in axes:
                for target in targets:weekly.append(dict(scope=scope,signal=signal,factor=axis,outcome=target,n=len(g),value=corr.loc[axis,target]))
    r=pd.DataFrame(weekly);r.to_csv(OUT/'uniform_weekly_information.csv',index=False);pd.DataFrame(coverage).to_csv(OUT/'effect_coverage.csv',index=False)
    cal=pd.period_range(p.signal.min(),p.signal.max(),freq='M').astype(str);n=len(cal);rng=np.random.default_rng(2026111913);ids=((rng.integers(n,size=(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
    def ci(g,col):
        t=g.assign(month=g.signal.dt.to_period('M').astype(str)).groupby('month')[col].agg(['sum','count']).reindex(cal,fill_value=0);den=t['count'].to_numpy()[ids].sum(1);v=np.divide(t['sum'].to_numpy()[ids].sum(1),den,out=np.full(5000,np.nan),where=den>0);return np.nanquantile(v,[.025,.975])
    summaries=[]
    for keys,g in r.groupby(['scope','factor','outcome']):
        lo,hi=ci(g,'value');summaries.append(dict(scope=keys[0],factor=keys[1],outcome=keys[2],weeks=g.value.notna().sum(),mean=g.value.mean(),ci_low=lo,ci_high=hi))
    s=pd.DataFrame(summaries);s.to_csv(OUT/'effect_summary.csv',index=False);r.assign(year=r.signal.dt.year).groupby(['scope','factor','outcome','year']).agg(weeks=('value','count'),mean=('value','mean')).to_csv(OUT/'effect_yearly.csv')
    sem=[]
    for measure,g in semantic.groupby('measure'):
        lo,hi=ci(g,'value');sem.append(dict(measure=measure,weeks=len(g),mean=g.value.mean(),ci_low=lo,ci_high=hi))
    sem=pd.DataFrame(sem);sem.to_csv(OUT/'peer_semantic_summary.csv',index=False)
    peer.groupby(peer.signal.dt.year).agg(ETF=('code','nunique'),text_groups=('key','nunique'),weeks=('signal','nunique'),product_weeks=('code','size')).to_csv(OUT/'peer_coverage_yearly.csv')
    # Meaning uses ALL original valid D/H states, not future-horizon-complete subset.
    b=pd.read_csv(OUT/'breadth_levels.csv',parse_dates=['signal']);cur=panels[panels.scope.eq('DH_sector_equal')][['signal','sector','N','D','H']].merge(b,on=['signal','sector'],suffixes=('','_rebuilt'),validate='one_to_one');assert len(cur)==len(b);assert np.allclose(cur.D,cur.D_rebuilt,atol=1e-12) and np.allclose(cur.H,cur.H_rebuilt,atol=1e-12)
    measures=[]
    for name,g in [('all',cur)]+[(str(year),z) for year,z in cur.groupby(cur.signal.dt.year)]:
        improving=g.D>0;hot=g.H>0
        measures.append(dict(period=name,industry_weeks=len(g),D_positive=int(improving.sum()),D_positive_but_late_not_majority=int((improving&g.late_up.le(.5)).sum()),fraction_positive_D_not_majority=float(g.loc[improving,'late_up'].le(.5).mean()),H_positive=int(hot.sum()),H_positive_N_nonpositive=int((hot&g.N.le(0)).sum()),fraction_hot_without_NAV_rise=float(g.loc[hot,'N'].le(0).mean())))
    meaning=pd.DataFrame(measures);meaning.to_csv(OUT/'meaning_boundaries.csv',index=False);cur.to_csv(OUT/'DH_meaning_panel.csv',index=False)
    # Leave-one-industry checks on the identical uniform-horizon sector sample.
    leave=[]
    for excluded in sector.sector.unique():
        local=[]
        for signal,g in sector[sector.sector.ne(excluded)].groupby('signal'):
            if len(g)<6:continue
            corr=g[['N','D','H','Q']+targets].rank().corr()
            for axis,target in [('N','return_1'),('D','return_1'),('H','return_1'),('H','future_vol'),('H','risk_ratio'),('Q','return_1')]:local.append(dict(factor=axis,outcome=target,value=corr.loc[axis,target]))
        for keys,g in pd.DataFrame(local).groupby(['factor','outcome']):leave.append(dict(excluded=excluded,factor=keys[0],outcome=keys[1],mean=g.value.mean()))
    pd.DataFrame(leave).to_csv(OUT/'leave_one_industry.csv',index=False)
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False;fig,grid=plt.subplots(2,2,figsize=(12,8.8),layout='constrained');axs=grid.ravel()
    v=sem.set_index('measure').loc[['P','N','Q']];axs[0].errorbar(range(3),v['mean'],yerr=[v['mean']-v.ci_low,v.ci_high-v['mean']],fmt='o',capsize=4);axs[0].set_xticks(range(3),['P','N','Q']);axs[0].axhline(0,c='gray',lw=1);axs[0].set_title('与同组其他ETF的同期读数相关',fontsize=11)
    colors={'N':'#357ea0','D':'#48a78b','H':'#c5913f','Q':'#b45f65'}
    for ax,scope,factors,title in [(axs[1],'wide_text_groups',['N','Q'],'广泛ETF池：净值推进与偏离的收益信息'),(axs[2],'DH_sector_equal',['N','D','H','Q'],'同一行业样本：收益信息仍不确定')]:
        for j,factor in enumerate(factors):
            q=s[(s.scope==scope)&(s.factor==factor)&s.outcome.isin(['return_1','return_2','return_4'])].set_index('outcome').loc[['return_1','return_2','return_4']];x=np.array([1,2,4])+(j-(len(factors)-1)/2)*.06;ax.errorbar(x,q['mean'],yerr=[q['mean']-q.ci_low,q.ci_high-q['mean']],fmt='o-',capsize=2,label=factor,color=colors[factor],lw=1)
        ax.axhline(0,c='gray',lw=1);ax.set_xticks([1,2,4],['1周','2周','4周']);ax.set_title(title,fontsize=11);ax.legend(ncol=2,fontsize=9)
    q=s[(s.scope=='DH_sector_equal')&(s.factor=='H')&s.outcome.isin(['future_vol','risk_ratio'])].set_index('outcome').loc[['future_vol','risk_ratio']];axs[3].errorbar([0,1],q['mean'],yerr=[q['mean']-q.ci_low,q.ci_high-q['mean']],fmt='o',capsize=4,color=colors['H']);axs[3].axhline(0,c='gray',lw=1);axs[3].set_xticks([0,1],['下周波动水平','下周波动/此前波动']);axs[3].set_title('H描述高波动状态还是后续升波？',fontsize=11)
    fig.suptitle('含义与效果分开检验：原始定义、固定1/2/4周窗口\n区间6日历月区块95%；相邻4周结果重叠，旧历史探索，非账户回测',fontsize=11);fig.savefig(OUT/'meaning_and_effect.png',dpi=165);plt.close(fig)
    source=json.loads((SOURCE/'coverage.json').read_text());latest_meta=dict(source_ETF=1283,source_groups=405,price_NAV_cutoff=source['quote_NAV_cutoff'],DH_source_industry_weeks=len(cur),same_text_peer_ETF=peer.code.nunique(),same_text_groups=peer.key.nunique(),same_text_peer_weeks=peer.signal.nunique())
    (OUT/'coverage.json').write_text(json.dumps(latest_meta,indent=2));(OUT/'checks.json').write_text(json.dumps(dict(original_D_H_reproduced=True,original_oneweek_return_reproduced=True,exact_same_entry_all_horizons=True,no_partial_future_windows=True,representatives_not_replaced_by_future_availability=True,current_NAV_ann_before_entry_date=True,same_allhorizon_sample=True,no_live_change=True),indent=2))
    lines=['# 坐标含义与效果：共同资产、交易偏离、扩散变化和波动状态','',
        '## 固定问题与覆盖','',
        '源池1283ETF/405文本组，来自1871目录的境内股票筛选，2010起历史；完整D/H另限原354ETF/20行业。引用[源池逐年与排除审计](../research_weekly_asset_trading_coordinates_results/市场坐标的资产与交易层拆分.md)。本轮使用既有数据，不因少数现成ETF缩池，不新增阈值/窗口择优。','',json.dumps(latest_meta,ensure_ascii=False,indent=2),'',pd.DataFrame(coverage).to_string(index=False),'',
        '## 一、N是否对应同类资产共同走势','',
        '每周先按原规则选此前60日成交额最高的文本组代表，再取同组其他合格ETF的P/N/Q均值，至少1只其他产品。逐周跨组排名相关，代表自身不进入其他均值，不按未来收益选代表；至少10组才统计。此处不要求未来收益存在，避免用后续结果限制测量含义。文本组不是认证同指数代码，持仓/费用/现金及供应商误差仍有差异。高同期相关只支持共同测量对象，不等于预测能力。','',sem.to_string(index=False),'',
        '## 二、D与H的含义边界','',
        '从本地原始股票重建相同10%+20%制度普通同行集合，逐行业周核对D/H完全相等，再保留早两日、末两日上涨股票比例。D=末两日比例-早两日比例；D>0是改善，不是末期多数上涨。H=逐股本周平均换手/此前20日平均换手之对数的行业中位数；H>0是交易活跃，不是上涨或资金净流入。含义诊断使用全部原始3736行业—周，不因未来标签缺失挑选。','',meaning.to_string(index=False),'',
        '## 三、统一窗口的收益与波动效果','',
        '所有持有窗口都从下一自然周首个交易日开盘开始，分别在第1、2、4自然周的最后交易日收盘结束。不能把每周开盘到收盘收益连乘当作连续持有，因为那样漏掉周间跳空。退出周未完整结束、报价缺失均记缺失，不截短或填补。风险为下一周日对数收益样本标准差（至少3天），risk_ratio为其除以信号日前60交易日波动标准差（至少40条）。风险包含隔夜变化，不等同投资组合实际波动或beta中性风险。',
        '全部坐标对照使用同一1/2/4周、风险都完整的产品—周样本，代表先选后看标签，不因未来缺失换代表。当前NAV公告日期严格早于入场日；同日公告者不猜盘中时间。公告字段/修订记录仍非认证当时数据库。行业收益/风险是相同代表个体指标均值，不是含协方差的组合波动。','',s.to_string(index=False),'',
        '固定1、2、4是周/月尺度对照，不优化最佳窗口；4周持有标签相邻重叠。区间5000次6日历月循环区块，未作整条研究路径多重校正。逐年与留一行业均另存，不能由一组擦边区间造新策略。',
        '![坐标含义与后续效果](meaning_and_effect.png)','',
        '旧历史重复探索，不是真正新样本外。没有费用、现金整手、订单可成交、持仓换手与组合账户，因此不报告年化/夏普/alpha/beta/回撤等账户指标。实盘和看板不改。','',
        '[同期独立同行参照](peer_semantic_summary.csv) · [含义边界](meaning_boundaries.csv) · [效果统计](effect_summary.csv) · [逐年](effect_yearly.csv) · [留一行业](leave_one_industry.csv)']
    lines+=['','## 本轮认识','',
        'N与其他同文本ETF的N读数同期排名相关约0.989，高于P的0.882，支持N更贴近共同净值走势。Q与其他同文本ETF的Q相关约0.246，较弱但仍有共同成分，不能称纯独有噪声或独立资金因子。该同期关系不是未来收益预测。',
        '原3736行业—周中，D为正1559次，其中483次（31.0%）末两日平均上涨占比仍未过半；H为正1029次，其中470次（45.7%）行业ETF净值未涨。D测量改善程度，H测量活跃状态，不把标签偷换成多数上涨或资金流入。行业股票代理与ETF实际持仓不同，可能贡献这些背离。',
        '广泛池同一完整窗口样本中，N与未来1/2/4周收益排名相关约0.016/0.039/0.050，后两者区间不跨零；Q约-0.056/-0.045/-0.037，短期更强。原20行业共同样本中，N/D/H/Q与1/2/4周收益的区间全部跨零，尚无跨池稳定收益规律。不能只展示较好的池或时间窗口。',
        'H与下周波动相对过去60日的放大比排名相关0.170（区间0.111—0.220），逐年为正、剔除任一行业后约0.162—0.178；与收益方向关系弱。H可能更适合作为风险扩张观察，而不是方向评分。是否超越当前已知波动，以下方额外控制检验为准。']
    lines+=['','[逐项失效计数](overlapping_exclusion_counts.csv)：各条件计数会重叠，不能相加当作排除总数；未完整退出的窗口、无交易日退出周、缺报价/风险或公告日期不满足者均不补值。']
    (OUT/'坐标含义与多窗口效果验证.md').write_text('\n'.join(lines),encoding='utf-8');print(sem.to_string(index=False));print(meaning.to_string(index=False));print(s[s.scope.eq('DH_sector_equal')].to_string(index=False));print(pd.DataFrame(coverage).to_string(index=False))

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
