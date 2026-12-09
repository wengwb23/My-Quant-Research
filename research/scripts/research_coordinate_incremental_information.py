"""Same-benchmark-text product contrasts and chronological N/D redundancy diagnostics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_coordinate_incremental_information_results';SOURCE=ROOT/'research/results/research_weekly_asset_trading_coordinates_results'

def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(universe='Same1871catalogscreen,1283ETF/405textgroups weekly qualified pool; no new filters chosen for returns. Product contrasts require>=2same-text eligible ETF and observed nextweeklabel; not certified sameindex identifiers.',
        product='Per signal and textgroup rank by current P/N/Q; highest-minus-lowest coordinate product future logreturn difference, >=2products, skip exact coordinate ties. Equalweight textgroups then weeks. Current-date published-before-entry version requires NAVann strictly before nextweekentry DATE, no intraday timestamp assumption. Also prior-calendarweek same-code coordinates whoseNAVann strictly before current signal, all3lags samecomplete currentcohort. Unitstable sensitivity for current; historicaldate not certified database vintage.',
        redundancy='Original20industry commonpanel2022+, ranks of N,D,H centredwithinweek. Rolling104calendarweeks >=52distinct trainweeks; tests2024+. Reconstruct D from sector/intercept baseline versus baseline+N,H; current testD excluded fit. Forecast target nextweekreturnrank using baseline+N,H vs +D; training labels exit<=testsignal. Same training/testrows, no parametergrid.',
        inference='5000shared circular6calendar-monthblocks; paired differences and yearly. Diagnostic top3minuspool return not executable cashaccount. Old reusedhistory not genuine newOOS; missing data notzero, no fullpath multiplicitycorrection or livechanges.')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    p=pd.read_parquet(SOURCE/'all_product_weekly.parquet').dropna(subset=['P','N','Q']);p['future_logreturn']=np.log1p(p.next_return);p=p[np.isfinite(p.future_logreturn)]
    # Historical feature availability must not depend on whether its own future outcome was observed.
    hist=pd.read_parquet(SOURCE/'all_product_weekly.parquet')[['code','ordinal','P','N','Q','nav_ann']].dropna(subset=['P','N','Q']);hist.ordinal+=1;hist=hist.rename(columns={x:'lag_'+x for x in ['P','N','Q','nav_ann']})
    delayed=p.merge(hist,on=['code','ordinal'],how='inner',validate='one_to_one').dropna(subset=['lag_P','lag_N','lag_Q']);delayed=delayed[delayed.lag_nav_ann.lt(delayed.signal)];assert delayed.lag_nav_ann.lt(delayed.signal).all()
    groups=[];coverage=[]
    for timing,data,cols in [('current_expost',p,['P','N','Q']),('published_before_entry',p[p.nav_ann.lt(p.entry)],['P','N','Q']),('current_unit_stable',p[p.unit_stable],['P','N','Q']),('prior_week_known',delayed,['lag_P','lag_N','lag_Q'])]:
        if timing=='published_before_entry':assert data.nav_ann.lt(data.entry).all()
        sizes=data.groupby(['signal','key']).code.transform('size');cohort=data[sizes>=2].copy();coverage.append(dict(timing=timing,ETF=cohort.code.nunique(),groups=cohort.key.nunique(),weeks=cohort.signal.nunique(),product_weeks=len(cohort),first=str(cohort.signal.min().date()),last=str(cohort.signal.max().date())))
        for col in cols:
            by=cohort.groupby(['signal','key'])[col];hi=by.transform('max');lo=by.transform('min');valid=hi-lo>1e-12
            frame=cohort.loc[valid,['signal','key','future_logreturn']].copy();frame['high']=frame.future_logreturn.where(cohort.loc[valid,col].eq(hi[valid]));frame['low']=frame.future_logreturn.where(cohort.loc[valid,col].eq(lo[valid]))
            result=frame.groupby(['signal','key']).agg(n=('future_logreturn','size'),high=('high','mean'),low=('low','mean')).reset_index();result['difference']=result.high-result.low;result['timing']=timing;result['measure']=col.replace('lag_','');groups.append(result.drop(columns=['high','low']))
        print('PEER',timing,flush=True)
    group=pd.concat(groups,ignore_index=True);group.to_csv(OUT/'within_text_group_contrasts.csv',index=False);pd.DataFrame(coverage).to_csv(OUT/'peer_coverage.csv',index=False)
    daily=group.groupby(['timing','signal','measure']).agg(groups=('key','size'),difference=('difference','mean')).reset_index();daily.to_csv(OUT/'weekly_peer_contrasts.csv',index=False)
    cal=pd.period_range(p.signal.min(),p.signal.max(),freq='M').astype(str);n=len(cal);rng=np.random.default_rng(2026111912);ids=((rng.integers(n,size=(5000,int(np.ceil(n/6))))[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
    def ci(g,col):
        if g[col].notna().sum()<12:return np.nan,np.nan
        t=g.assign(month=g.signal.dt.to_period('M').astype(str)).groupby('month')[col].agg(['sum','count']).reindex(cal,fill_value=0);den=t['count'].to_numpy()[ids].sum(1);v=np.divide(t['sum'].to_numpy()[ids].sum(1),den,out=np.full(5000,np.nan),where=den>0);return np.nanquantile(v,[.025,.975])
    ps=[]
    for keys,g in daily.groupby(['timing','measure']):
        lo,hi=ci(g,'difference');ps.append(dict(timing=keys[0],measure=keys[1],weeks=len(g),mean=g.difference.mean(),ci_low=lo,ci_high=hi,mean_groups=g.groups.mean()))
    ps=pd.DataFrame(ps);ps.to_csv(OUT/'peer_summary.csv',index=False);daily.assign(year=daily.signal.dt.year).groupby(['timing','measure','year']).agg(weeks=('signal','size'),difference=('difference','mean')).to_csv(OUT/'peer_yearly.csv')
    periods=[];fixed_audit=[]
    for timing,g in group[group.measure.eq('Q')].groupby('timing'):
        counts=g.assign(phase=np.where(g.signal.lt('2020-01-01'),'old','recent')).groupby(['key','phase']).signal.nunique().unstack('phase',fill_value=0)
        fixed=counts.index[counts.get('old',0).ge(12)&counts.get('recent',0).ge(12)];fixed_audit.append(dict(timing=timing,common_text_groups=len(fixed)))
        for pool,z in [('all_observed_groups',g),('common_old_recent_groups',g[g.key.isin(fixed)])]:
            weeks=z.groupby('signal').difference.mean().reset_index()
            for period,mask in [('2012_2019',weeks.signal.lt('2020-01-01')),('2020_2026',weeks.signal.ge('2020-01-01')),('2024_2026',weeks.signal.ge('2024-01-01'))]:
                t=weeks[mask];lo,hi=ci(t,'difference');periods.append(dict(timing=timing,pool=pool,period=period,weeks=len(t),mean=t.difference.mean(),ci_low=lo,ci_high=hi))
    periods=pd.DataFrame(periods);periods.to_csv(OUT/'Q_period_summary.csv',index=False);pd.DataFrame(fixed_audit).to_csv(OUT/'fixed_text_group_coverage.csv',index=False)
    sector=pd.read_parquet(SOURCE/'coordinate_panel.parquet');sector=sector[sector.scope.eq('DH_sector_equal')].copy();sector=sector.dropna(subset=['N','D','H','next_return']);sector['ordinal']=sector.ordinal.astype(int)
    for col in ['N','D','H']:sector[col+'_rank']=sector.groupby('signal')[col].rank(pct=True)-.5
    sector['target']=sector.groupby('signal').next_return.rank(pct=True)-.5;sector=sector.sort_values(['signal','sector']).reset_index(drop=True)
    # Add actual original label exit dates, rather than assuming the following Friday.
    orig=pd.read_parquet(ROOT/'research/results/research_coordinate_market_reference_results/absolute_relative_panel.parquet');exits=orig.groupby('signal').exit.max();sector['exit']=sector.signal.map(exits)
    sectors=sorted(sector.sector.unique());dummies=pd.get_dummies(sector.sector).reindex(columns=sectors,fill_value=0).to_numpy(dtype=float)[:,1:];baseline=np.column_stack([np.ones(len(sector)),dummies]);NHR=sector[['N_rank','H_rank']].to_numpy();DR=sector[['D_rank']].to_numpy();predictions=[];audit=[];D_details=[]
    for signal,cur in sector[sector.signal.ge('2024-01-01')].groupby('signal'):
        train=sector[sector.signal.lt(signal)&sector.signal.ge(signal-pd.Timedelta(weeks=104))&sector.exit.le(signal)]
        if train.signal.nunique()<52:continue
        ti=train.index;vi=cur.index;assert train.exit.max()<=signal
        xb=baseline[ti];vb=baseline[vi];xf=np.column_stack([xb,NHR[ti]]);vf=np.column_stack([vb,NHR[vi]])
        b0=np.linalg.lstsq(xb,train.D_rank,rcond=None)[0];b1=np.linalg.lstsq(xf,train.D_rank,rcond=None)[0];base=vb@b0;full=vf@b1
        detail=cur[['signal','sector','N_rank','D_rank','H_rank']].copy();detail['expected_D_rank']=full;detail['unexplained_D_rank']=cur.D_rank.to_numpy()-full;D_details.append(detail)
        values={}
        for model,xx,vv in [('NH',xf,vf),('NDH',np.column_stack([xf,DR[ti]]),np.column_stack([vf,DR[vi]]))]:
            b=np.linalg.lstsq(xx,train.target,rcond=None)[0];pr=vv@b;ic=pd.Series(pr).corr(cur.next_return.reset_index(drop=True),method='spearman');top=np.argsort(-pr,kind='stable')[:3];excess=cur.iloc[top].next_return.mean()-cur.next_return.mean();values[model]=(ic,excess)
        predictions.append(dict(signal=signal,n=len(cur),train_weeks=train.signal.nunique(),D_baseline_SSE=float(np.sum((cur.D_rank-base)**2)),D_full_SSE=float(np.sum((cur.D_rank-full)**2)),D_rank_correlation=pd.Series(full).corr(cur.D_rank.reset_index(drop=True),method='spearman'),NH_IC=values['NH'][0],NDH_IC=values['NDH'][0],IC_delta=values['NDH'][0]-values['NH'][0],NH_top3_excess=values['NH'][1],NDH_top3_excess=values['NDH'][1],return_delta=values['NDH'][1]-values['NH'][1]))
        audit.append(dict(signal=signal,train_first=train.signal.min(),train_last=train.signal.max(),max_training_exit=train.exit.max(),training_weeks=train.signal.nunique(),test_n=len(cur)))
    r=pd.DataFrame(predictions);r.to_csv(OUT/'chronological_D_tests.csv',index=False);pd.concat(D_details,ignore_index=True).to_csv(OUT/'D_reconstruction_details.csv',index=False);pd.DataFrame(audit).to_csv(OUT/'training_audit.csv',index=False);rs=[]
    for col in ['D_rank_correlation','NH_IC','NDH_IC','IC_delta','NH_top3_excess','NDH_top3_excess','return_delta']:
        lo,hi=ci(r,col);rs.append(dict(metric=col,weeks=len(r),mean=r[col].mean(),ci_low=lo,ci_high=hi))
    rs=pd.DataFrame(rs);rs.to_csv(OUT/'D_increment_summary.csv',index=False)
    monthly=r.assign(month=r.signal.dt.to_period('M').astype(str)).groupby('month')[['D_baseline_SSE','D_full_SSE']].sum().reindex(cal,fill_value=0);den=monthly.D_baseline_SSE.to_numpy()[ids].sum(1);num=monthly.D_full_SSE.to_numpy()[ids].sum(1);boot=1-num[den>0]/den[den>0];rr=dict(weeks=len(r),relative_R2=float(1-r.D_full_SSE.sum()/r.D_baseline_SSE.sum()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),first=str(r.signal.min().date()),last=str(r.signal.max().date()))
    (OUT/'D_reconstruction.json').write_text(json.dumps(rr,indent=2));r.assign(year=r.signal.dt.year).groupby('year').agg(weeks=('signal','size'),baseline_SSE=('D_baseline_SSE','sum'),full_SSE=('D_full_SSE','sum'),NH_IC=('NH_IC','mean'),NDH_IC=('NDH_IC','mean'),IC_delta=('IC_delta','mean'),return_delta=('return_delta','mean')).to_csv(OUT/'D_yearly.csv')
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False;fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for timing,offset,label in [('published_before_entry',-.1,'入场日前已公告（日期口径）'),('prior_week_known',.1,'上一周坐标再延迟一周')]:
        v=ps[ps.timing.eq(timing)].set_index('measure').loc[['P','N','Q']];axs[0].errorbar(np.arange(3)+offset,v['mean']*100,yerr=[(v['mean']-v.ci_low)*100,(v.ci_high-v['mean'])*100],fmt='o',capsize=4,label=label)
    axs[0].axhline(0,c='gray',lw=1);axs[0].set_xticks(range(3),['P','N','Q']);axs[0].set_ylabel('同文本组：高坐标减低坐标的下周对数收益（百分点）');axs[0].set_title('控制同类产品共同走势');axs[0].legend(fontsize=9)
    v=rs.set_index('metric').loc[['NH_IC','NDH_IC','IC_delta']];axs[1].errorbar(range(3),v['mean'],yerr=[v['mean']-v.ci_low,v.ci_high-v['mean']],fmt='o',capsize=4);axs[1].axhline(0,c='gray',lw=1);axs[1].set_xticks(range(3),['N,H模型','加D模型','增加D的差值']);axs[1].set_ylabel('下一周收益排名相关');axs[1].set_title('按时间推进：D是否增加收益信息')
    fig.suptitle('坐标的不同含义与额外预测价值分开检验\n6日历月区块95%区间；旧历史探索，非交易账户',fontsize=12);fig.savefig(OUT/'coordinate_incremental_information.png',dpi=165);plt.close(fig)
    lines=['# 市场坐标的增量信息：产品偏离与参与扩散','',
        '## 固定问题与覆盖','',
        '沿用源目录1871、境内股票周度有效1283ETF/405基准文本组/788周。原20行业D/H池为354ETF/112文本组/193周。完整源池排除与逐年覆盖见[前轮审计](../research_weekly_asset_trading_coordinates_results/市场坐标的资产与交易层拆分.md)。本轮只新增同文本产品对照与既有简单线性时间推进模型，不新增数据筛选搜索。','',
        '## 一、同类产品中Q是否仍有信息','',
        '每周先按历史资格取产品，再在相同基准文本组中要求至少2只、下一周标签可见；全部当前P/N/Q完整。对每个坐标选组内最高与最低值（并列者各取均值，完全同值跳过），算下一完整自然周首开盘至末收盘的对数收益之差。先各文本组等权，再跨周等权。它控制组内共同资产走势，但文本不是已核实指数代码，细节、现金/费率、跟踪差异、净值误差和未来端点可观察性仍混杂。','',pd.DataFrame(coverage).to_string(index=False),'',ps.to_string(index=False),'',
        'current_expost为当周事后净值观察，不能假设当周收盘前可交易；published_before_entry额外要求两个端点NAV的最晚公告日期严格早于下一周入场日（排除入场当天才公告者，不猜当天几点可见）。这更接近下一周首日开盘的日期可得口径，但公告字段和历史数据修订不是认证当时数据库快照，交易报价等也未验证。current_unit_stable排除当周窗口内份额/复权单位变化；prior_week_known使用同ETF上一自然周P/N/Q，要求公告日期严格早于本周信号，各坐标使用相同延迟完整产品集合。滞后一周会损失新鲜度，不将该版本失效等同当前已公告版本失效。','',
        '上述高减低是毛收益诊断，没有做可执行多空、报价、费用、整手、持仓及跟踪指数认证，不是净套利收益。少数文本组可能有大量高度相关ETF，因此不按产品数赋权。','',
        '### 历史阶段与固定文本组对照','',
        'Q的全历史均值不能直接代表近年。按2020、2024两个既有历史分界报告，同时保留在2020前后各有至少12周对照的共同文本组（季度长度的诊断最低覆盖，非最优参数）。固定文本组仍不固定产品构成与流动性，不据此断言市场效率发生因果改变。','',pd.DataFrame(fixed_audit).to_string(index=False),'',periods.to_string(index=False),'',
        '## 二、N/H能否重建参与扩散D','',
        '原20行业每周将N/D/H分别取截面百分位并减0.5。D重建基准只含行业哑变量与截距；扩展加入当周N/H百分位。训练固定过去104自然周、至少52个不同有效周，2024起逐周检验。当前周D不参与训练。不是全样本正交化，也不是证明统计独立；行业身份与线性函数族有局限。',
        '报告1-扩展测试SSE/基准测试SSE，基准是行业历史水平，不是理论总体方差。测试当周NAV为事后可见，重建用于测量冗余，不是盘中预测D。','',json.dumps(rr,ensure_ascii=False,indent=2),'',
        '## 三、D是否额外提高下一周收益判断','',
        '同一训练测试集合，线性模型一含行业/截距和N/H，模型二再加D；目标是下一周收益的截面百分位减0.5。所有训练收益标签exit<=当前信号，固定104自然周、至少52有效周。模型、窗口、持仓3只是沿用固定诊断，不优化。不把D不能被重建等同D可以赚钱。','',rs.to_string(index=False),'',
        'top3_excess为模型分数前3行业等权毛收益减同池均值，纯诊断，非账户。return_delta和IC_delta逐周直接配对；一组显著另一组不显著不证明增加D有效。使用当前NAV的时点不确定性仍在，即使训练标签没有穿越也不代表实盘可得。','',
        '![坐标增量信息](coordinate_incremental_information.png)','',
        '5000次6日历月循环区块，未作整条历史探索路径多重校正；2024后是按时间推进的旧样本，不是真正新样本外。没有完整账户，不报告年化/夏普/alpha/beta/回撤或换手，实盘及看板不改。','',
        '[同类产品统计](peer_summary.csv) · [产品覆盖](peer_coverage.csv) · [逐年产品](peer_yearly.csv) · [D增量](D_increment_summary.csv) · [逐年D](D_yearly.csv) · [训练时点](training_audit.csv)']
    lines+=['','## 本轮判断','',
        '在1068只ETF、197个可比较文本组中，按入场日前已公告的日期口径，同组最高Q产品减最低Q产品，下一周平均对数收益差约-0.164个百分点，区间-0.210至-0.117个百分点。2020—2026约-0.145个百分点，2024—2026约-0.121个百分点。因此该关联不只来自跨行业或市场方向差异。文本/真实持仓、历史修订、交易报价与费用限制仍保留，不能称净套利。',
        '同组按P选择的差值约-0.174个百分点，与Q接近；这一步定位产品层共同走势之外的偏离，不是证明Q比同类产品价格P已增加独立预测能力。Q低只代表末两日基差变化较低，不保证当前折价。',
        '使用上一周坐标再延迟一周，2020后Q高减低约-0.0023个百分点，区间跨零；固定老/新共同文本组后还会变号。需要区分过时信号与当周净值在实际开盘前是否可得，不能用延迟版失效否定所有当周已公告版本。公告日期口径尚不等于认证实盘可得档案。',
        'N/H加入行业基准后，使D在2024—2026共120个逐周测试中的重建误差降低19.9%，区间13.7%—25.5%。说明D可部分由价格/热度联动描述，但这不是“D只有20%有意义”，也不能称剩余80%全是独立信息；线性模型漏项、噪声和行业代理误差仍在。',
        '加入D后，下一周预测排名IC由0.0472变0.0468，配对差-0.0004、区间跨零；前3行业毛超额差-0.063个百分点，区间也跨零。不能将D不易重建等同D能够赚钱。',
        '观察层暂保留N、D、H，Q单独作为ETF产品交易层；不增加第五条独立轴。D的历史预期与未解释部分另存D_reconstruction_details，表达式为当周D百分位减过去104周估计的行业截距和N/H线性预期；只是观察分解，不在当前测试中强制正交，也不产生新交易规则。']
    (OUT/'坐标的产品偏离与参与扩散检验.md').write_text('\n'.join(lines),encoding='utf-8');(OUT/'checks.json').write_text(json.dumps(dict(prior_NAV_ann_before_signal=True,current_NAV_ann_before_entry_date=True,lag_features_not_conditioned_on_lag_future_labels=True,training_return_labels_complete_at_signal=True,no_fullsample_orthogonalization=True,group_then_week_equalweight=True,no_live_change=True),indent=2));print(pd.DataFrame(coverage).to_string(index=False));print(ps.to_string(index=False));print(rr);print(rs.to_string(index=False))

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
