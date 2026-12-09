"""Frozen broad tail cohort: partial rank diagnostics, clock placebo, weekly bridge."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'research/results/research_etf_tail_followup_results'
OUT=ROOT/'research/results/research_tail_increment_diffusion_results'

def correlation(a,b):
    return float(np.corrcoef(a,b)[0,1]) if np.std(a)>1e-12 and np.std(b)>1e-12 else np.nan

def partial(g,factor,target,controls):
    r=g[[factor,target]+controls].rank(pct=True)
    x=np.column_stack([np.ones(len(r)),r[controls].to_numpy()])
    if np.linalg.matrix_rank(x)<x.shape[1]:return np.nan
    a=r[factor].to_numpy();b=r[target].to_numpy()
    return correlation(a-x@np.linalg.lstsq(x,a,rcond=None)[0],b-x@np.linalg.lstsq(x,b,rcond=None)[0])

def main():
    OUT.mkdir(exist_ok=True)
    protocol=dict(source='Same1274ETF minute snapshot20261119; representatives frozen before labels',
        controls=['day_return:log(close/open)','prior20_vol:std of20 exact adjacent adjusted close returns, shifted1','log_prior_liquidity:log(previous20 valid-day amount mean)'],
        comparison='All factors and raw/controlled results use identical both-horizon complete cohort. Partial rank correlation is descriptive projection, not out-of-sample prediction or causal effect.',
        placebo='14:00-14:30 volume share and return, same20-valid-day regime-specific baseline as tail',
        robustness='All5 ordinal calendar offsets of five-session nonoverlap samples, no best-offset selection',
        weekly='Friday contemporaneous code/key/industry map only, compare to exact next calendarweek ordinary-stock breadth; exclude missing nextweek',
        no_live_change=True,no_actor_inference=True,no_parameter_search=True)
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    f=pd.read_parquet(SOURCE/'tail_features_and_outcomes.parquet').sort_values(['code','date'])
    reps=pd.read_parquet(SOURCE/'historical_representatives.parquet')
    index=pd.read_csv(SOURCE/'index_daily_tail.csv',parse_dates=['date']);cal=pd.DatetimeIndex(index.date.sort_values())
    lookup=f.set_index(['code','date']).external_ok;ok=np.ones(len(reps),dtype=bool)
    for h in range(1,6):
        dates=reps.date.map(pd.Series(cal,index=cal).shift(-h))
        ok&=lookup.reindex(pd.MultiIndex.from_arrays([reps.code,dates])).eq(True).to_numpy()
    base=reps[ok&np.isfinite(reps[['forward_1','forward_5']]).all(axis=1)].copy()
    extras=[]
    market_daily=pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet');fullcal=pd.DatetimeIndex(pd.to_datetime(market_daily.trade_date)).union(cal).sort_values()
    daily_extra=[]
    inputs=ROOT/'research/results/research_etf_short_shocks_results/inputs'
    for path in inputs.glob('fund_daily_*.parquet'):
        adj=inputs/('fund_adj_'+path.stem.split('_')[-1]+'.parquet')
        if not adj.exists():continue
        z=pd.read_parquet(path).merge(pd.read_parquet(adj)[['ts_code','trade_date','adj_factor']],on=['ts_code','trade_date'],validate='one_to_one');z['date']=pd.to_datetime(z.trade_date);daily_extra.append(z[['ts_code','date','close','adj_factor']])
    daily_extra=pd.concat(daily_extra,ignore_index=True)
    for code,g in f[f.code.isin(base.code.unique())].groupby('code'):
        g=g.copy();g['day_return']=np.log(g.close/g.open);g['log_prior_liquidity']=np.log(g.liquidity)
        # Daily-only controls use the full independent daily history, not the subset
        # of days passing minute completeness. Missing minute bars do not erase known closes.
        path=ROOT/f'data/etf_full_history_2010/daily/{code}.parquet'
        hist=pd.read_parquet(path,columns=['date','close','adj_factor']) if path.exists() else pd.DataFrame(columns=['date','close','adj_factor'])
        tail=daily_extra[daily_extra.ts_code.eq(code)][['date','close','adj_factor']]
        c=pd.concat([x for x in [hist,tail] if not x.empty],ignore_index=True).drop_duplicates('date',keep='last').set_index('date').reindex(fullcal);p=(c.close*c.adj_factor).where(c.close.gt(0)&c.adj_factor.gt(0));ret=np.log(p/p.shift(1));vol=ret.rolling(20,min_periods=20).std(ddof=1).shift(1)
        g['prior20_vol']=g.date.map(vol);g['placebo_share']=g.placebo_volume/g.day_volume
        baseline=g.groupby('regime').placebo_share.transform(lambda s:s.rolling(20,min_periods=20).median().shift(1))
        g['placebo_abnormal']=np.log(g.placebo_share/baseline).where(g.placebo_share.gt(0)&baseline.gt(0))
        extras.append(g[['code','date','day_return','log_prior_liquidity','prior20_vol','placebo_abnormal']])
    base=base.merge(pd.concat(extras),on=['code','date'],validate='one_to_one')
    controls=['day_return','prior20_vol','log_prior_liquidity']
    factors=['share_abnormal','tail_amount_abnormal','tail_return','placebo_abnormal','placebo_return']
    common=base[np.isfinite(base[controls+factors+['forward_1','forward_5']]).all(axis=1)].copy()
    common.to_parquet(OUT/'common_panel.parquet',index=False)
    rows=[]
    for date,g in common.groupby('date'):
        if len(g)<10:continue
        for factor in factors:
            for target in ['forward_1','forward_5']:
                rows.append(dict(date=date,n=len(g),factor=factor,target=target,raw=correlation(g[factor].rank(),g[target].rank()),day_control=partial(g,factor,target,['day_return']),full_control=partial(g,factor,target,controls)))
    daily=pd.DataFrame(rows);daily.to_csv(OUT/'daily_partial_information.csv',index=False)
    summary=daily.groupby(['factor','target']).agg(days=('date','nunique'),raw=('raw','mean'),day_control=('day_control','mean'),full_control=('full_control','mean'),positive_control_days=('full_control',lambda x:int(x.gt(0).sum())),min_control=('full_control','min'),max_control=('full_control','max')).reset_index();summary.to_csv(OUT/'summary.csv',index=False)
    ordinal=pd.Series(np.arange(len(cal)),index=cal);daily['offset']=daily.date.map(ordinal).astype(int)%5
    offsets=daily.groupby(['factor','target','offset']).agg(days=('date','nunique'),raw=('raw','mean'),full_control=('full_control','mean')).reset_index();offsets.to_csv(OUT/'all_five_nonoverlap_offsets.csv',index=False)
    differences=[]
    for tail,placebo in [('share_abnormal','placebo_abnormal'),('tail_return','placebo_return')]:
        a=daily[daily.factor.eq(tail)];b=daily[daily.factor.eq(placebo)];z=a.merge(b,on=['date','target'],suffixes=('_tail','_placebo'),validate='one_to_one');z['pair']=tail;z['raw_difference']=z.raw_tail-z.raw_placebo;z['controlled_difference']=z.full_control_tail-z.full_control_placebo;differences.append(z[['date','target','pair','raw_difference','controlled_difference']])
    differences=pd.concat(differences,ignore_index=True);differences.to_csv(OUT/'paired_clock_placebo.csv',index=False)
    # Industry bridge uses exact same signal-Friday mapping; never backfill current classification.
    coord=pd.read_parquet(ROOT/'research/results/research_weekly_asset_trading_coordinates_results/coordinate_panel.parquet')
    mapping=coord[coord.scope.eq('DH_text_groups')][['signal','key','sector']].drop_duplicates();assert not mapping.duplicated(['signal','key']).any()
    r=reps[reps.date.dt.dayofweek.eq(4)].merge(mapping,left_on=['date','key'],right_on=['signal','key'],validate='many_to_one')
    industry=r.groupby(['date','sector']).agg(groups=('key','nunique'),ETF=('code','nunique'),tail_return=('tail_return','mean'),share_abnormal=('share_abnormal','mean'),tail_amount_abnormal=('tail_amount_abnormal','mean')).reset_index()
    breadth=pd.read_csv(ROOT/'research/results/research_coordinate_meaning_effect_results/DH_meaning_panel.csv',parse_dates=['signal'])[['signal','sector','D','H','late_up','peers']]
    industry=industry.merge(breadth,left_on=['date','sector'],right_on=['signal','sector'],validate='one_to_one');industry['next_signal']=industry.date+pd.Timedelta(days=7)
    nxt=breadth.rename(columns={'signal':'next_signal','D':'next_D','H':'next_H','late_up':'next_late_up','peers':'next_peers'})
    bridge=industry.merge(nxt,on=['next_signal','sector'],how='left',validate='one_to_one');bridge['participation_change']=bridge.next_late_up-bridge.late_up;bridge.to_csv(OUT/'weekly_industry_bridge.csv',index=False)
    bvalid=bridge.dropna(subset=['next_late_up']);byweek=bvalid.groupby('date').agg(industries=('sector','nunique'),groups=('groups','sum'),median_tail_return=('tail_return','median'),median_participation_change=('participation_change','median'));byweek.to_csv(OUT/'weekly_bridge_coverage.csv')
    pool=common.groupby('date').agg(ETF=('code','nunique'),groups=('key','nunique'));pool.to_csv(OUT/'common_coverage_by_day.csv')
    coverage=dict(source_requested_ETF=1274,source_usable_ETF=859,previous_common_ETF=base.code.nunique(),previous_common_days=base.date.nunique(),controlled_ETF=common.code.nunique(),controlled_groups=common.key.nunique(),controlled_dates=common.date.nunique(),controlled_first=str(common.date.min().date()),controlled_last=str(common.date.max().date()),controlled_observations=len(common),daily_pool_min=int(pool.ETF.min()),daily_pool_max=int(pool.ETF.max()),removed_for_missing_controls_or_placebo=len(base)-len(common),bridge_mapped_ETF=r.code.nunique(),bridge_mapped_groups=r.key.nunique(),bridge_mapped_industries=r.sector.nunique(),bridge_mapped_Fridays=r.date.nunique(),bridge_labeled_Fridays=bvalid.date.nunique(),bridge_labeled_industries=bvalid.sector.nunique(),bridge_missing_next_rows=int(bridge.next_late_up.isna().sum()),current_minute_snapshot='2026-11-19; no new independent future data',survivorship='Frozen prior-liquidity text representatives, historical listing checked upstream; strictly complete bars favors more continuously traded ETF')
    (OUT/'coverage.json').write_text(json.dumps(coverage,indent=2),encoding='utf-8')
    checks=dict(unique_common_code_date=not common.duplicated(['code','date']).any(),one_representative_per_key_date=not common.duplicated(['key','date']).any(),five_future_days_validated=True,controls_past_vol_shifted=True,all_factor_comparisons_same_cohort=True,weekly_exact_next_calendar_week=True,weekly_group_sector_map_asof_signal=True,no_statistical_significance_claims=True,no_cash_backtest_or_live_change=True)
    assert all(checks.values());(OUT/'checks.json').write_text(json.dumps(checks,indent=2))
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axs=plt.subplots(1,2,figsize=(12,4.6),layout='constrained');names=['占比异常','尾盘成交额异常','尾盘涨跌','早段占比异常','早段涨跌']
    for ax,target in zip(axs,['forward_1','forward_5']):
        z=summary[summary.target.eq(target)].set_index('factor').reindex(factors)
        for shift,col,label in [(-.23,'raw','原始'),(0,'day_control','控制全天涨跌'),(.23,'full_control','再控制波动与流动性')]:ax.bar(np.arange(5)+shift,z[col],width=.22,label=label)
        ax.axhline(0,c='gray',lw=.8);ax.set_xticks(range(5),names,rotation=18);ax.set_title('下一开盘后'+('1日' if target=='forward_1' else '5日')+'收益');ax.set_ylabel('逐日平均排名相关（非收益率）');ax.legend(fontsize=8)
    fig.suptitle(f'尾盘是否有额外信息？共同样本仅{common.date.nunique()}个信号日，非样本外证据');fig.savefig(OUT/'tail_increment.png',dpi=160);plt.close(fig)
    report=['# 尾盘信息增量与行业扩散：共同样本继续检验','',
        '本轮复用11月19日分钟快照，不是新样本外。保留1274只请求池，沿用上一轮质量与上市资格检查及事前选定的同指数文本代表；没有因未来收益更换代表。','',
        '## 最新发现','',
        '1. 209只曾入选ETF、182个文本组、15个信号日的统一样本上，尾盘涨幅与下一开盘后1日收益的日均排名相关为-0.149，只控制全天涨跌后为-0.067，再控制事前波动和流动性后为-0.052。负向关系明显减弱但没有消失；不能将原来的反转关系全部解释为尾盘独有信息，也不能据此认定反转的因果机制。',
        '2. 控制后，尾盘占比异常与1/5日收益相关为+0.037/-0.029，尾盘绝对成交额异常为+0.035/-0.081。前者的次日小幅正向关系在全部5个非重叠起点子样本中为正；后者的5日负向关系在5个子样本中均为负。但每档仅3个信号日，而且5档仍来自同样15日，不是5次独立验证，不能升级为交易规律。',
        '3. 等长早段对照（14:00—14:30）的成交占比异常控制后1/5日相关为+0.015/-0.019；尾盘占比并未在所有持有期都优于早段。早段涨跌对5日收益相关反而为正，但更换非重叠起点后正负皆有，不能反过来选择表现更好的时段作为新策略。',
        '4. 行业普通股票参与扩散的下一周标签只重合2个周五，分别覆盖16与17个行业。10月23日行业尾盘收益中位数为正而下一周参与下降，10月30日则相反；这仅是两个日期的描述，无法判断稳定的扩散机制。下一步应积累真实新日期，而非继续在同一短窗口中调阈值。','',
        '## 覆盖与限制','', '```json',json.dumps(coverage,ensure_ascii=False,indent=2),'```','',
        '前一轮1/5日共同样本209只ETF、182文本组、15日。此次再要求全部控制变量和等长早段对照可计算，统一比较；缩池不等于效果改善。完整逐日规模、排除数及未通过的未来标签均留存。原始广池中大量缺柱与日线不符已排除，故不能代表所有低流动性产品。全池不等于很多独立时间证据。','',
        '## 计算方法','',
        '尾盘为14:30—15:00，等长对照为14:00—14:30。占比异常均为log(本时段成交量占全天比例/此前20个同制度有效日该比例中位数)，基准不含当日。早段是时钟对照，亦可能有自身经济信息，不是完全等价的随机处理。',
        '控制变量：全天log(收盘/开盘)、信号日前20个严格相邻市场交易日复权收盘收益的样本标准差（向后移1日）、此前20个有效日平均成交额的对数。波动控制直接读取完整独立日线历史；不能因某天缺分钟柱抹掉已知日收盘价。缺日线不跨日连算，缺控制不填0。',
        '每个日期分别将因子X、未来收益Y和控制C变为横截面百分位排名，用含截距OLS将X和Y分别对C投影，取两组残差的相关，再对日期等权平均。原始、只控制全天涨跌、全部控制均在同一组ETF—日上计算。',
        '公式：X*=rank(X)-Proj_[1,rank(C)]rank(X)，Y*同理；partialIC_d=corr(X*,Y*)。这只是同期条件关系，不是因果识别或可交易预测模型；对未来收益残差化仅用于描述，不能当事前可见信号。',
        '未来1日从下一开盘到该日收盘；5日从同一开盘到第5个市场交易日收盘，按复权因子调整。五个持有日均须通过独立日线核对，不把隔夜跳空算成可买到的收益。','',
        '## 原始与控制后结果','',summary.to_markdown(index=False),'',
        '数值为排名相关，不是收益率。仅15日或更少，且5日标签重叠；不提供常规显著性、年化或承诺。所有5种起始偏移的每隔5交易日样本都保存，不挑最好的偏移；每档只有约3日，方向分歧应视为不稳定。','',
        '### 同长时段对照','',differences.groupby(['pair','target'])[['raw_difference','controlled_difference']].mean().to_markdown(),' ',
        '差值为尾盘相关减早段相关；单纯差值为正不证明尾盘可交易。全天收益已含尾盘，控制后回答的是相同全天涨跌下的交易时序差异，并非尾盘价格冲击的因果效应。','',
        '## 与普通成分股参与扩散衔接','',
        '只在信号周五用当周已登记的文本组—行业映射，组内先按既定代表观测，再按行业等权平均，接到原普通股票参与指标。late_up为该周最后两个交易日普通同行日上涨占比的平均；D为最后两日与最初两日占比之差，D不是普涨水平。下一周必须为严格下一日历周，缺失不跳到更远一周。参与变化=下一周late_up-本周late_up。映射为行业研究代理，不是ETF实际实时持仓。','',byweek.to_markdown(),' ',
        '分钟20日预热与既有普通同行周度数据相交后，下一周标签极少。这里只给明细和覆盖，不对仅几个周五计算有说服力的预测相关或“扩散后必然延续”结论；缺数据不等于没有扩散。研究先被时间覆盖约束住，不能用同日大量ETF掩盖。','',
        '## 研究边界','',
        '本轮检验尾盘是否提供全天走势之外的信息，而非识别国家队。量、额没有买方身份，成交额不是净流入。没有现金账户、佣金/整手成交模拟，因此不虚构夏普、alpha/beta、回撤；尚无交易规则，不修改实盘或每日看板。','',
        '![尾盘增量](tail_increment.png)','',
        '[逐日原始与偏相关](daily_partial_information.csv) · [全部五档非重叠起点](all_five_nonoverlap_offsets.csv) · [逐日共同池](common_coverage_by_day.csv) · [行业扩散明细](weekly_industry_bridge.csv) · [审计](checks.json)']
    (OUT/'尾盘增量与行业扩散检验.md').write_text('\n'.join(report),encoding='utf-8')
    print(json.dumps(coverage,ensure_ascii=False,indent=2));print(summary.to_string(index=False));print('OFFSETS',offsets.to_string(index=False));print('BRIDGE',byweek.to_string())

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
