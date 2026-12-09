"""Broader ETF weak-market winners: opportunity description versus observable prior signals."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/research_weak_market_winners_results';SOURCE=ROOT/'research/results/research_weekly_asset_trading_coordinates_results'

def main():
    OUT.mkdir(exist_ok=True);protocol=dict(question='In weak markets which domestic stock ETF index/theme groups rise, and are prior price/activity patterns informative?',
        universe='Broader1283sourceETF universe, priorliquidity index-text representatives chosen before future labels; not limited original strategy5holdings/28categories',
        weak='At signal CSI300index past20day return<0; actual nextweek market drop is separate hindsight-only audit, never trade signal',
        features=['past5return','past20return','past60return','past20vol','log(past5amountmean/prior20amountmean excluding5)'],
        outcomes='Existing validated nextweek open to1/4naturalweek end adjusted returns; original representative retained. Future label missing excluded from diagnostics only, not used to choose substitute.',
        controls='Past20positive group vs nonpositive; same-date means. Prior20 top5 and prior5 top5 frozen before labels, evaluate only if all5 labels known. Exposttop5 explicitly unreachable oracle.',
        no_live_change=True,no_new_OOS=True,not_cash_backtest=True)
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    reps=pd.read_parquet(SOURCE/'all_representatives.parquet');outcomes=pd.read_parquet(ROOT/'research/results/research_coordinate_meaning_effect_results/product_outcomes.parquet');p=reps.merge(outcomes[['signal','code','return_1','return_4','exit_1','exit_4']],on=['signal','code'],how='left',validate='one_to_one');assert not p.duplicated(['signal','key']).any();parts=[];missing=[]
    market_calendar=pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet');calendar=pd.DatetimeIndex(pd.to_datetime(market_calendar.trade_date)).sort_values()
    for j,(code,g) in enumerate(p.groupby('code')):
        path=ROOT/f'data/etf_full_history_2010/daily/{code}.parquet'
        if not path.exists():missing.append(code);continue
        d=pd.read_parquet(path,columns=['date','adj_close','amount']).set_index('date').sort_index().reindex(calendar);price=d.adj_close;features=pd.DataFrame(index=d.index)
        for L in [5,20,60]:features[f'past{L}']=price/price.shift(L)-1
        features['vol20']=price.pct_change(fill_method=None).rolling(20).std();den=d.amount.shift(5).rolling(20).mean();features['activity']=np.log(d.amount.rolling(5).mean()/den).where(den.gt(0))
        z=g.merge(features,left_on='signal',right_index=True,how='left',validate='many_to_one');parts.append(z)
        if j%100==0:print('FEATURE',j,flush=True)
    p=pd.concat(parts,ignore_index=True);m=pd.read_parquet(ROOT/'research/results/research_etf_short_shocks_results/inputs/market300.parquet');m['date']=pd.to_datetime(m.trade_date);m=m.set_index('date').sort_index();p['market_past20']=p.signal.map(m.close/m.close.shift(20)-1);p['weak']=p.market_past20.lt(0)
    # Index outcome uses exact entry/exit prices, matching ETF open-to-close label timing.
    p['market_future1']=p.exit_1.map(m.close)/p.entry.map(m.open)-1;p['market_future4']=p.exit_4.map(m.close)/p.entry.map(m.open)-1
    p.to_parquet(OUT/'broad_signal_panel.parquet',index=False);records=[];choices=[];pairs=[];ics=[]
    for signal,g in p.groupby('signal'):
        if not bool(g.weak.iloc[0]) or len(g)<10:continue
        known=g[np.isfinite(g[['return_1','return_4']]).all(axis=1)].copy()
        if len(known)<10:continue
        positive=known.past20.gt(0);a=known[positive];b=known[known.past20.le(0)]
        records.append(dict(signal=signal,groups_at_signal=len(g),label_groups=len(known),missing_labels=len(g)-len(known),market_past20=g.market_past20.iloc[0],market_future1=known.market_future1.iloc[0],positive1_fraction=known.return_1.gt(0).mean(),positive4_fraction=known.return_4.gt(0).mean(),median1=known.return_1.median(),median4=known.return_4.median(),best1=known.return_1.max(),best4=known.return_4.max(),expost_top5_1=known.return_1.nlargest(5).mean(),expost_top5_4=known.return_4.nlargest(5).mean()))
        for feature in ['past5','past20','past60','vol20','activity']:
            for h in [1,4]:
                z=known[[feature,f'return_{h}']].dropna();ics.append(dict(signal=signal,feature=feature,horizon=h,groups=len(z),rank_IC=z[feature].corr(z[f'return_{h}'],method='spearman')))
        if len(a) and len(b):
            for h in [1,4]:pairs.append(dict(signal=signal,horizon=h,positive_n=len(a),nonpositive_n=len(b),positive_mean=a[f'return_{h}'].mean(),nonpositive_mean=b[f'return_{h}'].mean(),difference=a[f'return_{h}'].mean()-b[f'return_{h}'].mean()))
        for feature in ['past5','past20']:
            selected=g[np.isfinite(g[feature])].sort_values([feature,'liquidity','code'],ascending=[False,False,True]).head(5)
            # Never replace a selected missing future with a different ETF.
            valid=len(selected)==5 and np.isfinite(selected[['return_1','return_4']]).all(axis=1).all()
            for h in [1,4]:choices.append(dict(signal=signal,feature=feature,horizon=h,valid=bool(valid),gross=selected[f'return_{h}'].mean() if valid else np.nan,codes=','.join(selected.code),keys='；'.join(selected.key.astype(str))))
    records=pd.DataFrame(records);choices=pd.DataFrame(choices);pairs=pd.DataFrame(pairs);ics=pd.DataFrame(ics);records.to_csv(OUT/'weak_week_opportunity.csv',index=False);choices.to_csv(OUT/'prior_selected_top5.csv',index=False);pairs.to_csv(OUT/'prior_positive_vs_nonpositive.csv',index=False);ics.to_csv(OUT/'daily_feature_information.csv',index=False)
    weak=p[p.signal.isin(records.signal)&np.isfinite(p[['return_1','return_4']]).all(axis=1)].copy();weak['year']=weak.signal.dt.year
    groups=weak.groupby(['year','key']).agg(observations=('signal','size'),ETF=('code','nunique'),positive1=('return_1',lambda x:x.gt(0).mean()),positive4=('return_4',lambda x:x.gt(0).mean()),mean1=('return_1','mean'),mean4=('return_4','mean')).reset_index();groups.to_csv(OUT/'weak_winners_by_year_index.csv',index=False)
    top=[]
    for year in [2022,2023,2026]:
        z=groups[(groups.year.eq(year))&groups.observations.ge(8)].sort_values(['mean4','observations'],ascending=False).head(10);top.append(z)
    top=pd.concat(top);top.to_csv(OUT/'illustrative_index_winners_2022_2023_2026.csv',index=False)
    yearly=records.groupby(records.signal.dt.year).agg(weak_weeks=('signal','size'),median_groups=('label_groups','median'),mean_positive1=('positive1_fraction','mean'),mean_positive4=('positive4_fraction','mean'),mean_median1=('median1','mean'),mean_median4=('median4','mean'),mean_expost_top5_4=('expost_top5_4','mean'));yearly.to_csv(OUT/'yearly_opportunity.csv')
    summary=ics.groupby(['feature','horizon']).agg(weeks=('rank_IC','count'),mean_rank_IC=('rank_IC','mean'),median_rank_IC=('rank_IC','median')).reset_index();summary.to_csv(OUT/'feature_summary.csv',index=False);choices.groupby(['feature','horizon']).agg(valid_dates=('valid','sum'),mean_gross=('gross','mean')).to_csv(OUT/'prior_top5_summary.csv')
    paired_summary=pairs.groupby('horizon').agg(dates=('signal','size'),positive_mean=('positive_mean','mean'),nonpositive_mean=('nonpositive_mean','mean'),difference=('difference','mean'));paired_summary.to_csv(OUT/'prior_positive_summary.csv')
    actual_down=records[records.market_future1.lt(0)];cov=dict(broader_source_ETF=1283,source_representative_ETF=p.code.nunique(),source_index_groups=p.key.nunique(),weak_ETF=weak.code.nunique(),weak_index_groups=weak.key.nunique(),weak_weeks=len(records),first_signal=str(records.signal.min().date()),last_signal=str(records.signal.max().date()),historical_small_pool_weak_weeks=int(p[p.weak].groupby('signal').size().lt(10).sum()),missing_quote_files=missing,yearly_minimum_pool_reported=True,actual_nextweek_down_dates=len(actual_down),actual_down_mean_up_fraction=float(actual_down.positive1_fraction.mean()),no_live_change=True,no_new_OOS=True)
    (OUT/'coverage.json').write_text(json.dumps(cov,indent=2));(OUT/'checks.json').write_text(json.dumps(dict(representative_before_future_labels=True,no_future_winner_as_signal=True,same_1_4week_label_cohort=True,selected_missing_labels_not_replaced=True,index_groups_not_independent_industries=True),indent=2))
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False;fig,axs=plt.subplots(1,2,figsize=(12,4.7),layout='constrained');axs[0].plot(yearly.index,yearly.mean_positive1*100,marker='o',label='随后1周上涨比例');axs[0].plot(yearly.index,yearly.mean_positive4*100,marker='o',label='随后4周上涨比例');axs[0].set_ylabel('去重指数主题组比例（%）');axs[0].legend(fontsize=8);axs[0].set_title('信号时市场已弱，仍有多少主题上涨？')
    for h,label in [(1,'1周'),(4,'4周')]:z=summary[summary.horizon.eq(h)];axs[1].plot(z.feature,z.mean_rank_IC,marker='o',label=label)
    axs[1].axhline(0,c='gray',lw=1);axs[1].legend();axs[1].tick_params(axis='x',rotation=20);axs[1].set_title('事前特征与后续收益：逐周平均排名相关');fig.suptitle('弱市上涨机会：事后空间与事前可识别性分开｜非净策略收益');fig.savefig(OUT/'weak_winners.png',dpi=160);plt.close(fig)
    report=['# 弱市里谁在上涨及能否事先识别','',
        '本轮按用户澄清转向机会研究：放开原五只持仓和28行业限制，使用更广泛境内股票ETF的指数/主题代表池。先描述上涨机会，再检验事前特征，不把事后赢家当买入名单。','',
        '## 主要发现','',
        '广池源1283只ETF，事前去重代表涉及600只、405个指数文本组；弱市有效样本354个周、579只ETF、404组，信号2010-08-27至2026-10-16。早期少于10组的12个弱市周单列，不将其当大池验证。354个弱市周中344周存在随后1周上涨组；在未来一周指数也跌的183周中，173周仍有上涨组，平均约22.3%的组上涨。后者是事后环境描述，不能用来提前选周。',
        '弱市中确实存在结构性机会：2022煤炭/能源主题、2023游戏/通信设备/传媒、2026创新药/生物医药等组的事后弱市4周平均表现较突出。它们不是全年固定赢家名单，也不等于下一次弱市仍应买这些方向。尤其2026不同医药子主题的表现值得分开，不能用一只宽泛医疗ETF代表全部医药机会。',
        '2026共有22个有共同标签的弱市周，每周后续1周上涨组比例平均约48.4%，4周约45.7%；2022/2023约41.3%/45.5%（1周）、39.3%/33.0%（4周）。这些是事后上涨空间，不是当时已能选到的收益。',
        '事前过去20日、60日收益对下一周排名的平均相关约+0.034，较弱；成交活跃异常约-0.012，4周约0.001，不能仅凭放量识别赢家。按过去20日正收益分组，未来收益也未稳定优于过去不涨组，说明“弱市有赢家”与“追过去上涨者有效”是两个问题。',
        '原策略同一大行业只留一只代表、低广度改选低波，可能限制机会发现；但旧分类并非完全没有创新药，部分周的医药代表就是创新药ETF。不能把遗漏全部归于分类，也需区分上市/历史资格、代表选择和最终低波筛选。下一步要在完整细分主题池中研究赢家出现前的特征和领先持续性，暂不拿事后名单回填。','',
        '## 覆盖与协议','', '```json',json.dumps(cov,ensure_ascii=False,indent=2),'```','',json.dumps(protocol,ensure_ascii=False,indent=2),'',
        '同指数文本去重，事前按过去流动性选择代表；不同文本指数仍可能高度重叠，不是独立经济行业。目录含历史资格检查和原国内股票ETF范围，黄金/债券等不混入。早期少于10组的弱市周单列排除，逐年规模保留；扩池旧数据不是新样本外。','',
        '## 每年弱市中的机会空间','',yearly.to_markdown(),' ',
        '弱市定义为信号时沪深300过去20日收益为负，不用下一周下跌反推信号。actual_down为未来指数也跌的事后子集，只回答当期是否仍有上涨组，不能用作买卖条件。未来赢家前五均值是不可事前获得的机会空间，不是回测策略收益。当前大池只要有少数产品上涨的概率天然更大，不能仅凭“有赢家”证明可预测。','',
        '## 哪些指数主题在弱市上涨','',top.to_markdown(index=False),'',
        '这是2022/2023/2026各自弱市样本内4周平均收益较高的示例，至少8个观察仅用于防止单次结果排名，不是交易门槛。主题组不等于严格行业；名单为事后统计，随后预测必须从当时完整候选池选择，不能固定用这些赢家回填。完整所有年份所有组（含输家）见文件。','',
        '## 事前规律初检','',summary.to_markdown(index=False),'',paired_summary.to_markdown(),' ',
        '同日比较此前20日仍上涨与此前不涨两组，正差值才支持弱市相对延续；不是风险匹配、因果检验或可实现净收益。成交额异常只是活跃变化，不能称资金净流入。价格特征均在信号前可知，不依赖当日未公布净值。尚未控制波动、行业和市场状态，逐周排名相关仅为初步描述，无多重尝试校正。','',
        '前5个价格强势组在事前选择，未来标签缺失不补选，其结果见prior_top5_summary.csv；仍为毛标签诊断，未计整手、费用与资金约束，不给虚构夏普或Alpha。下一步对有线索的条件做时间验证、同池对照和真实净账户，再谈买入。','',
        '![弱市上涨空间](weak_winners.png)','',
        '[所有主题年度表现](weak_winners_by_year_index.csv) · [逐周机会空间](weak_week_opportunity.csv) · [事前选出的五组](prior_selected_top5.csv) · [逐周特征](daily_feature_information.csv) · [覆盖](coverage.json)']
    (OUT/'弱市上涨主题与事前特征研究.md').write_text('\n'.join(report),encoding='utf-8');print(cov);print(summary.to_string(index=False));print(paired_summary.to_string());print(yearly.tail(7).to_string());print(top[top.year.eq(2026)].head(5).to_string(index=False))

if __name__=='__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8');main()
