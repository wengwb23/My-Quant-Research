"""Readable full-history findings and recent sector attention shifts."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import project_paths
import numpy as np
import pandas as pd
OUT=ROOT/'research/results/research_limitup_flow_history_results'

def main():
    audit=json.loads((OUT/'download_audit.json').read_text(encoding='utf-8'))
    checks=json.loads((OUT/'checks.json').read_text(encoding='utf-8'))
    summary=pd.read_csv(OUT/'summary.csv');events=pd.read_parquet(OUT/'matched_events.parquet');market=pd.read_parquet(OUT/'market_daily.parquet');sector=pd.read_parquet(OUT/'industry_daily.parquet')
    days=pd.DatetimeIndex(sorted(market.date.unique()));last=days[-20:];previous=days[-40:-20]
    current_market=sector[sector.date.isin(last)];previous_market=sector[sector.date.isin(previous)]
    current_rate=current_market.up10.sum()/current_market.eligible10.sum();previous_rate=previous_market.up10.sum()/previous_market.eligible10.sum()
    sector=sector.copy();sector['amount_share']=sector.amount/sector.date.map(sector.groupby('date').amount.sum())
    shifts=[]
    for code,g in sector[sector.sector.ne('UNKNOWN')].groupby('sector'):
        a=g[g.date.isin(last)];b=g[g.date.isin(previous)]
        if len(a)<20 or len(b)<20:continue
        shifts.append(dict(sector=code,name=a.iloc[-1]['name'],recent_start=str(last[0].date()),recent_end=str(last[-1].date()),
            recent_amount_share=a.amount_share.mean(),previous_amount_share=b.amount_share.mean(),amount_share_change=a.amount_share.mean()-b.amount_share.mean(),
            recent_up10_density=a.up10.sum()/a.eligible10.sum() if a.eligible10.sum() else np.nan,previous_up10_density=b.up10.sum()/b.eligible10.sum() if b.eligible10.sum() else np.nan,
            recent_active_proxy=a.active_order_proxy.mean(),previous_active_proxy=b.active_order_proxy.mean()))
    shifts=pd.DataFrame(shifts).sort_values('amount_share_change',ascending=False)
    shifts['recent_density_relative_market']=shifts.recent_up10_density/current_rate
    shifts['previous_density_relative_market']=shifts.previous_up10_density/previous_rate
    shifts.to_csv(OUT/'recent_industry_attention_shift.csv',index=False)
    coverage=market.groupby(market.date.dt.year).agg(quoted=('quoted','sum'),flow=('flow_covered','sum'),sector=('sector_known','sum'));coverage['flow_coverage']=coverage.flow/coverage.quoted;coverage['sector_coverage']=coverage.sector/coverage.quoted;coverage.to_csv(OUT/'cross_source_coverage.csv')
    balance=events.groupby(['mode','band']).agg(records=('code','size'),median_distance=('distance','median'),p95_distance=('distance',lambda s:s.quantile(.95)),mean_return20_difference=('balance_return20','mean'),mean_vol20_difference=('balance_vol20','mean'),mean_log_turn_difference=('balance_log_turn20','mean'),mean_log_cap_difference=('balance_log_cap','mean'))
    balance.to_csv(OUT/'matching_balance.csv')
    codes=events.controls.str.split(',');assert codes.map(len).eq(5).all()
    assert all(event not in controls for event,controls in zip(events.code,codes))
    assert not events.duplicated(['date','code','mode']).any()
    main=summary[summary['mode'].eq('market')&summary.band.eq('10%')&summary.scope.eq('all')]
    def row(outcome):return main[main.outcome.eq(outcome)].iloc[0]
    pre=row('pre5_delta_large_ratio');cur=row('day0_delta_large_ratio');active=row('day0_delta_active_ratio')
    common=events[events['mode'].eq('market')&events.band.eq('10%')].dropna(subset=['pre5_delta_large_ratio','day0_delta_large_ratio'])
    distribution=[]
    for (mode,band),g in events.groupby(['mode','band']):
        for col in ['pre5_delta_large_ratio','day0_delta_large_ratio','pre5_delta_active_ratio','day0_delta_active_ratio']:
            v=g[col].dropna();distribution.append(dict(mode=mode,band=band,outcome=col,n=len(v),mean=v.mean(),median=v.median(),positive_fraction=float(v.gt(0).mean()),q25=v.quantile(.25),q75=v.quantile(.75)))
    pd.DataFrame(distribution).to_csv(OUT/'effect_distribution.csv',index=False)
    pre_fraction=float(common.pre5_delta_large_ratio.gt(0).mean());day_fraction=float(common.day0_delta_large_ratio.gt(0).mean())
    lines=['# 扩大历史后的涨停资金结构研究','','## 数据确已扩大','',
      f'已取得{audit["start"]}至{audit["end"]}的{audit["sessions"]:,}个交易日，六类接口{audit["files"]:,}份日文件、{audit["rows"]:,}行原始记录，约{audit["size_gib"]:.2f}GiB。不同接口重复覆盖同一股票日，原始行数不是独立样本量。',
      f'匹配研究保留{checks["unique_first_limit_events"]:,}次符合定义、且有足够过去价格特征的首次收盘涨停事件；同一事件可同时有市场和行业内两种对照，不能把{checks["matched_records"]:,}条匹配记录当成独立事件数。',
      '先按实际涨停价格识别，再按同日、同限幅、前期涨跌/波动/换手/规模选择5只非收盘涨停股票。资金指标没有参与选择对照，未来缺失不替换控制股票。行业内匹配只从2022年起作敏感性，行业历史版本仍有误差。',
      '## 最重要的观察：先后顺序','',
      '| 相对匹配对照的指标（10%限幅） | 有效事件 | 均值 | 6个月分块95%区间 |','|---|---:|---:|---|']
    labels={'pre5_delta_large_ratio':'涨停前5日，大/特大单成交差比例','day0_delta_large_ratio':'涨停当天，大/特大单成交差比例','pre5_delta_active_ratio':'涨停前5日，供应商主动成交代理','day0_delta_active_ratio':'涨停当天，供应商主动成交代理'}
    for outcome,label in labels.items():
        r=row(outcome);lines.append(f'| {label} | {r.valid:,} | {r["mean"]*100:+.3f}个百分点 | [{r.ci_low*100:+.3f}, {r.ci_high*100:+.3f}] |')
    lines+=['',f'同时具有前后两项数据的同一批{len(common):,}个事件中，前5日与当天的大单比例差分别为{common.pre5_delta_large_ratio.mean()*100:+.3f}和{common.day0_delta_large_ratio.mean()*100:+.3f}个百分点。这是对已发生涨停的条件描述，不是提前选中涨停的预测成功率。',
      '大单成交差与主动成交代理是两个口径：前者按订单大小分桶比较，后者是供应商基于L2的主动成交算法净额。不同方向不能自动解释为主力“边拉边出”。',
      f'同一样本中，涨停前5日大单比例高于对照均值的事件占{pre_fraction:.2%}，涨停当天为{day_fraction:.2%}。这不是预测涨停的命中率，只是在已经发生的事件内作比较。中位数与四分位分布见effect_distribution.csv，避免只看均值。',
      '一种待检验的微观结构解释是：如果按成交主动方归类，卖单打入涨停价排队买单，可能被归为主动卖出；这与买单愿意排队承接并不矛盾。本项目没有逐笔和撤单数据，不能证明这就是供应商字段变化的原因。',
      '## 逐年与行业对照','','| 年份 | 匹配 | 限幅 | 前5日大单比例差 | 当天大单比例差 |','|---|---|---|---:|---:|']
    subset=summary[summary.outcome.isin(['pre5_delta_large_ratio','day0_delta_large_ratio'])&summary.scope.ne('all')]
    p=subset.pivot(index=['scope','mode','band'],columns='outcome',values='mean')
    for (year,mode,band),r in p.iterrows():lines.append(f'| {year} | {mode} | {band} | {r.pre5_delta_large_ratio*100:+.3f}个百分点 | {r.day0_delta_large_ratio*100:+.3f}个百分点 |')
    lines+=['','完整区间和缺失样本见summary.csv；对照匹配差异见matching_balance.csv。残余规模或价格差异、同业共同冲击仍可能解释一部分关系，不能仅凭匹配后均值推断资金目的。',
      '## 最近20日的行业交易注意力变化','',f'最近窗口{last[0].date()}至{last[-1].date()}，与此前20个交易日比较。下面按全市场成交额份额的变化排序，不是按未来收益挑选。主动成交列是每日比例的均值，不是跨日资金净流入金额。',
      '| 行业 | 成交份额变化 | 最近10%组涨停密度 | 此前10%组涨停密度 | 密度相对市场倍数：近期/此前 |','|---|---:|---:|---:|---|']
    for r in shifts.head(8).itertuples():lines.append(f'| {r.name} | {r.amount_share_change*100:+.2f}个百分点 | {r.recent_up10_density:.2%} | {r.previous_up10_density:.2%} | {r.recent_density_relative_market:.2f}/{r.previous_density_relative_market:.2f} |')
    lines+=['','完整上升与下降方向见recent_industry_attention_shift.csv。成交份额上升表示交易关注占比增加；一升一降也不能证明是同一笔钱从某行业转入另一行业。行业分母和限价制度不同，涨停数量不能直接横向当作资金强度。',
      '## 结论使用边界','',
      '- 可以观察成交结构是否发生在涨停之前、是否主要集中在当天，以及哪些行业的成交份额和涨停密度在共同改善。',
      '- 不能从大小单分桶认定机构或游资身份，不能从龙虎榜代表全市场，也不能仅凭一日放量断言吸筹、洗盘或出货。',
      '- 下一步需要在不知道未来谁涨停时，检验这些提前指标能否预测行业内非涨停股票的扩散；本次事件研究尚未完成这种前向预测。',
      '- 下一日/五日价格差仅为补充诊断，涨停可能买不到、控制组不能代表可做空组合，未计费用，不当作策略净收益或Alpha。',
      '- 匹配已控制前20日涨幅等特征，但没有直接匹配前5日价格路径；提前资金差异仍可能与近期涨跌或遗漏风格重叠。保留缺失标签不等于完全消除了退出可观测性偏差。',
      '- 这是有足够20日历史的10%和20%限价组研究，不包括全部风险警示股票、30%组和新股无限价期。极低价或特殊除权时，由限价比例近似分组也可能有误差，不能把分组视为已核准的交易制度档案。',
      '- 本轮反复查看过历史，不称真正样本外。旧45日研究清单、ETF策略和看板已核对保持不变。',
      '![资金结构与行业注意力](expanded_flow_findings.png)','',
      '源口径：[Tushare个股资金流向](https://tushare.pro/document/2?doc_id=170)、[龙虎榜](https://tushare.pro/document/2?doc_id=106)。']
    (OUT/'扩大历史资金结构与行业动向.md').write_text('\n'.join(lines),encoding='utf-8')
    plot(summary,shifts,last)
    print(main.round(5).to_string(index=False));print(shifts[['name','amount_share_change','recent_up10_density','previous_up10_density']].head(8).round(5).to_string(index=False))

def plot(summary,shifts,last):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
    fig,ax=plt.subplots(1,3,figsize=(17,6),layout='constrained')
    selected=summary[summary['mode'].eq('market')&summary.band.eq('10%')&summary.scope.ne('all')]
    for a,outcome,title in [(ax[0],'pre5_delta_large_ratio','涨停前5日：大/特大单成交差比例'),(ax[1],'day0_delta_large_ratio','涨停当天：大/特大单成交差比例')]:
        s=selected[selected.outcome.eq(outcome)].sort_values('scope');x=np.arange(len(s));a.vlines(x,s.ci_low*100,s.ci_high*100);a.plot(x,s['mean']*100,'o');a.set_xticks(x,s.scope,rotation=40);a.axhline(0,color='grey');a.set_title(title);a.set_ylabel('相对匹配对照／百分点');a.grid(alpha=.2)
    v=pd.concat([shifts.head(6),shifts.tail(6)]).drop_duplicates('sector').sort_values('amount_share_change');ax[2].barh(v.name,v.amount_share_change*100,color=np.where(v.amount_share_change.ge(0),'#c34b45','#217e68'));ax[2].axvline(0,color='grey');ax[2].set_title(f'最近20日成交份额变化\n{last[0]:%m-%d}至{last[-1]:%m-%d}');ax[2].set_xlabel('份额变化／百分点')
    fig.suptitle('涨停与资金偏好｜历史匹配诊断，不是投资者身份或可成交策略收益',fontsize=15)
    fig.savefig(OUT/'expanded_flow_findings.png',dpi=140);plt.close(fig)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
