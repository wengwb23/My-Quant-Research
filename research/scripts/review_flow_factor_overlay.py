"""Research-only monthly allocation review triggered by the frozen flow proxy."""
import pandas as pd
from diagnose_etf_flow_signatures import OUT as EVENT_SOURCE, STORE, ROOT, END, BENCH
from validate_gold_budget_information import PREV, BASE, LIVE

OUT=ROOT/'research/results/review_flow_factor_overlay_results'


def main():
    OUT.mkdir(exist_ok=True)
    events=pd.read_csv(EVENT_SOURCE/'events.csv',parse_dates=['date','month'])
    targets=pd.read_parquet(PREV/'targets.parquet')
    targets=targets[targets.pool.eq(LIVE)&targets.rule.eq(BASE)]
    original=pd.read_parquet(PREV/'targets.parquet')
    original=original[original.pool.eq(LIVE)&original.rule.eq('原广度择势')]
    calendar=pd.read_parquet(STORE/f'daily/{BENCH}.parquet').date.sort_values()
    calendar=pd.DatetimeIndex(calendar[calendar.le(END)])
    next_date=dict(zip(calendar[:-1],calendar[1:]))
    rows=[]
    for e in events.itertuples():
        month=targets[targets.entry.eq(e.month)&targets.signal.lt(e.date)]
        assert len(month),e.date
        active=month[month.weight.gt(0)]
        live=original[original.entry.eq(e.month)&original.weight.gt(0)]
        next_session=next_date.get(e.date,pd.NaT)
        due=targets.loc[targets.entry.gt(e.month),'entry'].min()
        review=bool(e.z_shock>=2 and e.pre_active_days>=3)
        prior=events[(events.month.eq(e.month))&events.date.lt(e.date)]
        already=(prior.z_shock.ge(2)&prior.pre_active_days.ge(3)).any()
        assert review==e.prep
        rows.append(dict(signal_date=e.date,review_from=next_session,monthly_entry=e.month,
                         next_monthly_entry=due,flow_review=review,first_review_this_month=review and not already,
                         prior_weak=e.prior_weak,z_shock=e.z_shock,pre_active_days=e.pre_active_days,
                         industry_breadth=e.breadth,valid_industries=e.valid,candidate_industries=e.eligible,
                         breadth_narrow=e.narrow,volume_fade=e.fade,
                         research_baseline_targets=';'.join(f'{x.code}:{x.weight:.2%}' for x in active.itertuples()) or '现金',
                         archived_s001_targets=';'.join(f'{x.code}:{x.weight:.2%}' for x in live.itertuples()),
                         next5_research_label=e.future5))
    out=pd.DataFrame(rows)
    known=out.review_from.notna()
    assert out.loc[known,'review_from'].gt(out.loc[known,'signal_date']).all()
    assert not out.loc[out.first_review_this_month,'monthly_entry'].duplicated().any()
    out.to_csv(OUT/'review_signals.csv',index=False)
    counts=out.assign(year=out.signal_date.dt.year).groupby('year').agg(
        shock_days=('signal_date','size'),review_signals=('flow_review','sum'),
        first_monthly_reviews=('first_review_this_month','sum')).reset_index()
    counts.to_csv(OUT/'annual_coverage.csv',index=False)
    report=[
        '# 急拉资金行为因子接入月内研究复核','',
        '实盘归档池作为观察样本。归档来自原约720只产品目录及历史可用性筛选，覆盖68只轮换行业代表、62个指数标识和28个行业类别。每个事件的有效行业数、归档S001目标与黄金现金研究基线目标分别保存在复核表。行情冻结至2026-11-13。','',
        '宽基上涨达到过去60日波动率2倍，且此前5日中至少3日同时上涨和相对过去20日放量时，产生复核信号。同月首次触发单独标记。行业扩散、放量收弱用于解释，月度目标作为观察起点。信号在收盘后可见，最早在下一交易日复核。','',
        f'共观察{len(out)}个急拉事件，复核信号{out.flow_review.sum()}次，涉及{out.first_review_this_month.sum()}个月。此前20日宽基走弱的信号{(out.flow_review&out.prior_weak).sum()}次。','',
        counts.to_markdown(index=False),'',
        '复核标记是模型观察输出，不产生买卖订单。next5_research_label 为事后评估列，禁止用作当日输入。事件研究的作用边界、公式和失败结果见因子库。'
    ]
    (OUT/'资金行为因子接入月内研究复核.md').write_text('\n'.join(report),encoding='utf-8')
    print(counts.to_string(index=False))


if __name__=='__main__':
    main()
